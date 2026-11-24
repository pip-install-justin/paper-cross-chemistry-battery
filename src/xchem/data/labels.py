"""Cycle-life labelling -- the EOL rule, in ONE place.

The end-of-life rule:
  * cycle life = first cycle whose SMOOTHED discharge capacity is <= 80% of the cell's own
    INITIAL capacity (median of the first 5 cycles);
  * smoothing is a median filter (odd window, default 5) applied to the per-cycle
    discharge capacity before thresholding, so a single noisy capacity dip -- in either
    direction -- cannot end a cell's life early or delay it. A median filter of window w
    is immune to spikes up to (w-1)//2 cycles wide;
  * OBSERVED EOL only. If the smoothed curve never crosses the threshold within the
    recorded data, the life is NOT observed -- we return `observed=False` and the cell is
    dropped rather than extrapolated. An extrapolated label is a model output, not
    a measurement, and training/scoring on it would make the benchmark partly circular.

Why a median filter and not a running-MINIMUM envelope: a cumulative minimum latches on the
first downward spike and triggers EOL EARLIER, not later. Median smoothing is the
noise-robust primitive.

The reference is each cell's own INITIAL capacity (median of the first 5 cycles), NOT nameplate
and NOT max-observed capacity: nameplate can disagree with a cell's true early-life capacity across
labs, while "max observed capacity" bakes each lab's formation and early conditioning into the label
-- exactly the lab-vs-chemistry confound this paper isolates. See reference_capacity().
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from xchem.data.schema import CellRecord

__all__ = ["CycleLife", "compute_cycle_life", "smooth_capacity", "reference_capacity",
           "crosscheck_reported_vs_computed"]

EOL_THRESHOLD_FRAC = 0.80
SMOOTHING_WINDOW = 5  # odd; immune to capacity spikes up to 2 cycles wide
N_REFERENCE_CYCLES = 5  # initial-capacity reference = median of the first this-many cycles
# A cell whose initial discharge capacity is far below nameplate is a partial-discharge /
# partial-SOC protocol cell (e.g. SNL 20-80% SOC), for which a full-discharge cycle-life
# label is not meaningful. Such cells are excluded by the adapters.
PARTIAL_DISCHARGE_FRAC = 0.70


def reference_capacity(cell: CellRecord, n: int = N_REFERENCE_CYCLES) -> float:
    """The cell's INITIAL capacity: median discharge capacity over its first `n` cycles.

    Cycle life is defined relative to this per-cell reference, NOT the nameplate nominal
    capacity. Nameplate can disagree with a cell's true early-life capacity (e.g. HUST LFP
    cells sit ~8% ABOVE their 1.1 Ah nameplate), and 80%-of-nameplate would then miss the
    genuine 80%-of-initial end-of-life. Referencing each cell to its own initial capacity is
    the field-standard definition and is robust to nameplate mismatches across datasets.
    """
    _, cap = cell.discharge_capacity_series()
    return float(np.median(cap[:min(n, cap.size)]))


@dataclass(frozen=True)
class CycleLife:
    """Result of labelling one cell.

    cycles: the cycle index at EOL if observed, else np.nan.
    observed: whether EOL was observed (either reported by the dataset, or the smoothed
        capacity crossed the threshold in-window).
    threshold_ah: the absolute capacity threshold used (0.8 * the cell's initial capacity).
    source: "reported" (dataset's own authoritative label) or "computed" (our
        capacity-based recompute). Recorded so the label source can be reported per
        dataset.
    """

    cell_id: str
    cycles: float
    observed: bool
    threshold_ah: float
    source: str = "computed"


def smooth_capacity(capacity: np.ndarray, window: int = SMOOTHING_WINDOW) -> np.ndarray:
    """Median-filter the per-cycle discharge capacity.

    A median filter replaces each value with the median of a `window`-wide neighbourhood,
    which removes isolated spikes (up to (window-1)//2 cycles wide) in EITHER direction
    while preserving the underlying fade. Edges use 'nearest' padding so the first/last
    few cycles are not pulled toward zero. This is the noise-robust primitive for EOL
    detection; the first threshold crossing is then taken on the smoothed curve.
    """
    cap = np.asarray(capacity, dtype=float)
    if cap.ndim != 1 or cap.size == 0:
        raise ValueError("capacity must be a non-empty 1-D array")
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window}")
    if cap.size < window:
        # Too few cycles to median-filter meaningfully; return as-is.
        return cap.copy()
    return median_filter(cap, size=window, mode="nearest")


def compute_cycle_life(
    cell: CellRecord,
    *,
    threshold_frac: float = EOL_THRESHOLD_FRAC,
    window: int = SMOOTHING_WINDOW,
    prefer_reported: bool = True,
) -> CycleLife:
    """Label one cell's cycle life under the end-of-life rule (see the module docstring).

    If the cell carries an authoritative `reported_cycle_life` and prefer_reported is True,
    that is used (source="reported"). Otherwise the label is computed from the cell's
    per-cycle discharge capacity, median-smoothed, vs 80% of its own INITIAL capacity (median of the
    first 5 cycles); observed=False (cycles=nan) if the smoothed curve never reaches the threshold in
    the recorded data.
    """
    if not (0.0 < threshold_frac < 1.0):
        raise ValueError(f"threshold_frac must be in (0,1), got {threshold_frac}")

    # Reference is the cell's own initial capacity (median of first cycles), not nameplate.
    threshold = threshold_frac * reference_capacity(cell)

    if prefer_reported and cell.reported_cycle_life is not None:
        if not cell.eol_observed:
            # An extrapolated life must never be presented as a reported/observed label.
            raise ValueError(
                f"{cell.cell_id}: has reported_cycle_life but eol_observed=False -- an "
                "extrapolated life must not be set as a reported label."
            )
        return CycleLife(
            cell.cell_id, cycles=float(cell.reported_cycle_life), observed=True,
            threshold_ah=threshold, source="reported",
        )

    idx, cap = cell.discharge_capacity_series()
    smoothed = smooth_capacity(cap, window=window)
    below = np.flatnonzero(smoothed <= threshold)

    if below.size == 0:
        # Never crossed -> life not observed: drop, do not extrapolate.
        return CycleLife(cell.cell_id, cycles=float("nan"), observed=False, threshold_ah=threshold)

    eol_cycle = int(idx[below[0]])
    return CycleLife(cell.cell_id, cycles=float(eol_cycle), observed=True,
                     threshold_ah=threshold, source="computed")


def crosscheck_reported_vs_computed(
    cell: CellRecord, *, tolerance_frac: float = 0.10
) -> tuple[bool, float | None]:
    """Data-integrity check: when a cell has BOTH a reported label and a capacity series
    that crosses the threshold, the two should agree within `tolerance_frac`. A large
    disagreement flags an adapter bug (wrong nominal, mis-merged cycles, unit error).

    Returns (ok, relative_difference). ok is True if they agree, or if the computed label
    cannot be evaluated (series truncated before crossing -- common and expected for MATR,
    which is exactly why we prefer the reported label). relative_difference is None when no
    comparison was possible.
    """
    if cell.reported_cycle_life is None:
        return True, None
    computed = compute_cycle_life(cell, prefer_reported=False)
    if not computed.observed:
        # Series truncated before the crossing; nothing to compare, not a failure.
        return True, None
    rel = abs(computed.cycles - cell.reported_cycle_life) / cell.reported_cycle_life
    return rel <= tolerance_frac, rel
