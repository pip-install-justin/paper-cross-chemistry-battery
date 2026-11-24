"""The canonical cell record.

Every dataset adapter (MATR, HUST, Tongji, XJTU, SNL, ...) converts its native format into
a `CellRecord`. Downstream code -- labelling, featurisation, splitting -- sees ONLY this
type, never a dataset-specific format. That is what makes the corpus commensurable and the
benchmark reproducible.

Sparse-curve design (why the record is split into scalars + curves)
-------------------------------------------------------------------
The EOL label and the capacity-fade features need the per-cycle DISCHARGE CAPACITY for
EVERY cycle (a cheap scalar per cycle, possibly thousands of them). But the Delta-Q(V)
features need the full Q(V) DISCHARGE CURVE at only TWO cycles (10 and 100). Storing a
1000-point curve for every cycle of every cell would waste ~1 GB on MATR alone and far more
on the datasets cycled to deep end-of-life (e.g. SDU). So the record holds:

  * cycle_index + discharge_capacity_ah : full scalar series, ALL cycles;
  * qv_curves : a SPARSE dict {cycle_index -> QVCurve}, only the cycles an adapter chose to
    retain (typically {10, 100}).

An adapter retains whichever cycles the feature config will ask for. The feature extractor
raises a clear error if it needs a curve the adapter did not retain.

Design rules baked into the type:
  * `chemistry` and `lab` are BOTH first-class, because the whole paper separates them.
  * `nominal_capacity_ah` is the stored nameplate value (informational). The EOL label does NOT
    reference it: cycle life is defined against each cell's own INITIAL capacity (median of the first
    cycles), computed in labels.py, so lab-to-lab formation differences do not leak into y.
  * Nothing here computes cycle life; the label is derived once, in labels.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Chemistry = Literal["LFP", "NMC", "NCA", "LCO", "blend", "other"]

# Chemistries admitted to the benchmark. LCO is intentionally absent (no viable source);
# "other" lets an adapter load a cell for inspection without smuggling it into a fold.
# "blend" marks a blended cathode (e.g. NCM+NCA): loaded so the exclusion is counted, never admitted.
BENCHMARK_CHEMISTRIES: tuple[Chemistry, ...] = ("LFP", "NMC", "NCA")


@dataclass(frozen=True)
class QVCurve:
    """One cycle's discharge capacity as a function of voltage.

    capacity_ah and voltage_v are parallel 1-D arrays sampled during DISCHARGE. They need
    not be sorted; featurisation interpolates onto its own grid.
    """

    capacity_ah: NDArray[np.float64]
    voltage_v: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.capacity_ah.shape != self.voltage_v.shape:
            raise ValueError(
                f"capacity {self.capacity_ah.shape} and voltage {self.voltage_v.shape} "
                "must have the same shape"
            )
        if self.capacity_ah.ndim != 1 or self.capacity_ah.size < 2:
            raise ValueError("a QV curve needs a 1-D series of length >= 2")


@dataclass(frozen=True)
class CellRecord:
    """One cell, in canonical form.

    Attributes:
        cell_id: globally-unique id, namespaced as "<lab>/<id>" (e.g. "MATR/b1c0").
        chemistry: cathode family; must be a benchmark chemistry to enter a fold.
        lab: source laboratory / dataset origin. Distinct from chemistry ON PURPOSE.
        nominal_capacity_ah: stored nameplate capacity (informational). The EOL label references
            each cell's INITIAL capacity (median of first cycles), NOT this -- see labels.py.
        v_min_v, v_max_v: cutoff voltages, used to normalise the voltage axis across
            chemistries.
        cycle_index: strictly-increasing per-cycle indices (1-based; may have gaps).
        discharge_capacity_ah: per-cycle discharge capacity, parallel to cycle_index.
        qv_curves: sparse {cycle_index -> QVCurve} for the retained cycles only.
        eol_observed: whether this cell actually reached EOL in the data (True) or its life
            would have to be extrapolated (False). Set by the ADAPTER from ground truth.
        reported_cycle_life: the dataset's OWN authoritative EOL label, if it ships one
            (e.g. Severson's cycle_life field). Some datasets truncate the per-cycle summary
            a cycle or two before the 80% crossing, so a recompute-from-capacity would miss
            an EOL the dataset authors did observe. When present and eol_observed is True,
            the label layer prefers this; the capacity-based recompute becomes a cross-check.
            An extrapolated life (eol_observed=False) must NOT be put here.
    """

    cell_id: str
    chemistry: Chemistry
    lab: str
    nominal_capacity_ah: float
    v_min_v: float
    v_max_v: float
    cycle_index: NDArray[np.int_]
    discharge_capacity_ah: NDArray[np.float64]
    qv_curves: dict[int, QVCurve]
    eol_observed: bool
    reported_cycle_life: float | None = None
    temperature_c: float | None = None
    nominal_c_rate: float | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cell_id:
            raise ValueError("cell_id must be non-empty")
        if "/" not in self.cell_id:
            raise ValueError(f"cell_id {self.cell_id!r} must be namespaced as '<lab>/<id>'")
        if self.nominal_capacity_ah <= 0:
            raise ValueError(f"{self.cell_id}: nominal_capacity_ah must be > 0")
        if not (self.v_max_v > self.v_min_v):
            raise ValueError(f"{self.cell_id}: need v_max ({self.v_max_v}) > v_min ({self.v_min_v})")

        idx = np.asarray(self.cycle_index)
        cap = np.asarray(self.discharge_capacity_ah)
        if idx.ndim != 1 or idx.size == 0:
            raise ValueError(f"{self.cell_id}: cycle_index must be a non-empty 1-D array")
        if idx.shape != cap.shape:
            raise ValueError(
                f"{self.cell_id}: cycle_index {idx.shape} and discharge_capacity_ah "
                f"{cap.shape} must align"
            )
        # Strictly increasing indices -- a decreasing/duplicated index means the adapter
        # concatenated batches wrong (the Severson b1/b2 merge is the classic trap).
        if np.any(np.diff(idx) <= 0):
            raise ValueError(
                f"{self.cell_id}: cycle_index must be strictly increasing; got non-monotone "
                f"sequence near {idx[:5].tolist()}..."
            )
        # Every retained curve must correspond to a real cycle.
        idx_set = set(int(i) for i in idx.tolist())
        for c in self.qv_curves:
            if int(c) not in idx_set:
                raise ValueError(f"{self.cell_id}: qv_curve at cycle {c} not in cycle_index")

    @property
    def n_cycles(self) -> int:
        return int(np.asarray(self.cycle_index).size)

    def discharge_capacity_series(self) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
        """(cycle_index, discharge_capacity_ah) across all cycles, in order."""
        return np.asarray(self.cycle_index, dtype=int), np.asarray(self.discharge_capacity_ah, dtype=float)

    def curve(self, cycle_index: int) -> QVCurve:
        """Return the retained Q(V) curve at `cycle_index`, or raise a clear error."""
        try:
            return self.qv_curves[cycle_index]
        except KeyError:
            raise KeyError(
                f"{self.cell_id}: no Q(V) curve retained at cycle {cycle_index}; "
                f"retained cycles are {sorted(self.qv_curves)}. The adapter must retain the "
                "cycles the feature config needs (typically early_cycle and late_cycle)."
            ) from None

    def discharge_capacity_at(self, cycle_index: int) -> float:
        """Scalar discharge capacity at a given cycle index, or raise if absent."""
        idx, cap = self.discharge_capacity_series()
        hit = np.flatnonzero(idx == cycle_index)
        if hit.size == 0:
            raise KeyError(f"{self.cell_id}: no cycle with index {cycle_index}")
        return float(cap[hit[0]])

    def is_benchmark_eligible(self, min_cycles: int) -> bool:
        """A cell enters a fold only if its chemistry is in scope, its EOL was observed, it has
        at least `min_cycles` cycles (so the early window is fully present), and it is still alive
        at the end of that window (EOL after `min_cycles`): predicting the life of a cell that has
        already reached end of life inside the observation window is not early prediction."""
        if not (self.chemistry in BENCHMARK_CHEMISTRIES and self.eol_observed
                and self.n_cycles >= min_cycles):
            return False
        return self.eol_after(min_cycles)

    def eol_after(self, cycle: int) -> bool:
        """True if the cell's observed end of life (the benchmark label) falls after `cycle`."""
        from xchem.data.labels import compute_cycle_life  # local import: labels imports schema
        try:
            cl = compute_cycle_life(self)
        except ValueError:
            return False
        return bool(cl.observed and cl.cycles > cycle)
