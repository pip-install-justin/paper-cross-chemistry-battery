"""Severson-style early-cycle features, with cross-chemistry-safe voltage handling.

The centrepiece is Delta-Q(V): the difference between the discharge capacity-voltage curve
at a late early-cycle (100) and an early one (10), expressed as a function of VOLTAGE, not
time. Severson et al. (2019) found summary statistics of this curve -- especially
log10(variance) -- predict cycle life remarkably well BEFORE any visible capacity fade.

Cross-chemistry adaptation
--------------------------
Severson evaluate Delta-Q(V) on an ABSOLUTE voltage grid (their LFP cells cycle ~2.0-3.5 V).
That grid is meaningless across chemistries: LFP's discharge plateau sits near 3.2-3.3 V
while NMC/NCA sweep ~4.2 V down to ~2.5 V. Interpolating every chemistry onto one absolute
grid would compare non-corresponding states of charge and manufacture an artificially huge
"chemistry gap".

So the voltage axis is normalised per cell to V_norm = (V - V_min)/(V_max - V_min) in [0,1],
using the cell's own cutoffs, and Q is normalised by nominal capacity. `voltage_mode`
selects "normalised" (default, cross-chemistry) or "absolute".

The two modes form the voltage-normalisation ablation:
  * "normalised": each cell mapped to its own [0,1] window. Cross-chemistry comparable.
  * "absolute": a SINGLE shared voltage grid [abs_v_min, abs_v_max] for EVERY cell (as in
    Severson, whose LFP cells all share ~2.0-3.5 V). Across chemistries this is the WRONG
    thing to do -- an NMC cell (2.5-4.2 V) and an LFP cell (2.0-3.6 V) get sampled on the
    same grid, so regions one chemistry never visits are extrapolated flat, manufacturing
    a large spurious "chemistry gap". Running this mode is how we MEASURE that artefact.
Note: for a single cell in isolation the two modes yield the same Delta-Q statistics (a
linear x-axis remap does not change variance/min/skew/kurtosis of the Q values). The modes
diverge only ACROSS cells with different voltage windows -- which is exactly the setting
this paper studies.

Only features that are recoverable across ALL benchmark datasets are computed here:
Delta-Q(V) statistics and capacity-fade-curve statistics. Temperature- and
internal-resistance-based features from Severson's "full" model are intentionally omitted
from the cross-chemistry feature set because several datasets lack them; including them for
some chemistries and not others would confound the transfer comparison. They can be added
per-dataset for the in-distribution Severson reproduction only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kurtosis, skew

from xchem.data.labels import reference_capacity, smooth_capacity
from xchem.data.schema import CellRecord

__all__ = [
    "FeatureConfig",
    "FEATURE_NAMES",
    "SEVERSON_DISCHARGE_FEATURES",
    "SEVERSON_VARIANCE_FEATURES",
    "qv_curve",
    "delta_q",
    "extract_features",
]

# Small floor so log10 of a non-positive statistic never blows up. Applied to |stat|.
_LOG_EPS = 1e-10


@dataclass(frozen=True)
class FeatureConfig:
    early_cycle: int = 10
    late_cycle: int = 100
    grid_points: int = 1000
    voltage_mode: str = "normalised"   # "normalised" | "absolute"
    fade_first: int = 2                # capacity-fade curve fit start cycle
    fade_last: int = 100               # ... end cycle
    # Shared voltage grid for absolute mode. Default is Severson's LFP window; read the
    # dataset's own Vdlin for exact reproduction. Ignored in normalised mode.
    abs_v_min: float = 2.0
    abs_v_max: float = 3.6
    # Capacity reference for normalising Q: the nameplate ("nominal", the benchmark default) or the
    # cell's own measured initial capacity ("initial", median of the first five cycles, the same
    # reference the end-of-life label uses). The latter removes any actual-to-nameplate ratio.
    capacity_ref: str = "nominal"

    def __post_init__(self) -> None:
        if self.voltage_mode not in ("normalised", "absolute"):
            raise ValueError(f"voltage_mode must be normalised|absolute, got {self.voltage_mode}")
        if self.capacity_ref not in ("nominal", "initial"):
            raise ValueError(f"capacity_ref must be nominal|initial, got {self.capacity_ref}")
        if self.late_cycle <= self.early_cycle:
            raise ValueError("late_cycle must exceed early_cycle")
        if self.grid_points < 10:
            raise ValueError("grid_points too small")
        if self.abs_v_max <= self.abs_v_min:
            raise ValueError("abs_v_max must exceed abs_v_min")


# Order is fixed and load-bearing: models consume a matrix whose columns are THESE names.
FEATURE_NAMES: tuple[str, ...] = (
    "dq_log_var",     # log10(variance of Delta-Q(V))  -- Severson's single best feature
    "dq_log_min",     # log10(|min of Delta-Q(V)|)
    "dq_log_mean",    # log10(|mean of Delta-Q(V)|)
    "dq_skew",        # skewness of Delta-Q(V)
    "dq_kurt",        # kurtosis of Delta-Q(V)
    "fade_slope",     # slope of discharge-capacity vs cycle over [fade_first, fade_last]
    "fade_intercept", # intercept of that linear fit
    "qd_cycle2",      # discharge capacity at cycle 2 (normalised)
    "qd_max_minus_c2",# max discharge capacity minus cycle-2 capacity
    "qd_var_2_100",   # variance of discharge capacity over the early window
)

# Exact feature subsets of Severson et al. (2019), verified against their Supplementary
# Table 1. Used for the in-distribution reproduction gate so we match their models exactly;
# the cross-chemistry experiments use the fuller FEATURE_NAMES bank.
#   "Variance" model = 1 feature; "Discharge" model = 6 features.
# (dq_log_mean, fade_slope/intercept, qd_var_2_100 are NOT Severson Discharge-model
# features -- fade slope/intercept belong to the Full model, which also needs temperature
# and internal-resistance channels that most cross-chemistry datasets lack, so the Full
# model is not part of the transfer feature set.)
SEVERSON_VARIANCE_FEATURES: tuple[str, ...] = ("dq_log_var",)
SEVERSON_DISCHARGE_FEATURES: tuple[str, ...] = (
    "dq_log_min",
    "dq_log_var",
    "dq_skew",
    "dq_kurt",
    "qd_cycle2",
    "qd_max_minus_c2",
)


def qv_curve(
    cell: CellRecord, cycle_index: int, cfg: FeatureConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (voltage_grid, Q_on_grid) for one cycle's DISCHARGE curve.

    Q is normalised by nominal capacity (or by the measured initial capacity, per
    cfg.capacity_ref). The voltage grid is either the shared absolute [abs_v_min, abs_v_max]
    or the normalised [0, 1], per cfg.voltage_mode. Capacity is interpolated
    onto the grid as a monotone function of voltage.

    Discharge curves are recorded with voltage DECREASING as capacity accumulates. We sort
    by voltage ascending and interpolate Q(V); np.interp requires increasing x.
    """
    cyc = cell.curve(cycle_index)
    v = np.asarray(cyc.voltage_v, dtype=float)
    q = np.asarray(cyc.capacity_ah, dtype=float) / _capacity_scale(cell, cfg)

    if cfg.voltage_mode == "normalised":
        v = (v - cell.v_min_v) / (cell.v_max_v - cell.v_min_v)
        lo, hi = 0.0, 1.0
    else:
        # Shared grid across ALL cells -- deliberately NOT the cell's own cutoffs, so that
        # cross-chemistry mismatch shows up as extrapolated flats (the artefact we measure).
        lo, hi = cfg.abs_v_min, cfg.abs_v_max

    grid = np.linspace(lo, hi, cfg.grid_points)

    # Sort by voltage ascending, drop duplicate voltages (keep first Q) so interp is defined.
    order = np.argsort(v)
    v_sorted, q_sorted = v[order], q[order]
    v_unique, keep = np.unique(v_sorted, return_index=True)
    # np.unique returns first occurrences; for a monotone discharge that is fine.
    q_unique = q_sorted[keep]

    # Interpolate; outside the measured range, hold the endpoint value (np.interp default).
    q_grid = np.interp(grid, v_unique, q_unique)
    return grid, q_grid


def _capacity_scale(cell: CellRecord, cfg: FeatureConfig) -> float:
    """Capacity used to normalise Q: nameplate, or the cell's measured initial capacity."""
    if cfg.capacity_ref == "initial":
        return reference_capacity(cell)
    return cell.nominal_capacity_ah


def delta_q(cell: CellRecord, cfg: FeatureConfig) -> NDArray[np.float64]:
    """Delta-Q(V) = Q_late(V) - Q_early(V) on the shared grid, for one cell."""
    _, q_early = qv_curve(cell, cfg.early_cycle, cfg)
    _, q_late = qv_curve(cell, cfg.late_cycle, cfg)
    return q_late - q_early


def _safe_log10_abs(x: float) -> float:
    return float(np.log10(max(abs(x), _LOG_EPS)))


def _smoothed_capacity(cell: CellRecord, cfg: FeatureConfig | None = None
                       ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(cycle_index, median-smoothed normalised discharge capacity) for the whole cell.

    Capacity is median-smoothed before any capacity-based feature is computed, exactly as it
    is for the EOL label. Without this, a single-cycle measurement glitch (a spurious
    high-capacity reading) leaks straight into `qd_max` and destroys the fit.
    """
    idx, cap = cell.discharge_capacity_series()
    cap_norm = smooth_capacity(cap) / _capacity_scale(cell, cfg or FeatureConfig())
    return idx, cap_norm


def _fade_fit(cell: CellRecord, cfg: FeatureConfig, idx: NDArray, cap_norm: NDArray
              ) -> tuple[float, float, float]:
    """Linear fit of (smoothed) discharge capacity vs cycle over [fade_first, fade_last].
    Returns (slope, intercept, variance-of-capacity-in-window)."""
    mask = (idx >= cfg.fade_first) & (idx <= cfg.fade_last)
    xi, yi = idx[mask].astype(float), cap_norm[mask]
    if xi.size < 2:
        return 0.0, float(yi.mean()) if yi.size else 0.0, 0.0
    slope, intercept = np.polyfit(xi, yi, 1)
    return float(slope), float(intercept), float(np.var(yi))


def extract_features(cell: CellRecord, cfg: FeatureConfig | None = None) -> NDArray[np.float64]:
    """Compute the fixed-order feature vector for one cell.

    Raises if the cell lacks the cycles the config needs -- callers must filter to
    benchmark-eligible cells (>= late_cycle cycles) first.
    """
    cfg = cfg or FeatureConfig()

    dq = delta_q(cell, cfg)
    dq_var = float(np.var(dq))
    dq_min = float(np.min(dq))
    dq_mean = float(np.mean(dq))
    dq_skew = float(skew(dq)) if np.std(dq) > 0 else 0.0
    # fisher=False -> Pearson (non-excess) kurtosis, normal -> 3, matching Severson's
    # convention (and MATLAB kurtosis()). scipy's DEFAULT is Fisher/excess (normal -> 0),
    # which would silently offset this feature by 3 and break the reproduction gate.
    dq_kurt = float(kurtosis(dq, fisher=False)) if np.std(dq) > 0 else 0.0

    idx, cap_norm = _smoothed_capacity(cell, cfg)
    slope, intercept, qd_var = _fade_fit(cell, cfg, idx, cap_norm)

    qd_c2 = float(cap_norm[np.flatnonzero(idx == cfg.fade_first)[0]]) if np.any(idx == cfg.fade_first) else float(cap_norm[0])
    window_mask = (idx >= cfg.fade_first) & (idx <= cfg.fade_last)
    qd_max = float(np.max(cap_norm[window_mask])) if np.any(window_mask) else qd_c2

    feats = np.array([
        _safe_log10_abs(dq_var),
        _safe_log10_abs(dq_min),
        _safe_log10_abs(dq_mean),
        dq_skew,
        dq_kurt,
        slope,
        intercept,
        qd_c2,
        qd_max - qd_c2,
        qd_var,
    ], dtype=float)

    if not np.all(np.isfinite(feats)):
        bad = [FEATURE_NAMES[i] for i in np.flatnonzero(~np.isfinite(feats))]
        raise ValueError(f"{cell.cell_id}: non-finite features {bad}")
    return feats
