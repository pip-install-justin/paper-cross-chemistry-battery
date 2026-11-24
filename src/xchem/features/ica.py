"""Incremental-capacity (dQ/dV) early-cycle features -- the wider feature family.

The Severson Delta-Q(V) summary statistics are one early-cycle signal family; the early-cycle
literature uses a much wider signal set -- above all incremental-capacity analysis (ICA): the peaks
of dQ/dV(V), whose height and voltage position track loss of lithium inventory and loss of active
material. These features test whether a second standard early-cycle signal family transfers
across chemistries.

We compute ICA from the SAME discharge Q(V) curves the benchmark already uses (cycles 10 and 100),
so this needs no new data. dQ/dV is differentiated on the per-cell normalised voltage grid and
Gaussian-smoothed (the derivative of interpolated public data is noisy). We report, per cell:
  * the incremental-capacity PEAK HEIGHT and PEAK VOLTAGE at cycle 10 and at cycle 100;
  * their cycle-10->100 SHIFTS (the aging signature ICA is prized for); and
  * log-variance / log-|min| of the DIFFERENCE curve dQ/dV_100 - dQ/dV_10, the ICA analogue of
    Severson's best Delta-Q(V) statistic.

Limitation: differential-capacity peak resolution is limited by the moderate discharge rates and
sampling of these public cyclers; clean mode attribution needs near-equilibrium (<C/20) data none
of them provide. We therefore read these as coarse ICA summaries, computed identically across
every group, which is what the transfer comparison needs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from xchem.data.schema import CellRecord
from xchem.features.severson import FeatureConfig, qv_curve

__all__ = ["ICA_FEATURE_NAMES", "incremental_capacity", "ica_features"]

# Fixed column order for the ICA feature block.
ICA_FEATURE_NAMES: tuple[str, ...] = (
    "ica_peakh_10",     # log10 incremental-capacity peak height at cycle 10
    "ica_peakh_100",    # log10 IC peak height at cycle 100
    "ica_dpeakh",       # IC peak-height change, cycle 10 -> 100
    "ica_peakv_10",     # voltage (normalised) of the IC peak at cycle 10
    "ica_dpeakv",       # IC peak-voltage shift, cycle 10 -> 100
    "ica_log_dvar",     # log10 variance of (dQ/dV_100 - dQ/dV_10) -- ICA analogue of dq_log_var
    "ica_log_dmin",     # log10 |min of (dQ/dV_100 - dQ/dV_10)|
)

_LOG_EPS = 1e-10
_SMOOTH_SIGMA_FRAC = 0.015  # Gaussian smoothing sigma as a fraction of the grid length


def _log10_abs(x: float) -> float:
    return float(np.log10(max(abs(float(x)), _LOG_EPS)))


def incremental_capacity(
    v_grid: NDArray[np.float64], q_grid: NDArray[np.float64], *, sigma_frac: float = _SMOOTH_SIGMA_FRAC
) -> NDArray[np.float64]:
    """dQ/dV on the given (monotone-increasing) voltage grid, Gaussian-smoothed.

    Q(V) is the discharge capacity as a function of voltage. dQ/dV is computed by central
    differences and smoothed with a Gaussian whose width scales with the grid, since the
    derivative of interpolated public-cycler data is noisy. Returned with the sign convention of
    the raw derivative; callers take magnitudes for peak heights.
    """
    v = np.asarray(v_grid, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    ic = np.gradient(q, v)
    sigma = max(1.0, sigma_frac * v.size)
    return gaussian_filter1d(ic, sigma=sigma, mode="nearest")


def ica_features(cell: CellRecord, cfg: FeatureConfig | None = None,
                 *, sigma_frac: float = _SMOOTH_SIGMA_FRAC) -> NDArray[np.float64]:
    """The fixed-order ICA feature vector for one cell (see ICA_FEATURE_NAMES).

    Uses the cell's cycle-`early_cycle` and cycle-`late_cycle` discharge Q(V) curves on the
    per-cell normalised voltage grid, so peak voltages are comparable across chemistries.
    `sigma_frac` sets the dQ/dV smoothing width (as a fraction of the grid); it is exposed so a
    robustness sweep can confirm the transfer result is not an artefact of the smoothing choice.
    Raises if the required cycles are absent (callers filter to eligible cells first)."""
    cfg = cfg or FeatureConfig()
    v10, q10 = qv_curve(cell, cfg.early_cycle, cfg)
    v100, q100 = qv_curve(cell, cfg.late_cycle, cfg)

    ic10 = incremental_capacity(v10, q10, sigma_frac=sigma_frac)
    ic100 = incremental_capacity(v100, q100, sigma_frac=sigma_frac)

    a10, a100 = np.abs(ic10), np.abs(ic100)
    peakh_10 = float(np.max(a10))
    peakh_100 = float(np.max(a100))
    peakv_10 = float(v10[int(np.argmax(a10))])
    peakv_100 = float(v100[int(np.argmax(a100))])

    d_ic = ic100 - ic10
    feats = np.array([
        _log10_abs(peakh_10),
        _log10_abs(peakh_100),
        peakh_100 - peakh_10,
        peakv_10,
        peakv_100 - peakv_10,
        _log10_abs(float(np.var(d_ic))),
        _log10_abs(float(np.min(d_ic))),
    ], dtype=float)

    if not np.all(np.isfinite(feats)):
        bad = [ICA_FEATURE_NAMES[i] for i in np.flatnonzero(~np.isfinite(feats))]
        raise ValueError(f"{cell.cell_id}: non-finite ICA features {bad}")
    return feats
