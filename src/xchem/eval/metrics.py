"""Metrics for cycle-life prediction.

Two metrics are reported:
  * RMSE, in cycles
  * MAPE, in percent

Both are computed in CYCLE space, never in log space. Models in this repo regress
log10(cycle life) -- following Severson et al. (2019), because cycle life spans
~150-2300 cycles and a log target keeps the loss from being dominated by long-lived
cells -- so predictions must be mapped back to cycles before scoring. Scoring in log
space and reporting it as "RMSE (cycles)" is a real and easy-to-make error; the
`from_log10` helpers exist so that conversion happens in exactly one place.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "rmse",
    "mape",
    "mae",
    "from_log10",
    "rmse_from_log10",
    "mape_from_log10",
    "evaluate",
]

# Cycle lives below this are physically implausible for the cells in this corpus and
# almost always indicate a labelling or unit bug upstream. Fail loudly rather than
# silently producing a huge MAPE.
_MIN_PLAUSIBLE_CYCLE_LIFE = 1.0


def _check(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[NDArray, NDArray]:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        raise ValueError("empty input")
    if not np.all(np.isfinite(yt)):
        raise ValueError("y_true contains non-finite values")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_pred contains non-finite values")
    return yt, yp


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root-mean-square error, in cycles."""
    yt, yp = _check(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error, in cycles."""
    yt, yp = _check(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute percentage error, in percent (i.e. 9.1 means 9.1%).

    Raises if any true cycle life is implausibly small, since MAPE is undefined at
    zero and explodes near it.
    """
    yt, yp = _check(y_true, y_pred)
    if np.any(yt < _MIN_PLAUSIBLE_CYCLE_LIFE):
        raise ValueError(
            f"y_true contains cycle lives < {_MIN_PLAUSIBLE_CYCLE_LIFE}; "
            "MAPE is ill-defined. Check the label pipeline."
        )
    return float(np.mean(np.abs((yt - yp) / yt)) * 100.0)


def from_log10(y_log10: ArrayLike) -> NDArray:
    """Map a log10(cycle life) prediction back to cycles."""
    yl = np.asarray(y_log10, dtype=float).ravel()
    if not np.all(np.isfinite(yl)):
        raise ValueError("log10 predictions contain non-finite values")
    return np.power(10.0, yl)


def rmse_from_log10(y_true_log10: ArrayLike, y_pred_log10: ArrayLike) -> float:
    """RMSE in CYCLES, given both arguments in log10 space."""
    return rmse(from_log10(y_true_log10), from_log10(y_pred_log10))


def mape_from_log10(y_true_log10: ArrayLike, y_pred_log10: ArrayLike) -> float:
    """MAPE in percent, given both arguments in log10 space."""
    return mape(from_log10(y_true_log10), from_log10(y_pred_log10))


def evaluate(y_true: ArrayLike, y_pred: ArrayLike, *, log_space: bool = False) -> dict[str, float]:
    """Compute the full metric set.

    Args:
        y_true, y_pred: targets and predictions.
        log_space: if True, both are log10(cycle life) and are converted to cycles first.

    Returns:
        dict with rmse (cycles), mape (percent), mae (cycles), n (count).
    """
    if log_space:
        y_true = from_log10(y_true)
        y_pred = from_log10(y_pred)
    yt, yp = _check(y_true, y_pred)
    return {
        "rmse": rmse(yt, yp),
        "mape": mape(yt, yp),
        "mae": mae(yt, yp),
        "n": int(yt.size),
    }
