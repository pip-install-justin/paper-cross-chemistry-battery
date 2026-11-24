"""The grading decision, its cost matrix, and the cost of chemistry shift.

All monetary quantities are per kWh of graded cell capacity, so the comparison is invariant to
the (chemistry-dependent) cell size; the pack-availability helper converts to $/MWh-deployed.

Parameter provenance (ranges; the paper's claims rest on the sweep over them, never a point):
  * c_rep  (new-cell replacement)      LFP $81/kWh, NMC $128/kWh, stationary segment $70/kWh
                                       -- BloombergNEF Dec-2025 pack-price survey.
  * v      (tested/graded cell value)  ~$62-72/kWh after test+screen -- Dong et al., iScience
                                       (2023), second-life electric-vehicle battery costs.
  * VOLL   (value of lost load)        ~$12/kWh representative; off-grid/critical-backup at the
                                       high end of a broad $1-$50+/kWh range (Sullivan et al. 2015;
                                       Schroeder and Kuckshinrichs 2015).
  * C_fail = replacement + downtime energy-at-risk (VOLL x energy unserved during the swap).
  * C_waste = residual value of a good cell scrapped (a pure opportunity cost).
The asymmetry C_fail >> C_waste is the whole point: a False Accept fails a fielded pack; a False
Reject only throws away residual value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["CostParams", "SCENARIOS", "grade", "cell_costs", "summary",
           "cost_of_chemistry_shift", "pack_availability_cost_per_mwh"]


@dataclass(frozen=True)
class CostParams:
    """Grading policy + per-kWh cost matrix.

    tau: required-life threshold (cycles). A cell is graded ACCEPT iff predicted life >= tau.
    c_fail: cost of a False Accept, $/kWh (replacement + downtime/availability).
    c_waste: cost of a False Reject, $/kWh (residual value of a scrapped good cell).
    Diagonal (True Accept / True Reject) costs are 0, so grading REGRET == realised cost and the
    oracle (grade-by-truth) floor is 0 by construction.
    """

    tau: float = 500.0
    c_fail: float = 140.0     # ~ NMC replacement $128/kWh + a modest downtime term
    c_waste: float = 65.0     # ~ tested-cell residual value $/kWh

    def __post_init__(self) -> None:
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        if self.c_fail < 0 or self.c_waste < 0:
            raise ValueError("costs must be non-negative")


# Two calibration end-points; conclusions are checked at BOTH (and across the full sweep).
SCENARIOS = {
    # low-value grid-connected stationary storage: cheap LFP replacement, modest availability cost
    "stationary": CostParams(tau=500.0, c_fail=100.0, c_waste=65.0),
    # off-grid / critical-backup: replacement + high value-of-lost-load during the swap window
    "offgrid": CostParams(tau=500.0, c_fail=260.0, c_waste=65.0),
}


def grade(life: NDArray, tau: float) -> NDArray:
    """Accept (True) iff life >= tau. Applied identically to predictions and to true labels."""
    return np.asarray(life, dtype=float) >= tau


def cell_costs(y_true: NDArray, y_pred: NDArray, p: CostParams) -> NDArray:
    """Per-cell grading cost ($/kWh) under policy p. Vectorised."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    true_ok = yt >= p.tau
    pred_ok = yp >= p.tau
    cost = np.zeros_like(yt)
    cost[pred_ok & ~true_ok] = p.c_fail    # False Accept: deployed a cell that dies early
    cost[~pred_ok & true_ok] = p.c_waste   # False Reject: scrapped a good cell
    return cost


def summary(y_true: NDArray, y_pred: NDArray, p: CostParams) -> dict:
    """Grading outcome rates and mean cost ($/kWh) for one method x fold slice.

    Because the oracle floor is 0, mean_cost IS the grading regret for this slice.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    true_ok = yt >= p.tau
    pred_ok = yp >= p.tau
    fa = float(np.mean(pred_ok & ~true_ok))
    fr = float(np.mean(~pred_ok & true_ok))
    return {"mean_cost": float(cell_costs(yt, yp, p).mean()),
            "misgrade_rate": float(np.mean(pred_ok != true_ok)),
            "false_accept_rate": fa, "false_reject_rate": fr,
            "n": int(yt.size), "accept_rate_true": float(np.mean(true_ok))}


def cost_of_chemistry_shift(y_true: NDArray, y_pred_cross: NDArray, y_pred_within: NDArray,
                            p: CostParams) -> float:
    """cross-chemistry regret minus within-chemistry regret, $/kWh, on the same target cells.

    The dollar restatement of the paper: the extra cost of forcing the grader across a chemistry
    boundary, over and above the cost of the prediction error a chemistry-matched model still makes.
    """
    return summary(y_true, y_pred_cross, p)["mean_cost"] - summary(y_true, y_pred_within, p)["mean_cost"]


def pack_availability_cost_per_mwh(false_accept_rate: float, p: CostParams,
                                   *, horizon_years: float = 10.0) -> float:
    """Translate a False-Accept rate into an installation-scale $/MWh-deployed figure via a
    minimal pack-availability model.

    A batch graded ACCEPT is deployed; a fraction (the False Accepts among accepted cells) die
    prematurely and force replacement/availability events over the horizon. The per-MWh cost is
    the False-Accept rate times the per-unit failure cost, expressed per MWh of deployed capacity.
    This is a deliberately simple, transparent bridge -- its role is to put the grading error on an
    energy-systems scale, and it is swept alongside the cost parameters.
    """
    # c_fail is $/kWh -> $/MWh is x1000; scale by the share of deployed cells that are False Accepts.
    return float(false_accept_rate * p.c_fail * 1000.0)
