"""Tests for the techno-economic decision layer."""

import numpy as np

from xchem.econ.cost import (CostParams, cell_costs, cost_of_chemistry_shift,
                             pack_availability_cost_per_mwh, summary)


def test_cost_matrix_four_outcomes():
    p = CostParams(tau=500.0, c_fail=140.0, c_waste=65.0)
    # cells: (true, pred) -> True Accept, False Accept, False Reject, True Reject
    yt = np.array([600.0, 400.0, 600.0, 400.0])
    yp = np.array([600.0, 600.0, 400.0, 400.0])
    costs = cell_costs(yt, yp, p)
    assert costs[0] == 0.0            # True Accept
    assert costs[1] == 140.0          # False Accept -> c_fail
    assert costs[2] == 65.0           # False Reject -> c_waste
    assert costs[3] == 0.0            # True Reject


def test_false_accept_is_the_costly_error():
    p = CostParams(tau=500.0, c_fail=200.0, c_waste=50.0)
    assert p.c_fail > p.c_waste
    # a model that over-predicts (accepts weak cells) costs more than one that under-predicts
    yt = np.array([300.0, 300.0, 300.0])
    over = np.array([900.0, 900.0, 900.0])    # all False Accept
    under = np.array([100.0, 100.0, 100.0])   # all True Reject (correctly rejects weak cells)
    assert cell_costs(yt, over, p).mean() > cell_costs(yt, under, p).mean()


def test_oracle_floor_is_zero_so_regret_equals_cost():
    p = CostParams()
    yt = np.array([200.0, 700.0, 450.0, 900.0])
    # grading by the TRUE labels incurs zero cost (oracle floor), so regret == realised cost
    assert summary(yt, yt, p)["mean_cost"] == 0.0


def test_summary_rates():
    p = CostParams(tau=500.0)
    yt = np.array([600.0, 400.0, 600.0, 400.0])
    yp = np.array([600.0, 600.0, 400.0, 400.0])
    s = summary(yt, yp, p)
    assert s["false_accept_rate"] == 0.25
    assert s["false_reject_rate"] == 0.25
    assert s["misgrade_rate"] == 0.5
    assert s["n"] == 4


def test_cost_of_chemistry_shift_positive_when_cross_worse():
    p = CostParams(tau=500.0, c_fail=140.0, c_waste=65.0)
    yt = np.array([600.0, 600.0, 400.0, 400.0])
    within = yt.copy()                              # perfect chemistry-matched model -> 0 cost
    cross = np.array([400.0, 400.0, 600.0, 600.0])  # chemistry-blind model mis-grades everything
    shift = cost_of_chemistry_shift(yt, cross, within, p)
    assert shift > 0.0                              # forcing across chemistry costs money


def test_pack_availability_scales_with_false_accept():
    p = CostParams(c_fail=100.0)
    assert pack_availability_cost_per_mwh(0.0, p) == 0.0
    assert pack_availability_cost_per_mwh(0.2, p) == 0.2 * 100.0 * 1000.0
