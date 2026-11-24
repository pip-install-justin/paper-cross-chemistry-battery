"""Metric tests.

These are deliberately paranoid. The failure mode they guard against is the one that
silently invalidates a whole paper: scoring in log space and reporting the number as
"RMSE (cycles)", or letting a sign/denominator slip in MAPE.
"""

from __future__ import annotations

import numpy as np
import pytest

from xchem.eval.metrics import (
    evaluate,
    from_log10,
    mae,
    mape,
    mape_from_log10,
    rmse,
    rmse_from_log10,
)


def test_rmse_hand_computed():
    y_true = [100.0, 200.0, 300.0]
    y_pred = [110.0, 190.0, 330.0]
    # residuals: -10, +10, -30 -> mean square = (100 + 100 + 900) / 3 = 366.666...
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(1100.0 / 3.0))


def test_mae_hand_computed():
    assert mae([100.0, 200.0, 300.0], [110.0, 190.0, 330.0]) == pytest.approx(50.0 / 3.0)


def test_mape_hand_computed():
    y_true = [100.0, 200.0, 400.0]
    y_pred = [110.0, 180.0, 400.0]
    # 10/100 = 0.10, 20/200 = 0.10, 0/400 = 0.0 -> mean 0.0666... -> 6.666...%
    assert mape(y_true, y_pred) == pytest.approx(100.0 * (0.10 + 0.10 + 0.0) / 3.0)


def test_perfect_prediction_is_zero_error():
    y = [150.0, 800.0, 2300.0]
    assert rmse(y, y) == pytest.approx(0.0)
    assert mape(y, y) == pytest.approx(0.0)
    assert mae(y, y) == pytest.approx(0.0)


def test_mape_is_asymmetric_and_uses_true_in_denominator():
    # Guard against dividing by the prediction, or by (true+pred)/2 (that would be sMAPE).
    assert mape([100.0], [150.0]) == pytest.approx(50.0)
    assert mape([150.0], [100.0]) == pytest.approx(100.0 * (50.0 / 150.0))


def test_rmse_is_symmetric():
    assert rmse([100.0], [150.0]) == pytest.approx(rmse([150.0], [100.0]))


def test_from_log10_roundtrip():
    cycles = np.array([150.0, 500.0, 2300.0])
    assert from_log10(np.log10(cycles)) == pytest.approx(cycles)


def test_log_space_metrics_equal_cycle_space_metrics():
    """The critical invariant: scoring via the log10 helpers must equal scoring in cycles."""
    rng = np.random.default_rng(0)
    y_true = rng.uniform(150.0, 2300.0, size=64)
    y_pred = y_true * rng.uniform(0.8, 1.25, size=64)

    assert rmse_from_log10(np.log10(y_true), np.log10(y_pred)) == pytest.approx(rmse(y_true, y_pred))
    assert mape_from_log10(np.log10(y_true), np.log10(y_pred)) == pytest.approx(mape(y_true, y_pred))


def test_log_space_rmse_differs_from_naive_log_rmse():
    """A log-space RMSE is NOT the cycle-space RMSE. This test pins that they differ,
    so nobody 'simplifies' rmse_from_log10 into rmse-on-logs."""
    y_true = np.array([150.0, 2300.0])
    y_pred = np.array([200.0, 2000.0])
    naive_log_rmse = rmse(np.log10(y_true), np.log10(y_pred))
    true_cycle_rmse = rmse_from_log10(np.log10(y_true), np.log10(y_pred))
    assert not np.isclose(naive_log_rmse, true_cycle_rmse)
    assert true_cycle_rmse > 100.0  # in cycles
    assert naive_log_rmse < 1.0  # in log units


def test_evaluate_log_space_flag():
    y_true = np.array([150.0, 800.0, 2300.0])
    y_pred = np.array([160.0, 780.0, 2400.0])
    direct = evaluate(y_true, y_pred)
    via_log = evaluate(np.log10(y_true), np.log10(y_pred), log_space=True)
    assert direct["rmse"] == pytest.approx(via_log["rmse"])
    assert direct["mape"] == pytest.approx(via_log["mape"])
    assert direct["n"] == via_log["n"] == 3


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        rmse([1.0, 2.0], [1.0])


def test_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        rmse([], [])


def test_non_finite_raises():
    with pytest.raises(ValueError, match="non-finite"):
        rmse([1.0, 2.0], [1.0, np.nan])
    with pytest.raises(ValueError, match="non-finite"):
        rmse([1.0, np.inf], [1.0, 2.0])


def test_mape_rejects_implausible_cycle_life():
    with pytest.raises(ValueError, match="ill-defined"):
        mape([0.0, 500.0], [10.0, 500.0])


def test_metrics_are_scale_correct_on_severson_magnitudes():
    """Sanity check against the magnitudes in the literature: a ~10% MAPE on cells with
    ~800-cycle mean life should give an RMSE on the order of 100 cycles, not 0.04 (log)."""
    rng = np.random.default_rng(1)
    y_true = rng.uniform(300.0, 1500.0, size=200)
    y_pred = y_true * (1.0 + rng.normal(0.0, 0.10, size=200))
    m = evaluate(y_true, y_pred)
    assert 5.0 < m["mape"] < 15.0
    assert 30.0 < m["rmse"] < 250.0
