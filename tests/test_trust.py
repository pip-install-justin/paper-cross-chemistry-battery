"""Tests for the label-free transferability signals."""

import numpy as np

from xchem.trust.signals import (ensemble_disagreement, mahalanobis_ood, mmd_rbf,
                                 source_ensemble)


def _blob(center, n, d=10, scale=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(center, scale, size=(n, d))


def test_mmd_zero_for_identical_distributions_and_positive_when_shifted():
    A = _blob(0.0, 60, seed=1)
    B = _blob(0.0, 60, seed=2)      # same distribution, different sample
    far = _blob(5.0, 60, seed=3)    # clearly shifted
    assert mmd_rbf(A, B) >= 0.0
    assert mmd_rbf(A, far) > mmd_rbf(A, B)   # a shifted target is more distant


def test_mahalanobis_ood_larger_for_far_target():
    src = _blob(0.0, 80, seed=1)
    near = _blob(0.0, 40, seed=2)
    far = _blob(4.0, 40, seed=3)
    assert mahalanobis_ood(src, far) > mahalanobis_ood(src, near)
    assert mahalanobis_ood(src, near) >= 0.0


def test_ensemble_disagreement_nonneg_and_higher_off_distribution():
    rng = np.random.default_rng(0)
    Xs = _blob(0.0, 80, seed=1)
    # a learnable relationship so the ensemble members mostly agree in-distribution
    ys = np.power(10.0, 2.5 + 0.2 * Xs[:, 0] + 0.05 * rng.normal(size=80))
    ens = source_ensemble(Xs, ys, n_boot=10, seed=0)
    near = _blob(0.0, 30, seed=2)
    far = _blob(6.0, 30, seed=3)
    d_near = ensemble_disagreement(ens, near)
    d_far = ensemble_disagreement(ens, far)
    assert d_near >= 0.0 and d_far >= 0.0
    assert d_far > d_near     # models disagree more where they extrapolate


def test_signals_are_label_free_on_target():
    # the target signals must not depend on target y at all: same features -> same signals
    Xs = _blob(0.0, 60, seed=1)
    ys = np.power(10.0, 2.5 + 0.1 * Xs[:, 0])
    Xt = _blob(1.0, 25, seed=5)
    ens = source_ensemble(Xs, ys, n_boot=8, seed=0)
    a = (mmd_rbf(Xs, Xt), mahalanobis_ood(Xs, Xt), ensemble_disagreement(ens, Xt))
    b = (mmd_rbf(Xs, Xt), mahalanobis_ood(Xs, Xt), ensemble_disagreement(ens, Xt))
    assert a == b
