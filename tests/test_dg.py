"""Unit tests for the DG algorithms and trainer (CPU, fast).

Guards that every algorithm instantiates, takes finite optimisation steps, reduces loss on
a learnable problem, and predicts the right shape -- and that the trainer's target-blind
selection returns cycle-space predictions.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xchem.models.dg import ALGORITHMS, HParams, make_algorithm
from xchem.models.trainer import TrainConfig, train_and_predict


def _two_env_batch(n_features=8, n=32, seed=0):
    torch.manual_seed(seed)
    mbs = []
    for d in range(3):  # 3 environments
        x = torch.randn(n, n_features)
        y = (x[:, 0] * 0.7 - x[:, 1] * 0.3 + 0.05 * torch.randn(n))
        mbs.append((x, y))
    return mbs


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_algorithm_updates_return_finite_losses(name):
    hp = HParams(penalty_anneal_steps=2)
    model = make_algorithm(name, 8, 3, hp)
    mbs = _two_env_batch()
    for _ in range(5):
        out = model.update(mbs)
    assert all(np.isfinite(v) for v in out.values())


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_algorithm_predict_shape(name):
    model = make_algorithm(name, 8, 3, HParams())
    x = torch.randn(10, 8)
    with torch.no_grad():
        pred = model.predict(x)
    assert pred.shape == (10,)


@pytest.mark.parametrize("name", sorted(ALGORITHMS))
def test_algorithm_reduces_loss_on_learnable_problem(name):
    hp = HParams(lr=1e-2, penalty_anneal_steps=5, penalty_weight=0.1)
    model = make_algorithm(name, 8, 3, hp)
    mbs = _two_env_batch(seed=1)
    first = model.update(mbs)
    losses = []
    for _ in range(80):
        losses.append(model.update(mbs)["loss"])
    # loss at the end should be below the start (allow noise via a min over the tail)
    assert min(losses[-10:]) < first["loss"]


def test_irm_penalty_is_nonnegative():
    model = make_algorithm("irm", 8, 3, HParams())
    mbs = _two_env_batch()
    out = model.update(mbs)
    assert out["irm"] >= -1e-6   # squared-gradient penalty is >= 0


def test_trainer_returns_cycle_space_predictions():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(120, 8))
    ytr = 10 ** (2.7 + 0.3 * Xtr[:, 0] + 0.03 * rng.normal(size=120))
    dtr = np.array([0] * 40 + [1] * 40 + [2] * 40)
    Xva = rng.normal(size=(30, 8))
    yva = 10 ** (2.7 + 0.3 * Xva[:, 0] + 0.03 * rng.normal(size=30))
    Xte = rng.normal(size=(20, 8))
    pred = train_and_predict("erm", Xtr, ytr, dtr, Xva, yva, Xte,
                             HParams(), TrainConfig(steps=100, eval_every=25, patience_evals=4))
    assert pred.shape == (20,)
    assert np.all(pred > 0)           # cycle space, positive
    assert np.all(pred < 1e5)         # sane magnitude


def test_unknown_algorithm_raises():
    with pytest.raises(ValueError, match="unknown algorithm"):
        make_algorithm("nope", 8, 3, HParams())
