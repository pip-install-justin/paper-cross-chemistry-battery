"""Smoke tests for the raw-curve learned-representation models (CPU, fast)."""

from __future__ import annotations

import numpy as np
import pytest

from xchem.models.curve_cnn import (
    CurveCNN,
    CurveTransformer,
    DLinear,
    PatchTST,
    CurveTrainConfig,
    train_predict_curve,
)


def test_forward_shape():
    import torch
    model = CurveCNN(n_points=128)
    out = model(torch.randn(8, 128))
    assert out.shape == (8,)


@pytest.mark.parametrize("ctor", [CurveCNN, CurveTransformer, PatchTST, DLinear])
def test_all_architectures_forward_shape(ctor):
    import torch
    model = ctor(n_points=128)
    out = model(torch.randn(8, 128))
    assert out.shape == (8,)


def test_patchtst_revin_is_instance_invariant_to_affine_input():
    """RevIN should make PatchTST's pre-encoder representation robust to a per-instance
    level/scale change: shifting and scaling a whole curve leaves the normalized curve
    unchanged (up to the learned affine, which is shared), a property a scale-shift-robust
    model must have. We check the RevIN front-end directly."""
    import torch
    from xchem.models.curve_cnn import RevIN
    rev = RevIN(affine=False)
    x = torch.randn(4, 128)
    a = rev(x)
    b = rev(3.0 * x + 7.0)  # arbitrary per-tensor affine change
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("kind", ["cnn", "transformer", "patchtst", "dlinear"])
def test_train_predict_all_kinds(kind):
    rng = np.random.default_rng(0)

    def make(n):
        base = rng.normal(size=(n, 64))
        life = 10 ** (2.6 + 0.3 * base[:, :10].mean(1) + 0.03 * rng.normal(size=n))
        return base, life

    Ctr, ytr = make(80)
    Cva, yva = make(30)
    Cte, _ = make(20)
    pred = train_predict_curve(Ctr, ytr, Cva, yva, Cte,
                               CurveTrainConfig(epochs=15, patience=5, seed=0),
                               model_kind=kind)
    assert pred.shape == (20,)
    assert np.all(pred > 0) and np.all(pred < 1e5)


def test_train_predict_returns_positive_cycles():
    rng = np.random.default_rng(0)
    # curves whose mean encodes life
    def make(n):
        base = rng.normal(size=(n, 64))
        life = 10 ** (2.6 + 0.3 * base[:, :10].mean(1) + 0.03 * rng.normal(size=n))
        return base, life
    Ctr, ytr = make(80)
    Cva, yva = make(30)
    Cte, _ = make(20)
    pred = train_predict_curve(Ctr, ytr, Cva, yva, Cte,
                               CurveTrainConfig(epochs=20, patience=5, seed=0))
    assert pred.shape == (20,)
    assert np.all(pred > 0) and np.all(pred < 1e5)
