"""Tests for the tabular MixStyle featurizer (backbone.MixStyleFeaturizer).

MixStyle mixes each SAMPLE's feature-wise (dim=1) statistics with those of a randomly paired
partner. Because per-sample feature-wise statistics differ across samples, this must change the
activations in training (mixing BATCH-dimension statistics with a row-permuted partner would be a
numerical no-op, since a permutation leaves them unchanged). In eval mode, and on a single-sample
batch, it must be the identity.
"""

from __future__ import annotations

import torch

from xchem.models.backbone import MixStyleFeaturizer


def _varied_batch(n: int = 8, d: int = 16, seed: int = 0) -> torch.Tensor:
    """A batch whose rows have clearly DIFFERENT feature-wise mean and std."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(1, n + 1):
        # per-sample mean ~= i, per-sample std ~= 0.5*i: distinct feature-wise stats per row
        rows.append(torch.randn(d, generator=g) * (0.5 * i) + float(i))
    return torch.stack(rows)


def test_mixstyle_is_not_identity_in_training():
    ms = MixStyleFeaturizer(n_features=4, hidden=16, alpha=0.1)
    ms.train()
    ms.p = 1.0  # always fire, so the test is deterministic about whether MixStyle applies
    z = _varied_batch(n=8, d=16)
    torch.manual_seed(123)
    out = ms._mixstyle(z)
    assert out.shape == z.shape
    # Mixing per-sample statistics must actually change the activations.
    assert (out - z).abs().max().item() > 1e-3


def test_mixstyle_is_identity_in_eval():
    ms = MixStyleFeaturizer(n_features=4, hidden=16)
    ms.eval()
    ms.p = 1.0
    z = _varied_batch(n=8, d=16)
    out = ms._mixstyle(z)
    assert torch.equal(out, z)


def test_mixstyle_preserves_shape_through_forward():
    ms = MixStyleFeaturizer(n_features=4, hidden=16)
    ms.train()
    ms.p = 1.0
    x = torch.randn(8, 4)
    out = ms(x)
    assert out.shape == (8, 16)


def test_mixstyle_identity_on_single_sample_batch():
    # With a single sample there is no partner to mix with; must be a safe no-op.
    ms = MixStyleFeaturizer(n_features=4, hidden=16)
    ms.train()
    ms.p = 1.0
    z = torch.randn(1, 16)
    out = ms._mixstyle(z)
    assert torch.equal(out, z)
