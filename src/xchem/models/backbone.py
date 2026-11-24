"""Shared MLP backbone for the DG bake-off.

Every deep method (ERM, DANN, CORAL, IRM, V-REx, GroupDRO, MixStyle) uses the SAME small
network so the comparison is about the training objective, not the architecture -- exactly
the DomainBed discipline. The corpus has ~10 features and a few hundred cells, so the net is
deliberately tiny and regularised; a big network would just overfit and muddy the comparison.

Featurizer: X -> representation (hidden dim).  Regressor: representation -> 1 (log10 life).
Targets are standardised log10(cycle life); predictions are de-standardised and exponentiated
back to cycles by the trainer, never here.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["Featurizer", "Regressor", "MixStyleFeaturizer", "GradientReversal", "grad_reverse"]


class Featurizer(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        d_in = n_features
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d_in = hidden
        self.net = nn.Sequential(*layers)
        self.n_outputs = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Regressor(nn.Module):
    def __init__(self, n_inputs: int):
        super().__init__()
        self.fc = nn.Linear(n_inputs, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z).squeeze(-1)


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, alpha)


class GradientReversal(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grad_reverse(x, self.alpha)


class MixStyleFeaturizer(Featurizer):
    """Featurizer with MixStyle applied to the FIRST hidden activation during training.

    MixStyle (Zhou et al., ICLR 2021) mixes per-SAMPLE feature statistics (mean/std) to
    synthesise novel 'styles', a cheap domain-generalisation regulariser. Each sample's
    "style" is its own feature-wise mean and std computed over the FEATURE dimension
    (dim=1); it is mixed with a randomly paired partner sample's mean/std via a
    Beta(alpha, alpha) coefficient. Disabled at eval.

    Statistics computed over the BATCH dimension (dim=0) would be useless here: a *row-permuted*
    partner has identical batch-dim mean/var, so the mix would be a numerical no-op -- i.e. ERM
    with a different RNG stream. Mixing per-sample statistics over the feature dimension is the
    tabular adaptation and is NOT identity, since per-sample feature-wise statistics differ
    across samples.
    """

    def __init__(self, n_features: int, hidden: int = 64, depth: int = 2, dropout: float = 0.1,
                 p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__(n_features, hidden, depth, dropout)
        self.p = p
        self.alpha = alpha
        self.eps = eps
        # split the net so we can inject MixStyle after the first block (Linear+ReLU+Dropout)
        self.block1 = self.net[:3]
        self.block_rest = self.net[3:]

    def _mixstyle(self, z: torch.Tensor) -> torch.Tensor:
        # Per-SAMPLE instance statistics over the FEATURE dimension (dim=1), each sample mixed
        # with a randomly paired partner sample's statistics. Normalise every sample by its own
        # feature-wise (mean, std), then re-scale by the Beta-convex combination of its own and
        # the partner's (mean, std). Because per-sample feature-wise statistics differ across
        # samples, this is NOT identity (unlike batch-dim mixing with a permuted partner).
        if not self.training or z.size(0) < 2:
            return z
        if torch.rand(1, device=z.device).item() > self.p:
            return z
        mu = z.mean(dim=1, keepdim=True)                       # (B, 1) per-sample mean
        sig = (z.var(dim=1, keepdim=True) + self.eps).sqrt()   # (B, 1) per-sample std
        z_norm = (z - mu) / sig
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((z.size(0), 1)).to(z.device)
        perm = torch.randperm(z.size(0), device=z.device)
        mu_p, sig_p = mu[perm], sig[perm]
        mu_mix = lam * mu + (1 - lam) * mu_p
        sig_mix = lam * sig + (1 - lam) * sig_p
        return z_norm * sig_mix + mu_mix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.block1(x)
        z = self._mixstyle(z)
        return self.block_rest(z)
