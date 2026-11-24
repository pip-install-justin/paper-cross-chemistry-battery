"""1D-CNN that learns its own representation from the raw Delta-Q(V) curve.

The DG methods all consume the same 10 hand-crafted features, so a model that learns its OWN
features from the raw early-cycle signal tests whether it would transfer where they do not. We
therefore feed the full Delta-Q(V) discharge-difference curve (not its summary statistics) to a
small 1D convolutional network and evaluate it under the identical leave-one-chemistry-out
protocol. If it, too, fails to beat the linear baseline off-chemistry, the failure is in the
SIGNAL, not the featurisation or the architecture.

The net is deliberately small (few hundred training cells): two conv blocks, global average
pooling, a linear head, heavy dropout. Target is standardised log10 cycle life; predictions are
returned in cycle space and clipped by the caller, exactly as for the feature-based models.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

__all__ = ["CurveCNN", "CurveTransformer", "PatchTST", "DLinear",
           "CurveTrainConfig", "train_predict_curve"]


class CurveTransformer(nn.Module):
    """A small self-attention encoder on the raw Delta-Q(V) curve.

    Self-attention is the architecture class of battery foundation models, so this complements
    the 1D-CNN with a Transformer on the same input. The curve is split into patches, linearly
    embedded, given a learned positional code, passed through two self-attention blocks,
    mean-pooled, and mapped to scalar log10 life. If a Transformer that learns its own
    representation from the raw signal also fails to transfer off-chemistry, the failure is in
    the SIGNAL, not the architecture family."""

    def __init__(self, n_points: int, d_model: int = 32, n_heads: int = 4, n_layers: int = 2,
                 patch: int = 8, dropout: float = 0.3):
        super().__init__()
        # pad so the curve divides into whole patches
        self.patch = patch
        self.n_patches = (n_points + patch - 1) // patch
        self.pad = self.n_patches * patch - n_points
        self.embed = nn.Linear(patch, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            x = nn.functional.pad(x, (0, self.pad))
        z = x.unfold(1, self.patch, self.patch)          # (batch, n_patches, patch)
        z = self.embed(z) + self.pos
        z = self.encoder(z)
        z = self.norm(z).mean(dim=1)                     # mean-pool tokens
        return self.head(z).squeeze(-1)


class RevIN(nn.Module):
    """Reversible instance normalization (Kim et al., ICLR 2022), the input front-end of
    PatchTST. It standardizes each curve by its OWN mean and variance across the voltage axis,
    with a learned affine. This is the one piece of modern time-series machinery specifically
    aimed at distribution shift: by removing per-instance level and scale it is the most
    plausible way a sequence model could survive the cross-chemistry scale change. If a
    PatchTST equipped with it still does not transfer, the shift is not a mere scale/level
    artefact that instance-normalization can absorb."""

    def __init__(self, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1))
            self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, n_points)
        mu = x.mean(dim=1, keepdim=True)
        sd = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        x = (x - mu) / sd
        if self.affine:
            x = x * self.weight + self.bias
        return x


class PatchTST(nn.Module):
    """PatchTST (Nie et al., ICLR 2023): RevIN instance-norm, overlapping patch embedding, a
    channel-independent Transformer encoder over the patch tokens, and a flatten head to the
    scalar target. This is the modern patch-Transformer architecture family the battery
    foundation models are built on; it differs from the plain ``CurveTransformer'' above in the
    two ways that matter for shift -- RevIN and overlapping patches with a flatten (not mean-pool)
    head. It is the strongest single sequence model we give the raw curve; if it too fails
    off-chemistry, the barrier is the signal, not the architecture."""

    def __init__(self, n_points: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 3,
                 patch_len: int = 16, stride: int = 8, dropout: float = 0.3):
        super().__init__()
        self.revin = RevIN()
        self.patch_len = patch_len
        self.stride = stride
        self.pad = stride  # PatchTST pads the sequence end by one stride before patching
        self.n_patches = (n_points + self.pad - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.n_patches * d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.revin(x)
        x = nn.functional.pad(x, (0, self.pad))
        z = x.unfold(1, self.patch_len, self.stride)     # (batch, n_patches, patch_len)
        z = self.embed(z) + self.pos
        z = self.encoder(z)
        z = self.norm(z)
        z = self.drop(z.reshape(z.shape[0], -1))         # flatten patch tokens
        return self.head(z).squeeze(-1)


class _MovingAvg(nn.Module):
    """Moving-average trend block with end-padding that preserves length (DLinear's decomp)."""

    def __init__(self, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.avg = nn.AvgPool1d(kernel, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, n_points)
        pad_l = (self.kernel - 1) // 2
        pad_r = self.kernel - 1 - pad_l
        left = x[:, :1].repeat(1, pad_l)
        right = x[:, -1:].repeat(1, pad_r)
        xp = torch.cat([left, x, right], dim=1)
        return self.avg(xp.unsqueeze(1)).squeeze(1)


class DLinear(nn.Module):
    """DLinear (Zeng et al., AAAI 2023): decompose the curve into a moving-average trend and a
    remainder, and apply a separate linear map to each, summed to the scalar target. It is the
    deliberately simple baseline that questions whether Transformers help at all on time series
    -- and it frequently beats them. Here it also probes a specific alternative: a linear model
    on the FULL raw curve (128 points) rather than on the 10 hand-crafted features. If it does
    not beat feature-ERM off-chemistry, the featurisation was not what threw away the signal."""

    def __init__(self, n_points: int, kernel: int = 25, dropout: float = 0.0):
        super().__init__()
        self.decomp = _MovingAvg(kernel)
        self.lin_trend = nn.Linear(n_points, 1)
        self.lin_season = nn.Linear(n_points, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trend = self.decomp(x)
        season = x - trend
        return (self.lin_trend(trend) + self.lin_season(season)).squeeze(-1)


class CurveCNN(nn.Module):
    def __init__(self, n_points: int, channels: int = 16, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=7, padding=3), nn.ReLU(),
            nn.BatchNorm1d(channels), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(channels), nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_points) -> (batch, 1, n_points)
        z = self.features(x.unsqueeze(1)).squeeze(-1)
        return self.head(z).squeeze(-1)


@dataclass
class CurveTrainConfig:
    epochs: int = 300
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-3
    dropout: float = 0.3
    patience: int = 40
    seed: int = 0
    device: str | None = None


def train_predict_curve(
    C_train: np.ndarray, y_train: np.ndarray,
    C_val: np.ndarray, y_val: np.ndarray,
    C_test: np.ndarray,
    cfg: CurveTrainConfig,
    model_kind: str = "cnn",
) -> np.ndarray:
    """Train a raw-curve model (pooled ERM) and return test predictions in CYCLES.

    model_kind selects the architecture: "cnn" (1D convolutional), "transformer" (self-attention),
    "patchtst" or "dlinear".
    C_* are (n, n_points) Delta-Q(V) curves; validation is a target-blind held-out source
    environment (chosen by the caller). Model selection keeps the best-val-MAPE checkpoint.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # standardise inputs (per-point) and target (log10), fit on train only
    mu, sd = C_train.mean(0), C_train.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    yl = np.log10(y_train)
    y_mu, y_sd = float(yl.mean()), float(yl.std() or 1.0)

    def ct(a): return torch.tensor((a - mu) / sd, dtype=torch.float32, device=device)
    def yt(a): return torch.tensor((np.log10(a) - y_mu) / y_sd, dtype=torch.float32, device=device)

    Xtr, ytr = ct(C_train), yt(y_train)
    Xva = ct(C_val)
    Xte = ct(C_test)

    if model_kind == "transformer":
        model = CurveTransformer(C_train.shape[1], dropout=cfg.dropout).to(device)
    elif model_kind == "cnn":
        model = CurveCNN(C_train.shape[1], dropout=cfg.dropout).to(device)
    elif model_kind == "patchtst":
        model = PatchTST(C_train.shape[1], dropout=cfg.dropout).to(device)
    elif model_kind == "dlinear":
        model = DLinear(C_train.shape[1]).to(device)
    else:
        raise ValueError(f"unknown model_kind {model_kind!r}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(cfg.seed)
    n = Xtr.shape[0]

    def val_mape():
        model.eval()
        with torch.no_grad():
            p = model(Xva).cpu().numpy()
        model.train()
        pred = np.power(10.0, p * y_sd + y_mu)
        return float(np.mean(np.abs((y_val - pred) / y_val)) * 100)

    best_val, best_state, no_improve = np.inf, copy.deepcopy(model.state_dict()), 0
    model.train()
    for _ in range(cfg.epochs):
        perm = rng.permutation(n)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        v = val_mape()
        if v < best_val - 1e-6:
            best_val, best_state, no_improve = v, copy.deepcopy(model.state_dict()), 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = model(Xte).cpu().numpy()
    return np.power(10.0, p * y_sd + y_mu)
