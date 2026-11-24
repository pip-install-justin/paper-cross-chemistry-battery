"""Trainer for the DG algorithms: standardisation, per-domain minibatching, target-blind
model selection, and prediction back in cycle space.

The trainer owns the two transforms that must live in exactly one place:
  * feature standardisation (fit on TRAIN only);
  * target transform log10(cycle life), standardised (fit on TRAIN only).
Predictions are de-standardised and exponentiated back to CYCLES before they leave the
trainer, so downstream metrics are always in cycles (never log space).

Model selection is target-blind: the caller passes a validation set drawn from a held-out
SOURCE domain, and the trainer keeps the checkpoint with the best validation MAPE. The test
(target) domain is never seen during training or selection.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from xchem.models.dg import HParams, make_algorithm

__all__ = ["TrainConfig", "train_and_predict"]


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 64
    eval_every: int = 25
    patience_evals: int = 20      # early stop if val hasn't improved in this many evals
    seed: int = 0
    device: str | None = None     # None -> cuda if available
    # set by train_and_predict: best MAPE (%) on the held-out SOURCE validation environment, the
    # target-blind score used for training-domain-validation model selection
    best_val_mape: float = float("nan")


def _standardize_fit(a: np.ndarray):
    mu = a.mean(axis=0)
    sd = a.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _domain_indices(domains: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(domains == d) for d in sorted(set(domains.tolist()))]


def train_and_predict(
    algo: str,
    X_train: np.ndarray, y_train: np.ndarray, dom_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray,
    hp: HParams,
    cfg: TrainConfig,
) -> np.ndarray:
    """Train `algo` on the source domains and return test predictions IN CYCLES.

    Args:
        X_train, y_train (cycles), dom_train (int domain ids): source training data.
        X_val, y_val (cycles): target-blind validation (a held-out source domain).
        X_test: target features to predict.
        hp, cfg: hyperparameters and training config.

    Returns:
        Predicted cycle life for X_test, shape (n_test,), in cycles.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # --- transforms, fit on TRAIN only ---
    x_mu, x_sd = _standardize_fit(X_train)
    yl = np.log10(y_train)
    y_mu, y_sd = float(yl.mean()), float(yl.std() or 1.0)

    def xt(a): return torch.tensor((a - x_mu) / x_sd, dtype=torch.float32, device=device)
    def yt(a): return torch.tensor((np.log10(a) - y_mu) / y_sd, dtype=torch.float32, device=device)

    Xtr, ytr = xt(X_train), yt(y_train)
    Xva = xt(X_val)
    Xte = xt(X_test)

    # remap domain ids to 0..K-1
    uniq = sorted(set(dom_train.tolist()))
    dom_map = {d: i for i, d in enumerate(uniq)}
    dom_ids = np.array([dom_map[d] for d in dom_train])
    dom_idx = _domain_indices(dom_ids)
    n_domains = len(uniq)

    model = make_algorithm(algo, X_train.shape[1], n_domains, hp).to(device)

    rng = np.random.default_rng(cfg.seed)

    def sample_minibatches():
        mbs = []
        for idx in dom_idx:
            if idx.size == 0:
                continue
            take = rng.choice(idx, size=min(cfg.batch_size, idx.size),
                              replace=idx.size < cfg.batch_size)
            mbs.append((Xtr[take], ytr[take]))
        return mbs

    def val_mape() -> float:
        model.eval()
        with torch.no_grad():
            pred_std = model.predict(Xva).cpu().numpy()
        pred_cycles = np.power(10.0, pred_std * y_sd + y_mu)
        model.train()
        return float(np.mean(np.abs((y_val - pred_cycles) / y_val)) * 100.0)

    best_val = np.inf
    best_state = copy.deepcopy(model.state_dict())
    evals_no_improve = 0

    model.train()
    for step in range(cfg.steps):
        model.update(sample_minibatches())
        if (step + 1) % cfg.eval_every == 0:
            v = val_mape()
            if v < best_val - 1e-6:
                best_val = v
                best_state = copy.deepcopy(model.state_dict())
                evals_no_improve = 0
            else:
                evals_no_improve += 1
                if evals_no_improve >= cfg.patience_evals:
                    break

    if not np.isfinite(best_val):  # fewer steps than eval_every: score the final model once
        best_val = val_mape()
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    cfg.best_val_mape = float(best_val)
    model.eval()
    with torch.no_grad():
        pred_std = model.predict(Xte).cpu().numpy()
    return np.power(10.0, pred_std * y_sd + y_mu)
