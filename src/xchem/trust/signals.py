"""Label-free transferability signals.

Each signal is a scalar computed from a labelled SOURCE group and the UNLABELLED early-cycle
features of a target group. None of them touches a target cycle-life label, so every signal
is available *before* any target characterisation -- which is the whole point: it is a
pre-deployment go/no-go quantity, not a post-hoc diagnostic. By convention a HIGHER signal
means "expect WORSE transfer" (less trustworthy).

Three complementary views of "is this target far from what the source model can handle?":
  * mmd_rbf            -- distributional distance between source and target feature clouds
                          (are the early-cycle features even drawn from the same distribution?);
  * mahalanobis_ood    -- how far target cells sit outside the source feature distribution
                          (target novelty / out-of-distribution-ness), directional S->T;
  * ensemble_disagreement -- how much an ensemble of source models disagrees on the target
                          cells (epistemic uncertainty of the source model off-domain).

Features are standardised by the SOURCE statistics first, so no signal is dominated by a
single large-scale feature and the standardisation itself never peeks at target labels.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, pdist, squareform

from xchem.models.elastic_net import ElasticNetLife

__all__ = ["mmd_rbf", "mahalanobis_ood", "ensemble_disagreement", "source_ensemble"]


def _standardise(Xs: NDArray, Xt: NDArray) -> tuple[NDArray, NDArray]:
    """Z-score both feature matrices by the SOURCE mean/std (target labels never involved)."""
    Xs = np.asarray(Xs, dtype=float)
    Xt = np.asarray(Xt, dtype=float)
    mu = Xs.mean(axis=0)
    sd = Xs.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Xs - mu) / sd, (Xt - mu) / sd


def mmd_rbf(Xs: NDArray, Xt: NDArray, *, gamma: float | None = None) -> float:
    """Biased squared maximum-mean-discrepancy with an RBF kernel.

    Bandwidth defaults to the median heuristic on the pooled pairwise squared distances.
    Symmetric in (Xs, Xt); label-free. Returns a non-negative distributional distance.
    """
    Zs, Zt = _standardise(Xs, Xt)
    Z = np.vstack([Zs, Zt])
    if gamma is None:
        d = pdist(Z, "sqeuclidean")
        med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
        gamma = 1.0 / med
    Kss = np.exp(-gamma * squareform(pdist(Zs, "sqeuclidean")))
    Ktt = np.exp(-gamma * squareform(pdist(Zt, "sqeuclidean")))
    Kst = np.exp(-gamma * cdist(Zs, Zt, "sqeuclidean"))
    mmd2 = float(Kss.mean() + Ktt.mean() - 2.0 * Kst.mean())
    return max(mmd2, 0.0)


def mahalanobis_ood(Xs: NDArray, Xt: NDArray, *, reg: float = 1e-3) -> float:
    """Mean Mahalanobis distance of target cells to the SOURCE feature distribution.

    Directional (target novelty w.r.t. source). Uses a ridge-regularised source covariance
    so it is well-defined even when a source group is small relative to the feature dimension.
    """
    Zs, Zt = _standardise(Xs, Xt)
    mu = Zs.mean(axis=0)
    cov = np.cov(Zs, rowvar=False) + reg * np.eye(Zs.shape[1])
    inv = np.linalg.pinv(cov)
    diff = Zt - mu
    d2 = np.einsum("ij,jk,ik->i", diff, inv, diff)
    return float(np.sqrt(np.maximum(d2, 0.0)).mean())


def source_ensemble(Xs: NDArray, ys: NDArray, *, n_boot: int = 20, seed: int = 0
                    ) -> list[ElasticNetLife]:
    """Fit a bootstrap ensemble of elastic-net life models on one source group.

    Trained ONCE per source group and reused across all targets (efficiency). Each member is
    fit on a bootstrap resample of the source cells; disagreement of their predictions on a
    target group is the epistemic-uncertainty signal.
    """
    Xs = np.asarray(Xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(Xs)
    models = []
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        # guard: a bootstrap sample can (rarely) be degenerate in y; retry once if so.
        if np.unique(ys[idx]).size < 2:
            idx = rng.permutation(n)
        models.append(ElasticNetLife(seed=seed + b).fit(Xs[idx], ys[idx]))
    return models


def ensemble_disagreement(models: list[ElasticNetLife], Xt: NDArray) -> float:
    """Mean (over target cells) standard deviation (over ensemble members) of the log10 life
    prediction. Label-free on the target: it consumes only target features. Higher = the
    source model is more internally uncertain about these target cells.

    Disagreement is measured in the models' NATIVE log10 space (the space they regress in), with
    only a tiny positivity guard. Flooring predictions at 1 cycle BEFORE the log would collapse
    disagreement to exactly zero on folds where the source extrapolates every target cell below
    1 cycle -- i.e. it would annihilate the signal precisely where epistemic uncertainty is
    highest."""
    Xt = np.asarray(Xt, dtype=float)
    preds = np.vstack([m.predict(Xt) for m in models])          # (n_boot, n_target), cycles > 0
    log_preds = np.log10(np.maximum(preds, 1e-12))              # native log10 space, no 1-cycle floor
    return float(log_preds.std(axis=0).mean())
