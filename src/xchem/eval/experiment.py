"""The LOCO experiment orchestration.

Ties everything together into the paper's main result: for each held-out chemistry, train
every method on the source cells (with (chemistry, lab) environments and target-blind model
selection) and evaluate on the held-out chemistry, over multiple seeds.

Methods compared
----------------
Reference / baselines:
  * dummy         -- predict the training-set geometric-mean life. The floor.
  * elastic_net   -- Severson's linear model on the same features (pooled source = ERM-linear).
  * erm_mlp       -- pooled ERM with the shared MLP backbone.
  * naive_transfer-- train on the single largest source chemistry only, test on target.
Domain generalisation:
  * dann, coral, irm, vrex, groupdro, mixstyle.

All metrics are in cycle space; we report mean +/- std over seeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xchem.data.corpus import Corpus
from xchem.eval.metrics import evaluate
from xchem.models.dg import HParams
from xchem.models.elastic_net import ElasticNetLife
from xchem.models.trainer import TrainConfig, train_and_predict

DG_METHODS = ("dann", "coral", "irm", "vrex", "groupdro", "mixstyle")


@dataclass
class FoldResult:
    held_out: str
    method: str
    seed: int
    metrics: dict
    n_train: int
    n_test: int
    group_key: str = "chemistry"
    # Per-cell test predictions, all aligned to the held-out test set, for the downstream
    # decision-cost and trust-score layers. y_pred is the OPERATIVE (clipped, deployed)
    # prediction -- the value a real system would act on -- and was_clipped flags which cells
    # hit the bound. Optional (default None).
    cell_ids: np.ndarray | None = None
    chemistry: np.ndarray | None = None
    lab: np.ndarray | None = None
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    was_clipped: np.ndarray | None = None


def subset_corpus(corpus: Corpus, mask: np.ndarray) -> Corpus:
    """Return a Corpus restricted to the rows selected by `mask` (used for the within-lab
    control, e.g. restricting to SNL before a leave-one-chemistry-out split)."""
    return Corpus(
        X=corpus.X[mask], y=corpus.y[mask], chemistry=corpus.chemistry[mask],
        lab=corpus.lab[mask], cell_ids=corpus.cell_ids[mask],
        feature_names=corpus.feature_names, label_source=corpus.label_source[mask],
    )


def _env_ids(chem: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """Integer id per (chemistry, lab) environment."""
    keys = [f"{c}|{l}" for c, l in zip(chem, lab)]
    uniq = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.array([uniq[k] for k in keys], dtype=int)


def _pick_val_environment(env: np.ndarray, seed: int) -> np.ndarray:
    """Boolean mask selecting one held-out source environment for validation."""
    uniq = sorted(set(env.tolist()))
    rng = np.random.default_rng(seed)
    val_env = rng.choice(uniq)
    return env == val_env


def run_fold(
    corpus: Corpus,
    held_out: str,
    method: str,
    *,
    seed: int,
    group_key: str = "chemistry",
    hp: HParams | None = None,
    cfg: TrainConfig | None = None,
) -> FoldResult:
    """Run one (held-out group, method, seed) combination.

    group_key selects what defines the held-out test set:
      * "chemistry" -> leave-one-chemistry-out (LOCO, the main experiment);
      * "lab"       -> leave-one-lab-out (LOLO, for the chemistry-vs-lab decomposition).
    DG environments are always (chemistry, lab) regardless of group_key.
    """
    if group_key == "chemistry":
        groups = corpus.chemistry
    elif group_key == "lab":
        groups = corpus.lab
    elif group_key == "group":
        # leave-one-(chemistry,laboratory)-group-out: 9 independent folds. DG environments are
        # still (chemistry, laboratory) pairs of the source, computed below, so this only changes
        # the test/source split, not the objectives.
        groups = np.array([f"{c}|{l}" for c, l in zip(corpus.chemistry, corpus.lab)])
    else:
        raise ValueError(f"unknown group_key {group_key!r}")
    test_mask = groups == held_out
    src_mask = ~test_mask

    Xs, ys = corpus.X[src_mask], corpus.y[src_mask]
    chem_s, lab_s = corpus.chemistry[src_mask], corpus.lab[src_mask]
    Xt, yt = corpus.X[test_mask], corpus.y[test_mask]

    env = _env_ids(chem_s, lab_s)

    if method == "dummy":
        pred = np.full(yt.shape, 10 ** np.mean(np.log10(ys)))

    elif method == "elastic_net":
        pred = ElasticNetLife(seed=seed).fit(Xs, ys).predict(Xt)

    elif method == "naive_transfer":
        # train on the single largest source chemistry only
        chems, counts = np.unique(chem_s, return_counts=True)
        big = chems[np.argmax(counts)]
        mask = chem_s == big
        pred = ElasticNetLife(seed=seed).fit(Xs[mask], ys[mask]).predict(Xt)

    elif method in ("erm_mlp",) + DG_METHODS:
        algo = "erm" if method == "erm_mlp" else method
        val_mask = _pick_val_environment(env, seed)
        # If holding out a val environment would leave <2 training environments (needed for
        # DG penalties), fall back to a random 20% within-train validation split.
        n_env = len(set(env.tolist()))
        if algo != "erm" and (n_env - 1) < 2:
            rng = np.random.default_rng(seed)
            val_mask = rng.random(len(env)) < 0.2
        Xtr, ytr, dtr = Xs[~val_mask], ys[~val_mask], env[~val_mask]
        Xva, yva = Xs[val_mask], ys[val_mask]
        hp = hp or HParams()
        cfg = cfg or TrainConfig(seed=seed)
        cfg.seed = seed
        pred = train_and_predict(algo, Xtr, ytr, dtr, Xva, yva, Xt, hp, cfg)

    else:
        raise ValueError(f"unknown method {method!r}")

    # Clip predictions to a plausible cycle-life range around the TRAINING span. Cross-chemistry
    # extrapolation (especially onto LFP, whose lives far exceed the NMC/NCA training range),
    # combined with target standardisation, can otherwise produce absurd predictions that
    # dominate the mean. Any real deployment bounds outputs; we clip to
    # [0.5*min, 2*max] of the training lives. The fraction clipped is recorded so a method that
    # only "wins" by heavy clipping is visible.
    lo, hi = 0.5 * float(np.min(ys)), 2.0 * float(np.max(ys))
    was_clipped = (pred < lo) | (pred > hi)
    clipped = np.clip(pred, lo, hi)
    frac_clipped = float(np.mean(was_clipped))
    m = evaluate(yt, clipped)
    m["frac_clipped"] = frac_clipped
    if method in ("erm_mlp",) + DG_METHODS:
        m["val_mape"] = float(cfg.best_val_mape)  # source-environment validation score

    return FoldResult(held_out, method, seed, m, int(src_mask.sum()),
                      int(test_mask.sum()), group_key=group_key,
                      cell_ids=corpus.cell_ids[test_mask],
                      chemistry=corpus.chemistry[test_mask],
                      lab=corpus.lab[test_mask],
                      y_true=np.asarray(yt, dtype=float),
                      y_pred=np.asarray(clipped, dtype=float),
                      was_clipped=np.asarray(was_clipped, dtype=bool))


def aggregate(results: list[FoldResult]) -> dict:
    """Aggregate fold results into per-(method, held_out) mean+/-std, and a per-method mean
    over held-out chemistries."""
    by = {}
    for r in results:
        by.setdefault((r.method, r.held_out), []).append(r.metrics)

    per_fold = {}
    for (method, ho), ms in by.items():
        per_fold[(method, ho)] = {
            "mape_mean": float(np.mean([m["mape"] for m in ms])),
            "mape_std": float(np.std([m["mape"] for m in ms])),
            "rmse_mean": float(np.mean([m["rmse"] for m in ms])),
            "rmse_std": float(np.std([m["rmse"] for m in ms])),
            "n_seeds": len(ms),
        }

    # per-method average across held-out chemistries (of the per-fold means)
    per_method = {}
    methods = sorted(set(m for m, _ in per_fold))
    for method in methods:
        folds = [v for (mm, _), v in per_fold.items() if mm == method]
        per_method[method] = {
            "mape_mean": float(np.mean([f["mape_mean"] for f in folds])),
            "rmse_mean": float(np.mean([f["rmse_mean"] for f in folds])),
        }
    return {"per_fold": per_fold, "per_method": per_method}
