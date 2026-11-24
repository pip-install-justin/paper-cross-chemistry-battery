"""The prospective go/no-go validation of the label-free trust score.

Design (why it is not a tautology). A gate that abstains on the chemistries we already KNOW
are hard would beat chemistry-blind grading by construction. The real, falsifiable question
is: does a score computed with NO target labels rank the realised transfer error, PROSPECTIVELY?
We answer it three ways, and require all three to pass:

  1. Rank association. Spearman rho between each label-free signal (and their combination)
     and the realised source->target MAPE, over all directed (source, target) group pairs.
     Confidence intervals come from a CLUSTER bootstrap over target groups (pairs that share a
     target are dependent), so the CI reflects the small number of groups.
  2. Permutation test. Shuffle the realised MAPE across pairs; the observed rho must beat the
     permutation null (directional, one-sided).
  3. Abstention beats random. Rank pairs by the trust score, abstain on the least-trustworthy,
     and check the mean error on the RETAINED pairs falls faster than random abstention
     (risk-coverage), with a permutation p-value on the area under the risk-coverage curve.

The score itself (a fixed z-sum of the three signals) is never fit to the MAPE, so there is no
in-sample leakage; the leave-one-group-out table (`logo_transfer`) additionally reports the
deployment-unit view (pooled sources -> one held-out target group).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from xchem.data.corpus import Corpus
from xchem.eval.metrics import evaluate
from xchem.models.elastic_net import ElasticNetLife
from xchem.trust.signals import ensemble_disagreement, mahalanobis_ood, mmd_rbf, source_ensemble

SIGNALS = ("mmd", "ood", "disagree")


def build_groups(corpus: Corpus, *, min_n: int = 5) -> list[dict]:
    """(chemistry, lab) groups with at least `min_n` cells, each with its feature block."""
    groups = []
    for chem in sorted(set(corpus.chemistry)):
        for lab in sorted(set(corpus.lab[corpus.chemistry == chem])):
            m = (corpus.chemistry == chem) & (corpus.lab == lab)
            if int(m.sum()) >= min_n:
                groups.append({"chem": chem, "lab": lab, "key": f"{chem}/{lab}",
                               "X": corpus.X[m], "y": corpus.y[m]})
    return groups


def _clip(pred: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Same deployment clip as the LOCO folds: bound to [0.5*min, 2*max] of training lives."""
    return np.clip(pred, 0.5 * float(ys.min()), 2.0 * float(ys.max()))


def pairwise_transfer(corpus: Corpus, *, min_n: int = 5, n_boot: int = 20,
                      seed: int = 0) -> pd.DataFrame:
    """Directed group-to-group transfer matrix with realised MAPE and the label-free signals.

    For each ordered pair (S, T), S != T: train an elastic net on S, score it on T (the
    realised transfer error), and compute the three pre-deployment signals. One row per pair.
    """
    groups = build_groups(corpus, min_n=min_n)
    # Precompute per-source: the single model (for realised MAPE) and the bootstrap ensemble
    # (for disagreement). Trained once per source, reused across targets.
    for g in groups:
        g["model"] = ElasticNetLife(seed=seed).fit(g["X"], g["y"])
        g["ens"] = source_ensemble(g["X"], g["y"], n_boot=n_boot, seed=seed)

    rows = []
    for s in groups:
        for t in groups:
            if s["key"] == t["key"]:
                continue
            pred = _clip(s["model"].predict(t["X"]), s["y"])
            mape = evaluate(t["y"], pred)["mape"]
            rows.append({
                "src": s["key"], "tgt": t["key"],
                "src_chem": s["chem"], "tgt_chem": t["chem"],
                "same_chem": s["chem"] == t["chem"],
                "cross_chem": s["chem"] != t["chem"],
                "n_src": len(s["y"]), "n_tgt": len(t["y"]),
                "mape": mape,
                "mmd": mmd_rbf(s["X"], t["X"]),
                "ood": mahalanobis_ood(s["X"], t["X"]),
                "disagree": ensemble_disagreement(s["ens"], t["X"]),
            })
    df = pd.DataFrame(rows)
    # Combined trust score: z-sum of the three signals (higher = LESS trustworthy). Fixed a
    # priori; never fit to MAPE, so it cannot leak.
    for c in SIGNALS:
        z = (df[c] - df[c].mean()) / (df[c].std() + 1e-12)
        df[f"z_{c}"] = z
    df["distrust"] = df[[f"z_{c}" for c in SIGNALS]].sum(axis=1)
    return df


def _cluster_bootstrap_rho(df: pd.DataFrame, signal: str, *, n_boot: int = 2000,
                           seed: int = 0) -> tuple[float, float, float]:
    """Spearman rho(signal, mape) with a cluster bootstrap over TARGET groups.

    Pairs sharing a target are dependent, so we resample target groups (clusters), not rows.
    Returns (rho, ci_lo, ci_hi) at the 95% level.
    """
    rho = float(spearmanr(df[signal], df["mape"]).statistic)
    tgts = df["tgt"].unique()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(tgts, size=len(tgts), replace=True)
        sub = pd.concat([df[df["tgt"] == g] for g in pick], ignore_index=True)
        if sub["mape"].nunique() > 1 and sub[signal].nunique() > 1:
            boot.append(spearmanr(sub[signal], sub["mape"]).statistic)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return rho, float(lo), float(hi)


def _permutation_p(df: pd.DataFrame, signal: str, *, n_perm: int = 5000,
                   seed: int = 0) -> float:
    """One-sided (directional) permutation p-value for rho(signal, mape) > 0."""
    rng = np.random.default_rng(seed)
    obs = float(spearmanr(df[signal], df["mape"]).statistic)
    m = df["mape"].to_numpy()
    s = df[signal].to_numpy()
    ge = 0
    for _ in range(n_perm):
        r = spearmanr(s, rng.permutation(m)).statistic
        if r >= obs:
            ge += 1
    return (1 + ge) / (1 + n_perm)


def _risk_coverage(df: pd.DataFrame, *, n_perm: int = 5000, seed: int = 0) -> dict:
    """Abstention (risk-coverage) analysis: does ranking by the trust score let us drop the
    worst-transfer pairs faster than random?

    gated_aurc  = mean over abstention levels of the mean MAPE on the retained pairs, when the
                  least-trustworthy pairs are abstained first.
    p           = fraction of random abstention orderings whose AURC is <= the gated AURC.
    """
    mape = df["mape"].to_numpy()
    order = np.argsort(-df["distrust"].to_numpy())    # worst (highest distrust) first
    ranked = mape[order]
    n = len(mape)

    def aurc(seq: np.ndarray) -> float:
        # retain the LAST (n-k) after abstaining the first k; mean retained MAPE at each k
        vals = [seq[k:].mean() for k in range(n - 1)]   # coverage from 100% down to ~1 pair
        return float(np.mean(vals))

    gated = aurc(ranked)
    rng = np.random.default_rng(seed)
    rand = np.array([aurc(mape[rng.permutation(n)]) for _ in range(n_perm)])
    p = float((rand <= gated).mean())
    # also report mean retained MAPE at a fixed 25% abstention
    k25 = int(round(0.25 * n))
    return {"gated_aurc": gated, "random_aurc_mean": float(rand.mean()),
            "random_aurc_p05": float(np.percentile(rand, 5)), "p": p,
            "retained_mape_at_25pct_gated": float(ranked[k25:].mean()),
            "retained_mape_at_25pct_random": float(mape.mean())}


def logo_transfer(corpus: Corpus, *, min_n: int = 5, seed: int = 0) -> pd.DataFrame:
    """Deployment-unit view: pooled all-other groups -> one held-out target group.

    One row per (chemistry, lab) group, with the realised pooled-source MAPE and the
    pooled-source label-free signals. This is the leave-one-group-out analogue of the LOCO
    folds and is what the trust gate would actually be applied to in deployment.
    """
    groups = build_groups(corpus, min_n=min_n)
    rows = []
    for t in groups:
        Xs = np.vstack([g["X"] for g in groups if g["key"] != t["key"]])
        ys = np.concatenate([g["y"] for g in groups if g["key"] != t["key"]])
        model = ElasticNetLife(seed=seed).fit(Xs, ys)
        ens = source_ensemble(Xs, ys, n_boot=20, seed=seed)
        pred = _clip(model.predict(t["X"]), ys)
        rows.append({"tgt": t["key"], "tgt_chem": t["chem"], "n_tgt": len(t["y"]),
                     "mape": evaluate(t["y"], pred)["mape"],
                     "mmd": mmd_rbf(Xs, t["X"]), "ood": mahalanobis_ood(Xs, t["X"]),
                     "disagree": ensemble_disagreement(ens, t["X"])})
    return pd.DataFrame(rows)


def run_gate(corpus: Corpus, *, min_n: int = 5, n_boot: int = 20, seed: int = 0) -> dict:
    """Full go/no-go evaluation. Returns a structured result with the decision."""
    df = pairwise_transfer(corpus, min_n=min_n, n_boot=n_boot, seed=seed)

    per_signal = {}
    for sig in list(SIGNALS) + ["distrust"]:
        rho, lo, hi = _cluster_bootstrap_rho(df, sig, seed=seed)
        p = _permutation_p(df, sig, seed=seed)
        per_signal[sig] = {"rho": rho, "ci_lo": lo, "ci_hi": hi, "perm_p": p}

    rc = _risk_coverage(df, seed=seed)
    logo = logo_transfer(corpus, min_n=min_n, seed=seed)

    d = per_signal["distrust"]
    go = bool(d["rho"] > 0 and d["ci_lo"] > 0 and d["perm_p"] < 0.05 and rc["p"] < 0.05)
    return {"pairs": df, "per_signal": per_signal, "risk_coverage": rc,
            "logo": logo, "n_pairs": len(df), "n_groups": df["tgt"].nunique(),
            "decision": "GO" if go else "NO-GO", "go": go}
