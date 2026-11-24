"""The full method zoo on three feature sets: base Delta-Q (10), ICA (7) and their union (17).

  1. FULL ZOO on the three feature sets, on the identical benchmark corpus: does ERM and the DG
     family also transfer better with ICA, or is the elastic-net result a linear-model quirk?
  2. RANKING with the deep model: per-fold Spearman rho between ERM's predicted and true life on the
     held-out chemistry (the "does it rank cells" test for the deep model).
  3. IN-DISTRIBUTION sanity: within-chemistry 5-fold elastic-net error for each feature set -- is
     ICA a legitimate life predictor in-distribution, or only a cross-chemistry accident?

Writes results/ica_zoo.csv, results/ica_zoo_indist.csv and results/ica_zoo_predictions.csv (every
held-out cell's prediction for every feature set, method, fold and seed, for the symmetric-error and
level-versus-ranking analysis in scripts/run_metric_decomposition.py).
Usage: python scripts/run_ica_zoo.py [--seeds 5]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus, load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.eval.experiment import DG_METHODS, run_fold  # noqa: E402
from xchem.eval.metrics import evaluate  # noqa: E402
from xchem.features.ica import ICA_FEATURE_NAMES, ica_features  # noqa: E402
from xchem.features.severson import FEATURE_NAMES, FeatureConfig, extract_features  # noqa: E402
from xchem.models.dg import HParams  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402
from xchem.models.trainer import TrainConfig  # noqa: E402

METHODS = ["dummy", "elastic_net", "naive_transfer", "erm_mlp", *DG_METHODS]
CHEMS = ("LFP", "NMC", "NCA")
SETS = ("base", "ica", "baseica")


def build_all(cells):
    cfg = FeatureConfig()
    Xb, Xi, y, chem, lab, ids = [], [], [], [], [], []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        try:
            fb = extract_features(c, cfg); fi = ica_features(c, cfg); cl = compute_cycle_life(c)
        except (ValueError, KeyError):
            continue
        if not cl.observed or cl.cycles <= 0 or not (np.all(np.isfinite(fb)) and np.all(np.isfinite(fi))):
            continue
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry)
        lab.append(c.lab); ids.append(c.cell_id)
    return (np.array(Xb), np.array(Xi), np.array(y, float),
            np.array(chem, dtype=object).astype(str), np.array(lab, dtype=object).astype(str),
            np.array(ids, dtype=object).astype(str))


def make_corpus(which, Xb, Xi, y, chem, lab, ids):
    X = {"base": Xb, "ica": Xi, "baseica": np.hstack([Xb, Xi])}[which]
    names = {"base": FEATURE_NAMES, "ica": ICA_FEATURE_NAMES,
             "baseica": FEATURE_NAMES + ICA_FEATURE_NAMES}[which]
    return Corpus(X=X, y=y, chemistry=chem, lab=lab, cell_ids=ids,
                  feature_names=tuple(names), label_source=np.array(["computed"] * len(y)))


def zoo(corpus, seeds, which, pred_rows):
    hp = HParams(penalty_weight=1.0, penalty_anneal_steps=250)
    cfg = TrainConfig(steps=1000, eval_every=25, patience_evals=15)
    per_method, erm_rho = {}, {}
    for method in METHODS:
        fold_means = []
        for chem in CHEMS:
            mapes = []
            for seed in range(seeds):
                r = run_fold(corpus, chem, method, seed=seed, hp=hp, cfg=cfg)
                mapes.append(r.metrics["mape"])
                for cid, ch, lb, yt_, yp_ in zip(r.cell_ids, r.chemistry, r.lab, r.y_true, r.y_pred):
                    pred_rows.append(f"{which},{method},{chem},{seed},{cid},{ch},{lb},{yt_:.4f},{yp_:.4f}")
                if method == "erm_mlp" and seed == 0:
                    erm_rho[chem] = (float(spearmanr(r.y_pred, r.y_true).statistic)
                                     if np.std(r.y_pred) > 0 else float("nan"))
            fold_means.append(float(np.mean(mapes)))
        per_method[method] = float(np.mean(fold_means))
    return per_method, erm_rho


def in_distribution(X, y, chem, seeds, k=5):
    """Within-chemistry k-fold elastic-net MAPE per chemistry (in-distribution sanity)."""
    out = {}
    for c in CHEMS:
        m = chem == c
        Xc, yc = X[m], y[m]
        n = len(yc)
        if n < k:
            out[c] = float("nan"); continue
        rng = np.random.default_rng(0)
        idx = rng.permutation(n)
        folds = np.array_split(idx, k)
        mapes = []
        for f in folds:
            te = np.zeros(n, bool); te[f] = True
            if te.all() or (~te).all():
                continue
            lo, hi = 0.5 * float(yc[~te].min()), 2.0 * float(yc[~te].max())
            pred = np.clip(ElasticNetLife(seed=0).fit(Xc[~te], yc[~te]).predict(Xc[te]), lo, hi)
            mapes.append(float(evaluate(yc[te], pred)["mape"]))
        out[c] = float(np.mean(mapes)) if mapes else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    t0 = time.time()
    Xb, Xi, y, chem, lab, ids = build_all(load_corpus())
    print(f"{len(y)} cells | base {Xb.shape[1]} + ica {Xi.shape[1]} features\n")

    rows = ["feature_set,method,avg_mape"]
    pred_rows = ["feature_set,method,held_out,seed,cell_id,chemistry,lab,y_true,y_pred"]
    indist_rows = ["feature_set,chemistry,indist_mape"]
    summary = {}
    for which in SETS:
        corpus = make_corpus(which, Xb, Xi, y, chem, lab, ids)
        per_method, erm_rho = zoo(corpus, args.seeds, which, pred_rows)
        summary[which] = per_method
        for m, v in per_method.items():
            rows.append(f"{which},{m},{v:.3f}")
        X = corpus.X
        ind = in_distribution(X, y, chem, args.seeds)
        for c, v in ind.items():
            indist_rows.append(f"{which},{c},{v:.3f}")
        best = min(per_method, key=per_method.get)
        nan = float("nan")
        rho_str = ", ".join(f"{c}={erm_rho.get(c, nan):+.2f}" for c in CHEMS)
        ind_str = ", ".join(f"{c}={ind[c]:.0f}%" for c in CHEMS)
        print(f"[{which:8s}] ERM {per_method['erm_mlp']:.1f} | best {best} {per_method[best]:.1f} | "
              f"ERM fold-Spearman {rho_str} | in-dist {ind_str} ({time.time()-t0:.0f}s)")

    (REPO / "results" / "ica_zoo.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (REPO / "results" / "ica_zoo_indist.csv").write_text("\n".join(indist_rows) + "\n", encoding="utf-8")
    (REPO / "results" / "ica_zoo_predictions.csv").write_text("\n".join(pred_rows) + "\n", encoding="utf-8")

    print("\n=== per-method avg LOCO MAPE by feature set ===")
    print(f"{'method':16s}" + "".join(f"{s:>10s}" for s in SETS))
    for m in METHODS:
        print(f"{m:16s}" + "".join(f"{summary[s][m]:>10.1f}" for s in SETS))
    print(f"\nwrote results/ica_zoo.csv, ica_zoo_indist.csv, ica_zoo_predictions.csv ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
