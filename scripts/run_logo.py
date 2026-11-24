"""Leave-one-(chemistry,laboratory)-group-out (LOGO) benchmark: nine independent folds.

The leave-one-chemistry-out benchmark has only three folds (one per chemistry). This script runs
every method holding out each of the nine (chemistry, laboratory) groups in turn, which triples the
independent folds, so a fold-level Wilcoxon test and a TOST versus ERM have more power. DG
environments remain (chemistry, laboratory) pairs of the source, so only the test/source split
changes, not the training objectives.

Writes results/logo_results.csv (per method x group x seed) and results/logo_equivalence.csv
(per-method average over the nine folds, fold-level Wilcoxon and TOST vs ERM).

Usage: python scripts/run_logo.py [--seeds 5] [--steps 1000]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus  # noqa: E402
from xchem.eval.experiment import DG_METHODS, run_fold  # noqa: E402
from xchem.models.dg import HParams  # noqa: E402
from xchem.models.trainer import TrainConfig  # noqa: E402

METHODS = ["dummy", "elastic_net", "naive_transfer", "erm_mlp", *DG_METHODS]
REFERENCE = "erm_mlp"
MARGIN = 10.0  # TOST equivalence margin, MAPE points (matches the LOCO analysis)


def load_corpus() -> Corpus:
    p = REPO / "results" / "corpus_features.npz"
    if not p.exists():
        raise SystemExit("no cached corpus. Run: python scripts/build_corpus.py")
    d = np.load(p, allow_pickle=True)
    return Corpus(
        X=d["X"], y=d["y"], chemistry=d["chemistry"].astype(str), lab=d["lab"].astype(str),
        cell_ids=d["cell_ids"].astype(str), feature_names=tuple(d["feature_names"]),
        label_source=d["label_source"].astype(str),
    )


def tost(diffs: np.ndarray, margin: float, alpha: float = 0.05):
    """(mean, verdict) for equivalence within +/-margin via the (1-2 alpha) CI."""
    d = np.asarray(diffs, dtype=float)
    n = d.size
    if n < 2:
        return (float(d.mean()) if n else float("nan")), "n<2"
    mean = float(d.mean())
    se = float(d.std(ddof=1)) / np.sqrt(n)
    if se == 0.0:
        return mean, ("equivalent" if abs(mean) < margin else "inconclusive")
    tcrit = float(student_t.ppf(1 - alpha, n - 1))
    lo, hi = mean - tcrit * se, mean + tcrit * se
    return mean, ("equivalent" if (lo > -margin and hi < margin) else "inconclusive")


def t_interval(diffs: np.ndarray, alpha: float = 0.05):
    """(lo, hi) of the (1-2 alpha) = 90% t-interval of the mean fold difference, and the two-sided
    one-sample t-test p-value, so superiority and equivalence are judged with the same test family."""
    d = np.asarray(diffs, dtype=float)
    n = d.size; mean = float(d.mean()); se = float(d.std(ddof=1)) / np.sqrt(n)
    if se == 0.0:
        return mean, mean, (0.0 if mean != 0 else 1.0)
    tcrit = float(student_t.ppf(1 - alpha, n - 1))
    p = float(2 * student_t.sf(abs(mean) / se, n - 1))
    return mean - tcrit * se, mean + tcrit * se, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()

    corpus = load_corpus()
    groups = sorted(set(f"{c}|{l}" for c, l in zip(corpus.chemistry, corpus.lab)))
    print(f"corpus {len(corpus)} cells | {len(groups)} groups: {groups}")

    hp = HParams(penalty_weight=1.0, penalty_anneal_steps=args.steps // 4)
    cfg = TrainConfig(steps=args.steps, eval_every=25, patience_evals=15)
    seeds = list(range(args.seeds))

    rows = ["method,held_out,seed,mape,rmse,mae,frac_clipped,n_train,n_test"]
    mape: dict = defaultdict(lambda: defaultdict(list))  # method -> group -> [mape per seed]
    t0 = time.time()
    for g in groups:
        for method in METHODS:
            for seed in seeds:
                r = run_fold(corpus, g, method, seed=seed, group_key="group", hp=hp, cfg=cfg)
                m = r.metrics
                rows.append(f"{method},{g},{seed},{m['mape']:.4f},{m['rmse']:.4f},{m['mae']:.4f},"
                            f"{m.get('frac_clipped', 0.0):.4f},{r.n_train},{r.n_test}")
                mape[method][g].append(m["mape"])
        print(f"  done {g} ({time.time()-t0:.0f}s)")
    (REPO / "results" / "logo_results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # per-method average over the nine folds (mean of per-fold seed-means)
    per_avg = {m: float(np.mean([np.mean(mape[m][g]) for g in groups])) for m in METHODS}

    # fold-level Wilcoxon + TOST vs ERM over the nine groups (seeds averaged within a group)
    erm = {g: np.mean(mape[REFERENCE][g]) for g in groups}
    erows = ["method,avg_mape,mean_diff,wilcoxon_p,tost_verdict,ci90_lo,ci90_hi,ttest_p,"
             "tost_verdict_margin5,tost_verdict_margin15"]
    print(f"\n9-fold LOGO vs {REFERENCE} (fold-level, n={len(groups)} independent groups):")
    print(f"{'method':16s}{'avg':>7s}{'meandiff':>10s}{'wilcox_p':>10s}  tost@{MARGIN:g}")
    for method in METHODS:
        if method == REFERENCE:
            erows.append(f"{method},{per_avg[method]:.3f},0.000,1.0000,reference,,,,,")
            print(f"{method:16s}{per_avg[method]:7.1f}{'-':>10s}{'-':>10s}  reference")
            continue
        folddiffs = np.array([np.mean(mape[method][g]) - erm[g] for g in groups])
        try:
            _, wp = wilcoxon(folddiffs)
        except ValueError:
            wp = 1.0
        meandiff, verdict = tost(folddiffs, MARGIN)
        lo, hi, tp = t_interval(folddiffs)
        _, v5 = tost(folddiffs, 5.0); _, v15 = tost(folddiffs, 15.0)
        erows.append(f"{method},{per_avg[method]:.3f},{meandiff:.3f},{wp:.4f},{verdict},"
                     f"{lo:.3f},{hi:.3f},{tp:.4f},{v5},{v15}")
        print(f"{method:16s}{per_avg[method]:7.1f}{meandiff:+10.2f}{wp:10.3f}  {verdict}")
    (REPO / "results" / "logo_equivalence.csv").write_text("\n".join(erows) + "\n", encoding="utf-8")

    print(f"\nwrote results/logo_results.csv, logo_equivalence.csv "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
