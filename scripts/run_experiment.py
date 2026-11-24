"""Run the full LOCO cross-chemistry experiment and write results.

Loads the cached corpus (results/corpus_features.npz -- build it with build_corpus.py),
runs every method across every held-out chemistry over >=5 seeds, and writes:
  * results/loco_results.csv     -- one row per (method, held_out, seed)
  * results/loco_summary.csv     -- per (method, held_out) mean +/- std, + per-method average
  * results/loco_predictions.csv -- every held-out cell's clipped prediction, per method and seed

Usage:
  python scripts/run_experiment.py                 # full run (5 seeds)
  python scripts/run_experiment.py --seeds 3 --steps 600   # quicker
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus  # noqa: E402
from xchem.eval.experiment import DG_METHODS, aggregate, run_fold  # noqa: E402
from xchem.models.dg import HParams  # noqa: E402
from xchem.models.trainer import TrainConfig  # noqa: E402

METHODS = ["dummy", "elastic_net", "naive_transfer", "erm_mlp", *DG_METHODS]
CHEMISTRIES = ["LFP", "NMC", "NCA"]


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    args = ap.parse_args()

    corpus = load_corpus()
    present = sorted(set(corpus.chemistry))
    chems = [c for c in CHEMISTRIES if c in present]
    print(f"corpus: {len(corpus)} cells | chemistries {chems} | labs {sorted(set(corpus.lab))}")
    for c in chems:
        m = corpus.chemistry == c
        print(f"  {c}: {int(m.sum())} cells, {len(set(corpus.lab[m]))} lab(s)")

    hp = HParams(penalty_weight=1.0, penalty_anneal_steps=args.steps // 4)
    cfg = TrainConfig(steps=args.steps, eval_every=25, patience_evals=15)
    seeds = list(range(args.seeds))

    results = []
    t0 = time.time()
    for chem in chems:
        for method in args.methods:
            for seed in seeds:
                r = run_fold(corpus, chem, method, seed=seed, hp=hp, cfg=cfg)
                results.append(r)
        print(f"  done held-out {chem} ({time.time()-t0:.0f}s elapsed)")

    # write per-row CSV
    rows = ["method,held_out,seed,mape,rmse,mae,frac_clipped,n_train,n_test"]
    for r in results:
        m = r.metrics
        rows.append(f"{r.method},{r.held_out},{r.seed},{m['mape']:.4f},{m['rmse']:.4f},"
                    f"{m['mae']:.4f},{m.get('frac_clipped', 0.0):.4f},{r.n_train},{r.n_test}")
    (REPO / "results" / "loco_results.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Per-cell predictions (the operative, clipped value each method assigned each held-out
    # cell) -> results/loco_predictions.csv. This is the substrate for the decision-cost and
    # trust-score layers; no re-training is needed downstream.
    prows = ["held_out,method,seed,cell_id,chemistry,lab,y_true,y_pred,was_clipped,n_train"]
    for r in results:
        if r.y_true is None:
            continue
        for i in range(len(r.y_true)):
            prows.append(
                f"{r.held_out},{r.method},{r.seed},{r.cell_ids[i]},{r.chemistry[i]},"
                f"{r.lab[i]},{r.y_true[i]:.6f},{r.y_pred[i]:.6f},"
                f"{int(bool(r.was_clipped[i]))},{r.n_train}")
    (REPO / "results" / "loco_predictions.csv").write_text("\n".join(prows) + "\n", encoding="utf-8")

    agg = aggregate(results)

    # summary CSV + console table
    srows = ["method," + ",".join(f"{c}_mape,{c}_std" for c in chems) + ",avg_mape"]
    print(f"\n{'method':14s}" + "".join(f"{c:>14s}" for c in chems) + f"{'avg':>9s}")
    for method in args.methods:
        cells, sc = [], []
        for c in chems:
            v = agg["per_fold"].get((method, c))
            if v:
                cells.append(f"{v['mape_mean']:5.1f}+-{v['mape_std']:4.1f}")
                sc += [f"{v['mape_mean']:.3f}", f"{v['mape_std']:.3f}"]
            else:
                cells.append("   -   "); sc += ["", ""]
        avg = agg["per_method"][method]["mape_mean"]
        print(f"{method:14s}" + "".join(f"{x:>14s}" for x in cells) + f"{avg:8.1f}%")
        srows.append(f"{method}," + ",".join(sc) + f",{avg:.3f}")
    (REPO / "results" / "loco_summary.csv").write_text("\n".join(srows) + "\n", encoding="utf-8")

    print(f"\nwrote results/loco_results.csv, loco_summary.csv, loco_predictions.csv "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
