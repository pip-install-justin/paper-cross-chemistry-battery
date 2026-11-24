"""Paired significance test: is any method's LOCO error distinguishable from ERM?

We pair each method against ERM (MLP) by (held-out chemistry, seed) -- the same seed uses the
same validation split, so the pairing is meaningful -- giving 3 folds x 5 seeds = 15 paired
observations. We report the median paired difference (method - ERM) and a Wilcoxon signed-rank
p-value, testing whether each method is statistically distinguishable from ERM. Also reports the
clipping fractions per fold (transparency for the prediction clipping).

Writes results/significance.csv. Usage: python scripts/run_significance.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

REFERENCE = "erm_mlp"
DG = ["dann", "coral", "irm", "vrex", "groupdro", "mixstyle"]
BASELINES = ["naive_transfer", "elastic_net"]


def main() -> None:
    path = RESULTS / "loco_results.csv"
    if not path.exists():
        raise SystemExit("run scripts/run_experiment.py first")
    rows = list(csv.DictReader(path.open()))

    mape = defaultdict(dict)  # method -> {(fold,seed): mape}
    clip = defaultdict(list)  # (method,fold) -> [frac_clipped]
    for r in rows:
        key = (r["held_out"], r["seed"])
        mape[r["method"]][key] = float(r["mape"])
        if "frac_clipped" in r and r["frac_clipped"]:
            clip[(r["method"], r["held_out"])].append(float(r["frac_clipped"]))

    ref = mape[REFERENCE]
    keys = sorted(ref.keys())
    out = ["method,median_diff_vs_erm,wilcoxon_p,verdict"]
    print(f"Paired vs {REFERENCE} (n={len(keys)} fold x seed pairs):")
    print(f"  {'method':16s} {'median diff':>12s} {'p-value':>9s}   verdict")
    for method in BASELINES + DG:
        if method not in mape:
            continue
        diffs = np.array([mape[method][k] - ref[k] for k in keys if k in mape[method]])
        # Wilcoxon needs some non-zero differences
        try:
            _, p = wilcoxon(diffs)
        except ValueError:
            p = 1.0
        med = float(np.median(diffs))
        if p >= 0.05:
            verdict = "indistinguishable from ERM"
        elif med < 0:
            verdict = "SIGNIFICANTLY BETTER than ERM"
        else:
            verdict = "significantly worse than ERM"
        print(f"  {method:16s} {med:>+12.1f} {p:>9.3f}   {verdict}")
        out.append(f"{method},{med:.2f},{p:.4f},{verdict}")

    # clipping transparency
    print("\nPrediction-clipping fraction (mean over seeds), by method x held-out chemistry:")
    folds = sorted({f for (_, f) in clip})
    methods_c = [m for m in [REFERENCE] + DG + BASELINES if any((m, f) in clip for f in folds)]
    if folds:
        print(f"  {'method':16s} " + " ".join(f"{f:>7s}" for f in folds))
        for m in methods_c:
            vals = [np.mean(clip[(m, f)]) * 100 if (m, f) in clip else np.nan for f in folds]
            print(f"  {m:16s} " + " ".join(f"{v:6.0f}%" if np.isfinite(v) else f"{'-':>7s}"
                                           for v in vals))

    (RESULTS / "significance.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\nwrote results/significance.csv")


if __name__ == "__main__":
    main()
