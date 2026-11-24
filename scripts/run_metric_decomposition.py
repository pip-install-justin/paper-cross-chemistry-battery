"""Level versus ranking, and a symmetric error, for every model and feature set.

MAPE is asymmetric in this setting: over-predicting a held-out chemistry's life is penalized without
bound, while under-predicting is capped at 100%. A representation can therefore cut MAPE sharply by
correcting the level of its predictions (the held-out chemistry's typical life) without ranking the
cells any better. This script separates the two for every (feature set, method) in the zoo, from the
per-cell predictions written by scripts/run_ica_zoo.py:

  mape                 -- mean absolute percentage error, the primary metric;
  sym_log_err          -- mean |log10(predicted / true)|, symmetric in over- and under-prediction;
  median_ratio         -- the level bias, median predicted / true life on the held-out chemistry;
  pooled_spearman      -- rank agreement over all held-out cells;
  within_lab_spearman  -- rank agreement inside each laboratory (groups with >= 4 cells), cell-weighted;
  mape_level_corrected -- MAPE after dividing the predictions by the fold's median ratio, an oracle
                          that removes the level bias and leaves only the ranking and spread;
  sym_log_err_level_corrected -- the symmetric error after the same level correction, so a model can be
                          compared with the target-median constant on equal terms (both know the level).

Reference row "target_median_oracle": a constant at the held-out chemistry's own median life (uses
target labels; it knows the level and nothing else). Each quantity is computed per fold and seed,
averaged over seeds, then over the three folds.

Writes results/metric_decomposition.csv (per fold and fold-averaged).
Usage: python scripts/run_metric_decomposition.py
"""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
CHEMS = ("LFP", "NMC", "NCA")


def scores(yt, yp, lab):
    ratio = yp / yt
    med = float(np.median(ratio))
    out = {
        "mape": float(np.mean(np.abs(yp - yt) / yt) * 100),
        "sym_log_err": float(np.mean(np.abs(np.log10(ratio)))),
        "median_ratio": med,
        "pooled_spearman": float(spearmanr(yp, yt).statistic) if np.std(yp) > 0 else float("nan"),
        "mape_level_corrected": float(np.mean(np.abs(yp / med - yt) / yt) * 100),
        "sym_log_err_level_corrected": float(np.mean(np.abs(np.log10(ratio / med)))),
    }
    num, den = 0.0, 0
    for L in sorted(set(lab)):
        g = lab == L
        if g.sum() >= 4 and np.std(yp[g]) > 0:
            num += g.sum() * float(spearmanr(yp[g], yt[g]).statistic); den += g.sum()
    out["within_lab_spearman"] = num / den if den else float("nan")
    return out


KEYS = ("mape", "sym_log_err", "median_ratio", "pooled_spearman", "within_lab_spearman", "mape_level_corrected",
        "sym_log_err_level_corrected")


def main() -> None:
    p = REPO / "results" / "ica_zoo_predictions.csv"
    if not p.exists():
        raise SystemExit("results/ica_zoo_predictions.csv missing. Run: python scripts/run_ica_zoo.py")
    data = defaultdict(lambda: defaultdict(list))  # (set, method, fold, seed) -> columns
    for r in csv.DictReader(io.open(p, encoding="utf-8")):
        k = (r["feature_set"], r["method"], r["held_out"], int(r["seed"]))
        d = data[k]
        d["y_true"].append(float(r["y_true"])); d["y_pred"].append(float(r["y_pred"])); d["lab"].append(r["lab"])

    per = defaultdict(lambda: defaultdict(list))  # (set, method, fold) -> key -> list over seeds
    truth = {}
    for (fs, m, fold, seed), d in data.items():
        yt, yp, lab = np.array(d["y_true"]), np.array(d["y_pred"]), np.array(d["lab"])
        truth[fold] = (yt, lab)
        s = scores(yt, yp, lab)
        for k in KEYS:
            per[(fs, m, fold)][k].append(s[k])

    rows = ["feature_set,method,held_out," + ",".join(KEYS)]
    combos = sorted({(fs, m) for fs, m, _ in per})
    for fs, m in combos:
        fold_vals = {k: [] for k in KEYS}
        for fold in CHEMS:
            if (fs, m, fold) not in per:
                continue
            v = {k: float(np.nanmean(per[(fs, m, fold)][k])) for k in KEYS}
            rows.append(f"{fs},{m},{fold}," + ",".join(f"{v[k]:.4f}" for k in KEYS))
            for k in KEYS:
                fold_vals[k].append(v[k])
        rows.append(f"{fs},{m},AVG," + ",".join(f"{np.nanmean(fold_vals[k]):.4f}" for k in KEYS))

    fold_vals = {k: [] for k in KEYS}
    for fold in CHEMS:
        yt, lab = truth[fold]
        s = scores(yt, np.full(len(yt), float(np.median(yt))), lab)
        rows.append(f"reference,target_median_oracle,{fold}," + ",".join(f"{s[k]:.4f}" for k in KEYS))
        for k in KEYS:
            fold_vals[k].append(s[k])
    rows.append("reference,target_median_oracle,AVG," + ",".join(f"{np.nanmean(fold_vals[k]):.4f}" for k in KEYS))

    (REPO / "results" / "metric_decomposition.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(r for r in rows if ",AVG," in r or r.startswith("feature_set")))
    print("wrote results/metric_decomposition.csv")


if __name__ == "__main__":
    main()
