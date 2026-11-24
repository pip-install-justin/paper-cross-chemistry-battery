"""EOL-rule sensitivity: is the "nothing transfers off-chemistry" verdict an artefact of the
80%-of-initial end-of-life definition?

We relabel every cell under four end-of-life rules and re-run the leave-one-chemistry-out
elastic-net benchmark under each:
  * 80% of initial capacity  (the benchmark's rule);
  * 85% of initial capacity;
  * 90% of initial capacity;
  * 80% of NOMINAL (nameplate) capacity  (the common industrial convention).
Features are unchanged (they do not depend on the EOL rule); only the label y and the admitted set
(cells that actually reach the threshold in-window) change. If the cross-chemistry error stays
large under every rule, the verdict is not a labelling artefact.

The cohort is the benchmark cohort (eligibility gate applied), and every label here is recomputed from
the capacity series. The 80%-of-initial row therefore differs from the main benchmark: the
benchmark uses Severson's reported MATR lives, and MATR cells whose recorded series stops before the
crossing drop out of this row. results/eol_ica.csv relabels with the benchmark's own labelling and
reproduces the main benchmark at 80%; the paper uses this file only for the nominal-capacity rule.

Writes results/eol_sensitivity.csv. Usage: python scripts/run_eol_sensitivity.py [--seeds 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life, smooth_capacity  # noqa: E402
from xchem.eval.metrics import evaluate  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")
# (label, threshold_frac, reference)
RULES = [("80%-initial", 0.80, "initial"), ("85%-initial", 0.85, "initial"),
         ("90%-initial", 0.90, "initial"), ("80%-nominal", 0.80, "nominal")]


def label_under_rule(cell, frac: float, reference: str):
    """(cycles, observed) under a threshold_frac of either initial or nominal capacity."""
    if reference == "initial":
        cl = compute_cycle_life(cell, threshold_frac=frac, prefer_reported=False)
        return cl.cycles, cl.observed
    thr = frac * cell.nominal_capacity_ah
    idx, cap = cell.discharge_capacity_series()
    sm = smooth_capacity(cap)
    below = np.flatnonzero(sm <= thr)
    if below.size == 0:
        return float("nan"), False
    return float(idx[int(below[0])]), True


def build_for_rule(cells, cfg, frac, reference):
    X, y, chem, lab = [], [], [], []
    for c in cells:
        # the benchmark gate (in-scope chemistry, observed 80%-initial EOL, >= 100 cycles) fixes the
        # cohort, so every rule relabels the SAME cells
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        cyc, observed = label_under_rule(c, frac, reference)
        if not observed or not np.isfinite(cyc) or cyc <= 0:
            continue
        try:
            fb = extract_features(c, cfg)
        except (ValueError, KeyError):
            continue
        if not np.all(np.isfinite(fb)):
            continue
        X.append(fb); y.append(cyc); chem.append(c.chemistry); lab.append(c.lab)
    return (np.array(X), np.array(y, float),
            np.array(chem, dtype=object).astype(str), np.array(lab, dtype=object).astype(str))


def loco_mape(X, y, chem, seeds):
    out = {}
    for held in CHEMS:
        if not np.any(chem == held):
            out[held] = float("nan"); continue
        test = chem == held; src = ~test
        lo, hi = 0.5 * float(y[src].min()), 2.0 * float(y[src].max())
        mapes = []
        for seed in range(seeds):
            pred = np.clip(ElasticNetLife(seed=seed).fit(X[src], y[src]).predict(X[test]), lo, hi)
            mapes.append(float(evaluate(y[test], pred)["mape"]))
        out[held] = float(np.mean(mapes))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    cfg = FeatureConfig()
    cells = load_corpus()

    rows = ["rule,threshold_frac,reference,held_out,n_admitted,n_test,mape"]
    print(f"{'rule':14s} {'n':>5s} {'LFP':>7s} {'NMC':>7s} {'NCA':>7s} {'avg':>7s}")
    for name, frac, ref in RULES:
        X, y, chem, lab = build_for_rule(cells, cfg, frac, ref)
        res = loco_mape(X, y, chem, args.seeds)
        avg = float(np.mean([res[c] for c in CHEMS if np.isfinite(res[c])]))
        for held in CHEMS:
            rows.append(f"{name},{frac},{ref},{held},{len(y)},{int(np.sum(chem==held))},"
                        f"{res[held]:.4f}")
        print(f"{name:14s} {len(y):5d} " + " ".join(f"{res[c]:7.1f}" for c in CHEMS) + f" {avg:7.1f}")
    (REPO / "results" / "eol_sensitivity.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\nIf the cross-chemistry error stays large under every rule, the "
          "'nothing transfers' verdict is not an artefact of the EOL definition.")
    print("wrote results/eol_sensitivity.csv")


if __name__ == "__main__":
    main()
