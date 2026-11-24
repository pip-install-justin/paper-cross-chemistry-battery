"""Observation-window sweep: does a LATER early-cycle window transfer better?

The benchmark predicts life from Delta-Q(100-10)(V). A natural question is whether the signal
appears if one looks a bit later. We test it directly: re-parse the corpus retaining Q(V) at cycles
10, 50, 100, 150 and 200, and re-run the leave-one-chemistry-out elastic net using Delta-Q(W-10)(V)
for W in {50, 100, 150, 200} (all other features held fixed). One fixed cohort is used for every
window: benchmark-eligible cells with Q(V) at all retained cycles and an end of life after cycle
200, so the cohort is smaller than the main benchmark and biased toward longer-lived cells. If
cross-chemistry error does not improve with a later window, the decoupling is not a matter of
looking too early.

Writes results/window_sweep.csv. Usage: python scripts/run_window_sweep.py [--seeds 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.eval.metrics import evaluate  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")
WINDOWS = (50, 100, 150, 200)
RETAIN = (10, 50, 100, 150, 200)


def fixed_cohort(cells):
    """Benchmark-eligible cells with Q(V) retained at EVERY window cycle. Held FIXED across all
    windows so a change in cross-chemistry error is attributable to the window, not the cell set
    (removing the confound that larger windows otherwise admit only longer-lived cells). The same
    eligibility gate as the benchmark applies, so partial-depth-of-discharge and blended-cathode
    cells never enter."""
    out = []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=max(RETAIN)):
            continue
        if not all(cyc in c.qv_curves for cyc in RETAIN):
            continue
        cl = compute_cycle_life(c)
        if cl.observed and cl.cycles > 0:
            out.append((c, float(cl.cycles)))
    return out


def features_for_window(cohort, W):
    cfg = FeatureConfig(early_cycle=10, late_cycle=W)
    X, y, chem, lab = [], [], [], []
    for c, life in cohort:
        try:
            f = extract_features(c, cfg)
        except (ValueError, KeyError):
            continue
        if not np.all(np.isfinite(f)):
            continue
        X.append(f); y.append(life); chem.append(c.chemistry); lab.append(c.lab)
    return (np.array(X), np.array(y, float),
            np.array(chem, dtype=object).astype(str), np.array(lab, dtype=object).astype(str))


def loco_mape(X, y, chem, seeds):
    out = {}
    for held in CHEMS:
        if not np.any(chem == held):
            out[held] = float("nan"); continue
        test = chem == held; src = ~test
        if not np.any(src):
            out[held] = float("nan"); continue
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
    cells = load_corpus(retain_cycles=RETAIN)
    cohort = fixed_cohort(cells)
    from collections import Counter
    comp = Counter(c.chemistry for c, _ in cohort)
    print(f"fixed cohort: {len(cohort)} cells present at all of {RETAIN} with observed EOL "
          f"({dict(comp)})")

    rows = ["window,held_out,n_admitted,n_test,mape"]
    print(f"{'window':>7s} {'n':>5s} {'LFP':>7s} {'NMC':>7s} {'NCA':>7s} {'avg':>7s}")
    for W in WINDOWS:
        X, y, chem, lab = features_for_window(cohort, W)
        if len(y) == 0:
            print(f"{W:7d} {0:5d}   (no cells retain Q(V) at this cycle)")
            continue
        res = loco_mape(X, y, chem, args.seeds)
        avg = float(np.mean([res[c] for c in CHEMS if np.isfinite(res[c])]))
        for held in CHEMS:
            rows.append(f"{W},{held},{len(y)},{int(np.sum(chem == held))},{res[held]:.4f}")
        print(f"{W:7d} {len(y):5d} " + " ".join(f"{res[c]:7.1f}" for c in CHEMS) + f" {avg:7.1f}")
    (REPO / "results" / "window_sweep.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\nDelta-Q(100-10) is W=100 (the main protocol's window, here on the fixed cohort). If later "
          "windows do not lower cross-chemistry error, looking later does not restore transfer.")
    print("wrote results/window_sweep.csv")


if __name__ == "__main__":
    main()
