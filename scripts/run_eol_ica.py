"""Does the ICA cross-chemistry GAIN survive relabeling at 85% / 90% EOL?

run_eol_sensitivity.py tests whether the dQ result (dQ transfers poorly) is robust to the end-of-life
threshold. This script asks the same of the ICA gain. Here we relabel every cell at 80/85/90%
of initial capacity and, at each rule, run leave-one-chemistry-out elastic net on BOTH the dQ
voltage-moment features and the ICA features, reporting the ICA-over-dQ gain. If ICA keeps beating dQ
under every threshold, the gain is not an artefact of the 80% label.

Writes results/eol_ica.csv.
Usage: python scripts/run_eol_ica.py [--seeds 5]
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
from xchem.features.ica import ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")
# 80% is the benchmark's own labelling (prefer_reported=True, so MATR keeps Severson's authoritative
# labels); 85/90% must recompute since no reported labels exist there. We relabel the SAME
# benchmark-eligible cohort at each threshold so only the threshold changes, not the admission.
RULES = [("80%", 0.80, True), ("85%", 0.85, False), ("90%", 0.90, False)]


def eligible(cells, cfg):
    """The exact benchmark cohort: is_benchmark_eligible + both curves + finite dQ and ICA features."""
    keep = []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        try:
            fb, fi = extract_features(c, cfg), ica_features(c, cfg)
        except (ValueError, KeyError):
            continue
        if np.all(np.isfinite(fb)) and np.all(np.isfinite(fi)):
            keep.append((c, fb, fi))
    return keep


def build(cohort, frac, prefer_reported):
    Xb, Xi, y, chem = [], [], [], []
    for c, fb, fi in cohort:
        cl = compute_cycle_life(c, threshold_frac=frac, prefer_reported=prefer_reported)
        if not cl.observed or cl.cycles <= 0:
            continue
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry)
    return (np.array(Xb), np.array(Xi), np.array(y, float),
            np.array(chem, dtype=object).astype(str))


def loco_avg(X, y, chem, seeds):
    per = []
    for held in CHEMS:
        te = chem == held; tr = ~te
        if tr.sum() < 5 or te.sum() < 1:
            continue
        lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
        ms = [float(evaluate(y[te], np.clip(ElasticNetLife(seed=s).fit(X[tr], y[tr]).predict(X[te]), lo, hi))["mape"])
              for s in range(seeds)]
        per.append(float(np.mean(ms)))
    return float(np.mean(per))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    cfg = FeatureConfig()
    cohort = eligible(load_corpus(), cfg)
    rows = ["rule,n,dq_avg_mape,ica_avg_mape,ica_gain"]
    print(f"benchmark-eligible cohort: {len(cohort)} cells (relabelled at each threshold)\n")
    print(f"{'rule':6s}{'n':>6s}{'dq':>8s}{'ica':>8s}{'gain':>8s}")
    for name, frac, pref in RULES:
        Xb, Xi, y, chem = build(cohort, frac, pref)
        dq = loco_avg(Xb, y, chem, args.seeds)
        ica = loco_avg(Xi, y, chem, args.seeds)
        rows.append(f"{name},{len(y)},{dq:.3f},{ica:.3f},{dq-ica:.3f}")
        print(f"{name:6s}{len(y):6d}{dq:8.1f}{ica:8.1f}{dq-ica:+8.1f}")
    (REPO / "results" / "eol_ica.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\nIf ICA keeps beating dQ at 85% and 90%, the gain is not an artefact of the 80% EOL rule."
          "\nwrote results/eol_ica.csv")


if __name__ == "__main__":
    main()
