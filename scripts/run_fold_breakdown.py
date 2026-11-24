"""Per-laboratory breakdown of EVERY held-out-chemistry fold (tests the group-size/life-spread scope
condition of the ICA gain on all three folds). For each held-out chemistry we train
on the other two and report test MAPE per (chemistry, laboratory) group, for dQ and ICA, alongside each
group's cell count and life-range spread. The scope condition predicts large ICA gains on groups with
many cells AND wide life spread, and little/none on narrow-spread or tiny groups.

Writes results/fold_breakdown.csv. Usage: python scripts/run_fold_breakdown.py [--seeds 5]
"""
from __future__ import annotations
import argparse, sys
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


def build():
    cfg = FeatureConfig()
    Xb, Xi, y, chem, lab = [], [], [], [], []
    for c in load_corpus():
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        try:
            fb, fi, cl = extract_features(c, cfg), ica_features(c, cfg), compute_cycle_life(c)
        except (ValueError, KeyError):
            continue
        if not cl.observed or cl.cycles <= 0 or not (np.all(np.isfinite(fb)) and np.all(np.isfinite(fi))):
            continue
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry); lab.append(c.lab)
    return (np.array(Xb), np.array(Xi), np.array(y, float),
            np.array(chem, dtype=object).astype(str), np.array(lab, dtype=object).astype(str))


def fold_preds(X, y, chem, held, seeds):
    te = chem == held; tr = ~te
    lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
    P = np.zeros((seeds, int(te.sum())))
    for s in range(seeds):
        P[s] = np.clip(ElasticNetLife(seed=s).fit(X[tr], y[tr]).predict(X[te]), lo, hi)
    return P.mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    Xb, Xi, y, chem, lab = build()
    rows = ["held_chem,lab,n,spread,dq_mape,ica_mape,ica_gain"]
    print(f"{'fold':6s}{'lab':10s}{'n':>4s}{'spread':>8s}{'dq':>8s}{'ica':>8s}{'gain':>8s}")
    for held in CHEMS:
        te = chem == held
        yt, labt = y[te], lab[te]
        pdq = fold_preds(Xb, y, chem, held, args.seeds)
        pica = fold_preds(Xi, y, chem, held, args.seeds)
        for L in sorted(set(labt)):
            m = labt == L
            spread = float(yt[m].max() / yt[m].min())
            dq = float(evaluate(yt[m], pdq[m])["mape"]); ica = float(evaluate(yt[m], pica[m])["mape"])
            rows.append(f"{held},{L},{int(m.sum())},{spread:.2f},{dq:.3f},{ica:.3f},{dq-ica:.3f}")
            print(f"{held:6s}{L:10s}{int(m.sum()):>4d}{spread:>8.1f}{dq:>8.1f}{ica:>8.1f}{dq-ica:>+8.1f}")
        print()
    (REPO / "results" / "fold_breakdown.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote results/fold_breakdown.csv")


if __name__ == "__main__":
    main()
