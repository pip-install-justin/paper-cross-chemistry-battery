"""Unclipped leave-one-chemistry-out results.

The experiment layer clips each prediction to [0.5*min, 2*max] of the training-fold life range, to
bound the physically-meaningless extrapolation blow-ups a linear model produces off-distribution.
To check whether that clip is doing the work, this recomputes the elastic-net LOCO error WITH and
WITHOUT the clip, for both the Delta-Q and the ICA representation, per held-out chemistry.

If the clip mainly tames the NMC/off-distribution blow-ups (leaving the ranking and the ICA-over-
Delta-Q advantage intact), the result is not a clipping artefact.

Writes results/unclipped.csv.
Usage: python scripts/run_unclipped.py
"""

from __future__ import annotations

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
SEEDS = 5


def build():
    cfg = FeatureConfig()
    Xb, Xi, y, chem = [], [], [], []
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
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry)
    return np.array(Xb), np.array(Xi), np.array(y, float), np.array(chem, dtype=object).astype(str)


def loco(X, y, chem, clip):
    out = {}
    for held in CHEMS:
        te = chem == held; tr = ~te
        lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
        ms = []
        for s in range(SEEDS):
            pred = ElasticNetLife(seed=s).fit(X[tr], y[tr]).predict(X[te])
            if clip:
                pred = np.clip(pred, lo, hi)
            ms.append(float(evaluate(y[te], pred)["mape"]))
        out[held] = float(np.mean(ms))
    return out


def main():
    Xb, Xi, y, chem = build()
    print(f"{len(y)} cells\n")
    rows = ["feature_set,clip,LFP,NMC,NCA,avg"]
    print(f"{'set':6s}{'clip':6s}{'LFP':>8s}{'NMC':>10s}{'NCA':>8s}{'avg':>8s}")
    for name, X in (("dq", Xb), ("ica", Xi)):
        for clip in (True, False):
            r = loco(X, y, chem, clip)
            avg = float(np.mean([r[c] for c in CHEMS]))
            rows.append(f"{name},{int(clip)},{r['LFP']:.3f},{r['NMC']:.3f},{r['NCA']:.3f},{avg:.3f}")
            print(f"{name:6s}{'on' if clip else 'off':6s}{r['LFP']:8.1f}{r['NMC']:10.1f}{r['NCA']:8.1f}{avg:8.1f}")
    (REPO / "results" / "unclipped.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\nwrote results/unclipped.csv")


if __name__ == "__main__":
    main()
