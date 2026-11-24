"""Learned-feature (raw Delta-Q(V) curve) LOCO experiment: do learned features transfer better?

We feed the full Delta-Q(V) curve to four sequence models (1D-CNN, Transformer, PatchTST, DLinear)
that learn their own representation, under the identical leave-one-chemistry-out protocol
(target-blind (chemistry, lab) validation, same prediction clipping), and compare their
cross-chemistry error to the hand-crafted-feature models. If the learned-feature models do not
beat the linear baseline off-chemistry, the failure is in the early-cycle SIGNAL, not the
featurisation or the architecture.

Writes results/raw_curve_loco.csv and prints the comparison.

Usage: python scripts/run_raw_curve.py [--seeds 5]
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
from xchem.features.severson import FeatureConfig, delta_q  # noqa: E402
from xchem.models.curve_cnn import CurveTrainConfig, train_predict_curve  # noqa: E402

N_POINTS = 128
CHEMS = ["LFP", "NMC", "NCA"]


def build_curve_matrix(min_cycles=100):
    """Return (C, y, chem, lab) for benchmark-eligible cells: C = downsampled Delta-Q(V)."""
    cfg = FeatureConfig(voltage_mode="normalised", grid_points=1000, early_cycle=10, late_cycle=100)
    cells = load_corpus()
    C, y, chem, lab = [], [], [], []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=min_cycles):
            continue
        if 10 not in c.qv_curves or 100 not in c.qv_curves:
            continue
        try:
            dq = delta_q(c, cfg)
            cl = compute_cycle_life(c)
        except (ValueError, KeyError):
            continue
        if not cl.observed or cl.cycles <= 0 or not np.all(np.isfinite(dq)):
            continue
        idx = np.linspace(0, dq.size - 1, N_POINTS).round().astype(int)
        C.append(dq[idx]); y.append(cl.cycles); chem.append(c.chemistry); lab.append(c.lab)
    return (np.array(C), np.array(y), np.array(chem, dtype=object).astype(str),
            np.array(lab, dtype=object).astype(str))


def env_ids(chem, lab):
    keys = [f"{c}|{l}" for c, l in zip(chem, lab)]
    uniq = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.array([uniq[k] for k in keys])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    C, y, chem, lab = build_curve_matrix()
    print(f"curve corpus: {len(y)} cells, Delta-Q(V) downsampled to {N_POINTS} points")

    rows = ["model,held_out,seed,mape,rmse,frac_clipped"]
    # Four learned-representation architectures spanning the modern sequence-model families:
    # the 1D-CNN, a self-attention Transformer, PatchTST (the
    # patch-Transformer with RevIN instance-norm -- the architecture the battery foundation
    # models are built on, and the design most able to absorb a scale shift), and DLinear (the
    # strong linear baseline that often beats Transformers, here also = linear-on-raw-curve).
    # All learn their own features from the raw curve; if none transfers, the failure is in the
    # signal, not the featurisation or the architecture.
    for model_kind in ("cnn", "transformer", "patchtst", "dlinear"):
        per_fold = {}
        for held in CHEMS:
            if not np.any(chem == held):
                continue
            test = chem == held
            src = ~test
            env = env_ids(chem[src], lab[src])
            mapes = []
            for seed in range(args.seeds):
                rng = np.random.default_rng(seed)
                uniq = sorted(set(env.tolist()))
                val_env = rng.choice(uniq)
                vmask = env == val_env
                Ctr, ytr = C[src][~vmask], y[src][~vmask]
                Cva, yva = C[src][vmask], y[src][vmask]
                cfg = CurveTrainConfig(seed=seed)
                pred = train_predict_curve(Ctr, ytr, Cva, yva, C[test], cfg, model_kind=model_kind)
                lo, hi = 0.5 * ytr.min(), 2.0 * ytr.max()
                clipped = np.clip(pred, lo, hi)
                fc = float(np.mean((pred < lo) | (pred > hi)))
                m = evaluate(y[test], clipped)
                mapes.append(m["mape"])
                rows.append(f"{model_kind},{held},{seed},{m['mape']:.4f},{m['rmse']:.4f},{fc:.4f}")
            per_fold[held] = (float(np.mean(mapes)), float(np.std(mapes)))
            print(f"  [{model_kind}] held-out {held}: MAPE {np.mean(mapes):5.1f} +- {np.std(mapes):.1f}%")
        avg = float(np.mean([v[0] for v in per_fold.values()]))
        print(f"  [{model_kind}] average LOCO MAPE: {avg:.1f}%\n")
    print("compare to hand-crafted-feature models in results/loco_summary.csv.")
    (REPO / "results" / "raw_curve_loco.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote results/raw_curve_loco.csv")


if __name__ == "__main__":
    main()
