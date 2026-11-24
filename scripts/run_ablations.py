"""Voltage-normalisation ablation and the per-group feature-correlation map.

(1) Voltage-normalisation ablation. The corpus is built twice, with each cell's voltage axis
    normalised to [0, 1] between its own cutoffs and on a shared absolute voltage grid, and the
    leave-one-chemistry-out elastic-net MAPE is measured under each.

(2) Feature-correlation map. For each chemistry-laboratory group, the Pearson correlation of every
    early-cycle feature with log10 cycle life (Figure 3).

Writes results/ablation_voltage.csv and results/feature_transfer_by_group.csv.

Usage: python scripts/run_ablations.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import available_specs, build_corpus, load_corpus  # noqa: E402
from xchem.eval.experiment import run_fold  # noqa: E402
from xchem.eval.transfer import correlation_matrix_by_group  # noqa: E402
from xchem.features.severson import FeatureConfig  # noqa: E402

CHEMS = ["LFP", "NMC", "NCA"]


def voltage_ablation(cells):
    """LOCO elastic-net MAPE with voltage normalisation ON vs OFF."""
    rows = ["mode,held_out,mape,rmse,n_test"]
    summary = {}
    for mode, vmode in [("normalised", "normalised"), ("absolute", "absolute")]:
        cfg = FeatureConfig(voltage_mode=vmode, grid_points=1000, early_cycle=10, late_cycle=100)
        corpus = build_corpus(cells, cfg)
        chems = [c for c in CHEMS if np.any(corpus.chemistry == c)]
        mapes = []
        for chem in chems:
            r = run_fold(corpus, chem, "elastic_net", seed=0)
            rows.append(f"{mode},{chem},{r.metrics['mape']:.4f},{r.metrics['rmse']:.4f},{r.n_test}")
            mapes.append(r.metrics["mape"])
        summary[mode] = float(np.mean(mapes))
    (REPO / "results" / "ablation_voltage.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("VOLTAGE-NORMALISATION ABLATION (LOCO elastic-net avg MAPE):")
    print(f"  normalised (cross-chemistry) : {summary['normalised']:.1f}%")
    print(f"  absolute   (shared grid)     : {summary['absolute']:.1f}%")
    delta = summary["absolute"] - summary["normalised"]
    print(f"  difference (absolute - normalised): {delta:+.1f} MAPE points")
    return summary


def feature_transfer_by_group(cells):
    cfg = FeatureConfig(voltage_mode="normalised", grid_points=1000)
    corpus = build_corpus(cells, cfg)
    labels, names, C = correlation_matrix_by_group(corpus)
    grows = ["feature," + ",".join(labels)]
    print("\nPer-(chemistry, lab) correlation of features with log-life:")
    print(f"  {'feature':16s} " + " ".join(f"{lab:>10s}" for lab in labels))
    for j, name in enumerate(names):
        vals = C[:, j]
        grows.append(f"{name}," + ",".join(f"{v:.4f}" for v in vals))
        print(f"  {name:16s} " + " ".join(f"{v:+10.2f}" if np.isfinite(v) else f"{'nan':>10s}"
                                           for v in vals))
    (REPO / "results" / "feature_transfer_by_group.csv").write_text(
        "\n".join(grows) + "\n", encoding="utf-8")


def main() -> None:
    specs = available_specs()
    print("datasets:", [s.key for s in specs])
    cells = load_corpus(specs=specs)
    voltage_ablation(cells)
    feature_transfer_by_group(cells)
    print("\nwrote results/ablation_voltage.csv, feature_transfer_by_group.csv")


if __name__ == "__main__":
    main()
