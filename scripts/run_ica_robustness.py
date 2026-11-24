"""ICA robustness: is the cross-chemistry transfer result an artefact of the dQ/dV smoothing?

The incremental-capacity features Gaussian-smooth dQ/dV with a width sigma_frac (default 0.015 of
the grid). The transfer advantage could be a quirk of that arbitrary choice. We sweep sigma_frac
over a wide range and re-run the ICA-only leave-one-chemistry-out elastic net at each. If the
average MAPE holds across the sweep, the finding is not a smoothing artefact.

Writes results/ica_robustness.csv. Usage: python scripts/run_ica_robustness.py [--seeds 5]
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
from xchem.features.ica import ica_features, incremental_capacity  # noqa: E402
from xchem.features.severson import FeatureConfig, qv_curve  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402


def peak_fwhm_grid(cells, cfg, chem, sigma=0.015):
    """Median full-width-at-half-maximum (in grid points) of the cycle-100 |dQ/dV| peak, per
    chemistry. Shows why a Gaussian of width sigma*grid merges the broad NCA peak: when sigma (in
    points) approaches the peak's own FWHM, the global maximum is displaced."""
    widths = []
    for c in cells:
        if c.chemistry != chem or not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.late_cycle not in c.qv_curves:
            continue
        try:
            v, q = qv_curve(c, cfg.late_cycle, cfg)
            ic = np.abs(incremental_capacity(v, q, sigma_frac=sigma))
        except (ValueError, KeyError):
            continue
        pk = float(np.max(ic))
        if pk <= 0:
            continue
        widths.append(int(np.sum(ic >= 0.5 * pk)))  # points above half-max
    return float(np.median(widths)) if widths else float("nan")

CHEMS = ("LFP", "NMC", "NCA")
SIGMAS = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.050)


def build(cells, cfg, sigma):
    Xi, y, chem, lab = [], [], [], []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        try:
            fi = ica_features(c, cfg, sigma_frac=sigma)
            cl = compute_cycle_life(c)
        except (ValueError, KeyError):
            continue
        if not cl.observed or cl.cycles <= 0 or not np.all(np.isfinite(fi)):
            continue
        Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry); lab.append(c.lab)
    return (np.array(Xi), np.array(y, float), np.array(chem, dtype=object).astype(str))


def loco_mape(X, y, chem, seeds):
    out = {}
    for held in CHEMS:
        test = chem == held; src = ~test
        lo, hi = 0.5 * float(y[src].min()), 2.0 * float(y[src].max())
        mapes = [float(evaluate(y[test], np.clip(
            ElasticNetLife(seed=s).fit(X[src], y[src]).predict(X[test]), lo, hi))["mape"])
            for s in range(seeds)]
        out[held] = float(np.mean(mapes))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    cells = load_corpus()
    cfg = FeatureConfig()
    rows = ["sigma_frac,held_out,mape"]
    print(f"{'sigma_frac':>10s} {'LFP':>7s} {'NMC':>7s} {'NCA':>7s} {'avg':>7s}")
    for sigma in SIGMAS:
        X, y, chem = build(cells, cfg, sigma)
        res = loco_mape(X, y, chem, args.seeds)
        avg = float(np.mean([res[c] for c in CHEMS]))
        for held in CHEMS:
            rows.append(f"{sigma},{held},{res[held]:.4f}")
        print(f"{sigma:10.3f} " + " ".join(f"{res[c]:7.1f}" for c in CHEMS) + f" {avg:7.1f}")
    (REPO / "results" / "ica_robustness.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # peak width per chemistry at the default sigma=0.015 (grid = cfg.grid_points points)
    print(f"\nMedian cycle-100 |dQ/dV| peak FWHM (grid points, grid={cfg.grid_points}, sigma=0.015):")
    for ch in CHEMS:
        w = peak_fwhm_grid(cells, cfg, ch, sigma=0.015)
        print(f"  {ch}: {w:.0f} points  (sigma=0.015 -> {0.015*cfg.grid_points:.0f} pts; "
              f"sigma=0.03 -> {0.03*cfg.grid_points:.0f} pts)")
    print("\nIf avg MAPE is stable across the sweep, the ICA transfer result is not a smoothing "
          "artefact; the NCA collapse sets in when the Gaussian width approaches the NCA peak FWHM."
          "\nwrote results/ica_robustness.csv")


if __name__ == "__main__":
    main()
