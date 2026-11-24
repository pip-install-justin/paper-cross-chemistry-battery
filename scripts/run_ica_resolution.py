"""dQ/dV peak-feature resolution ablation.

The main resolution ablation (run_resolution_ablation.py) covers the Delta-Q log-variance feature.
It does NOT cover the incremental-capacity PEAK features, and differentiating a coarsely-sampled
Q(V) curve is exactly where an electrochemist expects artefacts: a dQ/dV peak read off a 30-point
curve could be noise. We repeat the ablation on the ICA peak features. Take the DENSE MATR curves
(~1000 discharge points), down-sample each cell's cycle-10 and cycle-100 curve to N points -- down to
and below the native resolution of the coarsest non-LFP datasets (~25-30 points) -- and recompute the
ICA features. If the correlation of the transferable peak-height features with log-life survives
coarse sampling, the dQ/dV peak signal is not a differentiation artefact of the fine MATR grid.

Peak-selection rule: the ICA peak is the GLOBAL maximum of |dQ/dV| on the
per-cell normalised voltage grid, after Gaussian smoothing (sigma = 0.015 of the grid). This is a
single, identical rule for every chemistry -- we do not hand-pick a named phase-transition peak, which
would differ by chemistry (LFP has one sharp plateau peak; NMC/NCA are broad and multi-modal). The
transfer result therefore rests on a chemistry-agnostic "largest incremental-capacity peak" summary,
not on aligning specific redox features across chemistries.

Writes results/ica_resolution.csv and prints correlation vs resolution.
Usage: python scripts/run_ica_resolution.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.data.matr import load_matr  # noqa: E402
from xchem.data.schema import CellRecord, QVCurve  # noqa: E402
from xchem.features.ica import ICA_FEATURE_NAMES, ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig  # noqa: E402

DATA = REPO / "data" / "matr"
RESOLUTIONS = [1000, 500, 250, 100, 60, 40, 30, 20, 15]
TRACK = ("ica_peakh_100", "ica_dpeakh")  # the two peak-height features tracked


def _downsample_curve(curve: QVCurve, n: int) -> QVCurve:
    m = curve.capacity_ah.size
    if n >= m:
        return curve
    idx = np.unique(np.linspace(0, m - 1, n).round().astype(int))
    return QVCurve(capacity_ah=curve.capacity_ah[idx], voltage_v=curve.voltage_v[idx])


def _downsample_cell(cell: CellRecord, n: int) -> CellRecord:
    curves = {c: _downsample_curve(qv, n) for c, qv in cell.qv_curves.items()}
    return CellRecord(
        cell_id=cell.cell_id, chemistry=cell.chemistry, lab=cell.lab,
        nominal_capacity_ah=cell.nominal_capacity_ah, v_min_v=cell.v_min_v, v_max_v=cell.v_max_v,
        cycle_index=cell.cycle_index, discharge_capacity_ah=cell.discharge_capacity_ah,
        qv_curves=curves, eol_observed=cell.eol_observed,
        reported_cycle_life=cell.reported_cycle_life)


def main() -> None:
    if not (DATA / "2017-05-12_batchdata_updated_struct_errorcorrect.mat").exists():
        raise SystemExit("MATR data missing. Run: python scripts/download_data.py --dataset matr")

    cells = [c for c in load_matr(DATA) if 10 in c.qv_curves and 100 in c.qv_curves and c.n_cycles >= 100]
    yl = np.log10(np.array([compute_cycle_life(c).cycles for c in cells]))
    native = int(np.median([c.qv_curves[10].capacity_ah.size for c in cells]))
    cfg = FeatureConfig()  # normalised grid, the config the ICA features use
    js = [ICA_FEATURE_NAMES.index(t) for t in TRACK]

    print(f"MATR: {len(cells)} cells, native discharge resolution ~{native} points")
    print("correlation of ICA peak features with log10 life vs sampling resolution\n")
    header = "n_points" + "".join(f"{'r('+t+')':>22s}" for t in TRACK)
    print(header)
    rows = ["n_points," + ",".join(f"pearson_{t},spearman_{t}" for t in TRACK) + ",n_cells"]
    for n in RESOLUTIONS:
        feats = []
        for c in cells:
            try:
                feats.append(ica_features(_downsample_cell(c, n), cfg))
            except ValueError:
                feats.append(np.full(len(ICA_FEATURE_NAMES), np.nan))
        F = np.array(feats)
        cells_line = f"{'(coarse)' if n <= 30 else '':>10s}"
        parts, cvals = [], []
        for t, j in zip(TRACK, js):
            x = F[:, j]
            ok = np.isfinite(x)
            r = float(np.corrcoef(x[ok], yl[ok])[0, 1])
            rho = float(spearmanr(x[ok], yl[ok]).statistic)
            parts.append(f"{r:+.3f}/{rho:+.3f}")
            cvals += [f"{r:.4f}", f"{rho:.4f}"]
        print(f"{n:>8d}" + "".join(f"{p:>22s}" for p in parts) + cells_line)
        rows.append(f"{n}," + ",".join(cvals) + f",{len(cells)}")

    (REPO / "results" / "ica_resolution.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n(values are Pearson/Spearman r.) If the ICA peak-height correlation with life survives\n"
          "down to ~25-30 points (coarse-dataset resolution), the dQ/dV peak is not a differentiation\n"
          "artefact of the dense MATR grid. wrote results/ica_resolution.csv")


if __name__ == "__main__":
    main()
