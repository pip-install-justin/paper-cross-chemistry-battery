"""Sampling-resolution ablation.

Question: is the collapse of the dQ(V) features off-LFP (near-zero correlation with life in NCA,
reversed in some NMC/LFP datasets) a genuine physico-chemical disconnect, or merely an artefact of
coarser voltage sampling in the non-MATR datasets (MATR ships ~1000-point discharge curves;
SNL/Tongji are far coarser, ~25-60 points)?

Test: take the DENSE MATR curves (where dq_log_var correlates strongly with log-life) and
DOWN-SAMPLE each cell's cycle-10 and cycle-100 discharge curves to N points before feature
extraction, for N from ~1000 down to ~15. If the correlation survives coarse sampling, the
off-LFP failure is NOT a resolution artefact. If it collapses at NCA/SNL-like resolution,
coarse sampling may explain part of the failure.

Writes results/resolution_ablation.csv and prints the correlation vs resolution.

Usage: python scripts/run_resolution_ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.data.matr import load_matr  # noqa: E402
from xchem.data.schema import CellRecord, QVCurve  # noqa: E402
from xchem.features.severson import FEATURE_NAMES, FeatureConfig, extract_features  # noqa: E402

DATA = REPO / "data" / "matr"
# Native discharge-point counts observed in the corpus (approx): MATR ~1000, Tongji ~30-120,
# SNL ~25-30. We sweep across and past these.
RESOLUTIONS = [1000, 500, 250, 100, 60, 40, 30, 20, 15]


def _downsample_curve(curve: QVCurve, n: int) -> QVCurve:
    """Keep n points of the (voltage, capacity) discharge curve, evenly spaced along the
    measured trajectory (mimicking a coarser instrument that logs fewer points per cycle)."""
    m = curve.capacity_ah.size
    if n >= m:
        return curve
    idx = np.linspace(0, m - 1, n).round().astype(int)
    idx = np.unique(idx)
    return QVCurve(capacity_ah=curve.capacity_ah[idx], voltage_v=curve.voltage_v[idx])


def _downsample_cell(cell: CellRecord, n: int) -> CellRecord:
    curves = {c: _downsample_curve(qv, n) for c, qv in cell.qv_curves.items()}
    return CellRecord(
        cell_id=cell.cell_id, chemistry=cell.chemistry, lab=cell.lab,
        nominal_capacity_ah=cell.nominal_capacity_ah, v_min_v=cell.v_min_v, v_max_v=cell.v_max_v,
        cycle_index=cell.cycle_index, discharge_capacity_ah=cell.discharge_capacity_ah,
        qv_curves=curves, eol_observed=cell.eol_observed,
        reported_cycle_life=cell.reported_cycle_life,
    )


def main() -> None:
    if not (DATA / "2017-05-12_batchdata_updated_struct_errorcorrect.mat").exists():
        raise SystemExit("MATR data missing. Run: python scripts/download_data.py --dataset matr")

    cells = [c for c in load_matr(DATA) if 10 in c.qv_curves and 100 in c.qv_curves
             and c.n_cycles >= 100]
    lives = np.array([compute_cycle_life(c).cycles for c in cells])
    yl = np.log10(lives)
    # native resolution of MATR cycle-10 curve (sanity)
    native = int(np.median([c.qv_curves[10].capacity_ah.size for c in cells]))
    j = FEATURE_NAMES.index("dq_log_var")
    cfg = FeatureConfig(voltage_mode="absolute", abs_v_min=2.0, abs_v_max=3.5, grid_points=1000)

    print(f"MATR: {len(cells)} cells, native discharge resolution ~{native} points\n")
    print(f"{'N_points':>9s}  {'corr(dq_log_var, log-life)':>26s}  {'note':>16s}")
    rows = ["n_points,corr_dq_log_var,n_cells"]
    for n in RESOLUTIONS:
        xs = []
        for c in cells:
            ds = _downsample_cell(c, n)
            xs.append(extract_features(ds, cfg)[j])
        xs = np.array(xs)
        r = float(np.corrcoef(xs, yl)[0, 1])
        rows.append(f"{n},{r:.4f},{len(cells)}")
        print(f"{n:>9d}  {r:>26.3f}  {'(SNL-like)' if n<=30 else '':>16s}")

    (REPO / "results" / "resolution_ablation.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\nInterpretation: if the correlation stays strongly negative down to ~25-30 points\n"
          "(SNL/Tongji resolution), the off-LFP feature collapse is NOT a sampling artefact.")


if __name__ == "__main__":
    main()
