"""Uncertainty and threshold sensitivity of the grading-cost layer (post-hoc; no re-training).

scripts/run_decision_cost.py prices chemistry-blind grading with the elastic net at one threshold
(tau = 500 cycles) on one split. This script adds what that single number leaves out:
  * bootstrap 95% intervals (cells resampled within each chemistry, 2000 draws) on the cost of
    chemistry shift, i.e. chemistry-blind minus chemistry-matched grading cost, $/kWh;
  * the prevalence behind each number: the share of the chemistry's cells that truly meet tau;
  * a chemistry-relative threshold, tau = the held-out chemistry's own median life, so each
    chemistry's grading problem has the same prevalence (50%);
  * the chemistry-blind cost with ERM and IRM predictions instead of the elastic net (the
    chemistry-matched reference stays the within-chemistry elastic net);
  * bootstrap intervals on each method's chemistry-blind cost, to show how far apart the methods
    really are when ranked by cost;
  * the cost of chemistry shift per laboratory, and a laboratory-level bootstrap (whole
    laboratories resampled with replacement within each chemistry, cells kept together), since the
    cells of one laboratory share its protocol and are not independent draws.

Writes results/decision_robustness.csv and results/decision_robustness_labs.csv.
Usage: python scripts/run_decision_robustness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.econ.cost import CostParams, SCENARIOS, cell_costs, summary  # noqa: E402

CHEMS = ["LFP", "NMC", "NCA"]
N_BOOT = 2000
SEED = 0


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def main() -> None:
    loco = pd.read_csv(REPO / "results" / "loco_predictions.csv")
    cross = (loco.groupby(["method", "cell_id", "chemistry"], as_index=False)
             .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")))
    within = pd.read_csv(REPO / "results" / "within_chem_predictions.csv").set_index("cell_id")
    rng = np.random.default_rng(SEED)
    rows = []
    for chem in CHEMS:
        base = cross[(cross.chemistry == chem)].set_index("cell_id")
        cells = [c for c in base[base.method == "elastic_net"].index if c in within.index]
        yt = base[base.method == "elastic_net"].loc[cells, "y_true"].to_numpy()
        yp_w = within.loc[cells, "y_pred"].to_numpy()
        boots = [rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT)]
        for tau_name, tau in (("tau500", 500.0), ("tau_chem_median", float(np.median(yt)))):
            prevalence = float(np.mean(yt >= tau))
            for scen, p in SCENARIOS.items():
                p2 = CostParams(tau=tau, c_fail=p.c_fail, c_waste=p.c_waste)
                for method in ("elastic_net", "erm_mlp", "irm"):
                    yp_c = base[base.method == method].loc[cells, "y_pred"].to_numpy()
                    shift = summary(yt, yp_c, p2)["mean_cost"] - summary(yt, yp_w, p2)["mean_cost"]
                    bs = [summary(yt[b], yp_c[b], p2)["mean_cost"] - summary(yt[b], yp_w[b], p2)["mean_cost"]
                          for b in boots]
                    lo, hi = ci(bs)
                    rows.append({"analysis": "cost_of_chemistry_shift", "chemistry": chem, "threshold": tau_name,
                                 "tau": round(tau, 1), "prevalence_true_accept": round(prevalence, 4),
                                 "scenario": scen, "method": method, "value_per_kwh": round(shift, 4),
                                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n": len(yt)})
    # method spread in chemistry-blind cost (stationary, tau=500), pooled over all held-out cells
    p = SCENARIOS["stationary"]
    pooled_idx = None
    for method in sorted(cross.method.unique()):
        sub = cross[cross.method == method].sort_values("cell_id")
        yt, yp = sub.y_true.to_numpy(), sub.y_pred.to_numpy()
        if pooled_idx is None:
            pooled_idx = [rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT)]
        v = summary(yt, yp, p)["mean_cost"]
        lo, hi = ci([summary(yt[b], yp[b], p)["mean_cost"] for b in pooled_idx])
        rows.append({"analysis": "method_cost_pooled", "chemistry": "ALL", "threshold": "tau500", "tau": 500.0,
                     "prevalence_true_accept": float(np.mean(yt >= 500.0)), "scenario": "stationary",
                     "method": method, "value_per_kwh": round(v, 4), "ci_lo": round(lo, 4),
                     "ci_hi": round(hi, 4), "n": len(yt)})
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "results" / "decision_robustness.csv", index=False, lineterminator="\n")
    print(df.to_string(index=False))
    print("wrote results/decision_robustness.csv")

    # per-laboratory cost of chemistry shift (tau = 500) and a laboratory-level bootstrap; a separate
    # generator keeps the cell-level draws above unchanged
    lab_of = loco.groupby("cell_id")["lab"].first()
    lab_rng = np.random.default_rng(SEED)
    lab_rows = []
    for chem in CHEMS:
        base = cross[(cross.chemistry == chem)].set_index("cell_id")
        cells = [c for c in base[base.method == "elastic_net"].index if c in within.index]
        labs = lab_of.loc[cells].to_numpy()
        names = sorted(set(labs))
        draws = [lab_rng.choice(names, size=len(names)) for _ in range(N_BOOT)]
        for scen, p in SCENARIOS.items():
            p2 = CostParams(tau=500.0, c_fail=p.c_fail, c_waste=p.c_waste)
            yt = base[base.method == "elastic_net"].loc[cells, "y_true"].to_numpy()
            yp_w = within.loc[cells, "y_pred"].to_numpy()
            for method in ("elastic_net", "erm_mlp", "irm"):
                yp_c = base[base.method == method].loc[cells, "y_pred"].to_numpy()
                d = cell_costs(yt, yp_c, p2) - cell_costs(yt, yp_w, p2)
                for lab in names:
                    m = labs == lab
                    lab_rows.append({"analysis": "by_lab", "chemistry": chem, "lab": lab, "scenario": scen,
                                     "method": method, "value_per_kwh": round(float(d[m].mean()), 4),
                                     "ci_lo": "", "ci_hi": "", "n_cells": int(m.sum())})
                bs = [float(np.concatenate([d[labs == lab] for lab in pick]).mean()) for pick in draws]
                lo, hi = ci(bs)
                lab_rows.append({"analysis": "lab_bootstrap", "chemistry": chem, "lab": f"{len(names)} labs",
                                 "scenario": scen, "method": method, "value_per_kwh": round(float(d.mean()), 4),
                                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "n_cells": len(cells)})
    lab_df = pd.DataFrame(lab_rows)
    lab_df.to_csv(REPO / "results" / "decision_robustness_labs.csv", index=False, lineterminator="\n")
    print(lab_df.to_string(index=False))
    print("wrote results/decision_robustness_labs.csv")


if __name__ == "__main__":
    main()
