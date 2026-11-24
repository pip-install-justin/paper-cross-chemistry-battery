"""The decision cost of chemistry shift (post-hoc; no re-training).

Joins the leave-one-chemistry-out predictions (chemistry-BLIND model) with the within-chemistry
CV predictions (chemistry-MATCHED model) and prices the grading decision. Produces:
  * the COST OF CHEMISTRY SHIFT per chemistry = cross- minus within-chemistry grading regret;
  * the accuracy != cost reordering (method ranking by MAPE differs from ranking by $ cost);
  * a sensitivity sweep over (tau, c_fail/c_waste) testing whether the sign of the shift cost is stable;
  * an installation-scale $/MWh figure via the pack-availability model.
Runs both the low-value stationary and high-VOLL off-grid calibrations.

Writes results/decision_cost.csv, results/decision_cost.json, paper/figures/decision_cost.pdf.
Requires results/loco_predictions.csv (run_experiment.py) and results/within_chem_predictions.csv
(run_within_chem.py).
Usage: python scripts/run_decision_cost.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.econ.cost import (CostParams, SCENARIOS, cost_of_chemistry_shift,  # noqa: E402
                             pack_availability_cost_per_mwh, summary)

CHEMS = ["LFP", "NMC", "NCA"]


def load_predictions():
    loco = pd.read_csv(REPO / "results" / "loco_predictions.csv")
    # cross-chemistry prediction per (method, cell) = mean over seeds
    cross = (loco.groupby(["method", "cell_id", "chemistry"], as_index=False)
             .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean")))
    within = pd.read_csv(REPO / "results" / "within_chem_predictions.csv")
    return cross, within


def mape(yt, yp):
    return float(np.mean(np.abs(np.asarray(yt) - np.asarray(yp)) / np.asarray(yt)) * 100)


def main() -> None:
    cross, within = load_predictions()
    # elastic_net is the fair like-for-like comparator (same model class as within-chemistry CV)
    en_cross = cross[cross.method == "elastic_net"].set_index("cell_id")
    win = within.set_index("cell_id")
    common = en_cross.index.intersection(win.index)

    rows, shift_by_chem = [], {}
    for chem in CHEMS:
        cells = [c for c in common if en_cross.loc[c, "chemistry"] == chem]
        yt = en_cross.loc[cells, "y_true"].to_numpy()
        yp_cross = en_cross.loc[cells, "y_pred"].to_numpy()
        yp_within = win.loc[cells, "y_pred"].to_numpy()
        shift_by_chem[chem] = {}
        for name, p in SCENARIOS.items():
            s_cross = summary(yt, yp_cross, p)
            s_within = summary(yt, yp_within, p)
            shift = s_cross["mean_cost"] - s_within["mean_cost"]
            mwh = pack_availability_cost_per_mwh(s_cross["false_accept_rate"], p)
            shift_by_chem[chem][name] = shift
            rows.append({"chemistry": chem, "scenario": name, "n": len(cells),
                         "cross_cost_per_kwh": s_cross["mean_cost"],
                         "within_cost_per_kwh": s_within["mean_cost"],
                         "cost_of_chem_shift_per_kwh": shift,
                         "cross_false_accept": s_cross["false_accept_rate"],
                         "within_false_accept": s_within["false_accept_rate"],
                         "cross_misgrade": s_cross["misgrade_rate"],
                         "cross_cost_per_mwh_deployed": mwh,
                         # the shift decomposes exactly as c_fail * dFA + c_waste * dFR
                         "cross_false_reject": s_cross["false_reject_rate"],
                         "within_false_reject": s_within["false_reject_rate"],
                         "c_fail": p.c_fail, "c_waste": p.c_waste})
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "results" / "decision_cost.csv", index=False)

    # accuracy != cost: per cross-chemistry method, pooled MAPE vs mean $ cost (stationary)
    p = SCENARIOS["stationary"]
    acc_cost = []
    for m in sorted(cross.method.unique()):
        sub = cross[cross.method == m]
        acc_cost.append({"method": m, "mape": mape(sub.y_true, sub.y_pred),
                         "cost_per_kwh": summary(sub.y_true.to_numpy(), sub.y_pred.to_numpy(), p)["mean_cost"]})
    acc = pd.DataFrame(acc_cost)
    rank_mape = acc.mape.rank()
    rank_cost = acc.cost_per_kwh.rank()
    reorder_rho = float(rank_mape.corr(rank_cost, method="spearman"))

    # sensitivity sweep: sign of cost-of-chemistry-shift over a (tau, c_fail/c_waste) grid
    taus = [300, 400, 500, 600, 700, 800]
    ratios = [1.5, 2.0, 3.0, 4.0]
    sign_pos = {"stationary": 0, "offgrid": 0}
    for name in ("stationary", "offgrid"):
        base = SCENARIOS[name]
        for tau in taus:
            for r in ratios:
                p2 = CostParams(tau=float(tau), c_fail=base.c_waste * r, c_waste=base.c_waste)
                # aggregate shift across chemistries weighted by n
                num = den = 0.0
                for chem in CHEMS:
                    cells = [c for c in common if en_cross.loc[c, "chemistry"] == chem]
                    yt = en_cross.loc[cells, "y_true"].to_numpy()
                    s = cost_of_chemistry_shift(yt, en_cross.loc[cells, "y_pred"].to_numpy(),
                                                win.loc[cells, "y_pred"].to_numpy(), p2)
                    num += s * len(cells); den += len(cells)
                agg = num / den
                sign_pos[name] += int(agg > 0)
    frac_pos = {k: sign_pos[k] / (len(taus) * len(ratios)) for k in sign_pos}

    out = {"cost_of_chem_shift_per_kwh": {c: shift_by_chem[c] for c in CHEMS},
           "accuracy_neq_cost": {"reorder_spearman": reorder_rho,
                                 "methods": acc.to_dict("records")},
           "sensitivity_sign_positive_fraction": frac_pos}
    (REPO / "results" / "decision_cost.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # report
    print("COST OF CHEMISTRY SHIFT ($/kWh graded), cross- minus within-chemistry regret:")
    print(df[["chemistry", "scenario", "cross_cost_per_kwh", "within_cost_per_kwh",
              "cost_of_chem_shift_per_kwh", "cross_false_accept", "cross_cost_per_mwh_deployed"]]
          .to_string(index=False))
    print(f"\naccuracy != cost: Spearman(MAPE-rank, cost-rank) over methods = {reorder_rho:.3f} "
          f"(1.0 = identical ranking; < 1 => the two rankings differ)")
    print(acc.sort_values("cost_per_kwh").to_string(index=False))
    print(f"\nsensitivity: cost-of-chemistry-shift POSITIVE across the (tau x ratio) grid in "
          f"{frac_pos['stationary']*100:.0f}% (stationary) / {frac_pos['offgrid']*100:.0f}% (offgrid) of cells")

    # figure: (a) cost-of-chemistry-shift bars; (b) accuracy != cost scatter
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
    x = np.arange(len(CHEMS)); w = 0.38
    for i, name in enumerate(("stationary", "offgrid")):
        vals = [shift_by_chem[c][name] for c in CHEMS]
        ax1.bar(x + (i - 0.5) * w, vals, w, label={"offgrid": "off-grid"}.get(name, name))
    ax1.set_xticks(x); ax1.set_xticklabels(CHEMS)
    ax1.set_ylabel("cost of chemistry shift ($/kWh)")
    ax1.set_title("(a) extra grading cost, chemistry-blind vs -matched", loc="left", fontsize=9)
    ax1.axhline(0, color="#444", lw=0.8); ax1.legend(frameon=False, fontsize=8)
    ax2.scatter(acc.mape, acc.cost_per_kwh, s=24, color="#0072B2", edgecolor="white", linewidth=0.3)
    names = {"dummy": "constant", "elastic_net": "elastic net", "naive_transfer": "naive transfer",
             "erm_mlp": "ERM", "dann": "DANN", "coral": "Deep CORAL", "irm": "IRM", "vrex": "V-REx",
             "groupdro": "GroupDRO", "mixstyle": "MixStyle"}
    # greedy label placement in display space: try candidate offsets around each point and keep the
    # first whose (approximate) text box does not overlap a label already placed or another point
    ax2.set_xlim(acc.mape.min() - 6, acc.mape.max() + 12)
    ylo, yhi = acc.cost_per_kwh.min(), acc.cost_per_kwh.max()
    ax2.set_ylim(ylo - 0.12 * (yhi - ylo), yhi + 0.08 * (yhi - ylo))
    fig.canvas.draw()
    to_px = ax2.transData.transform
    pt_px = fig.dpi / 72.0
    boxes = [(*to_px((r.mape, r.cost_per_kwh)) - 3, *to_px((r.mape, r.cost_per_kwh)) + 3)
             for _, r in acc.iterrows()]
    boxes = [(b[0], b[1], b[2], b[3]) for b in boxes]
    cands = [(6, 3), (6, -11), (-6, 3), (-6, -11), (10, 14), (-10, 14), (10, -22), (-10, -22), (16, 26), (-16, -30)]
    pts = np.array([to_px((m, c)) for m, c in zip(acc.mape, acc.cost_per_kwh)])
    ax_box = ax2.get_window_extent()
    for _, r in acc.sort_values("mape").iterrows():
        label = names.get(r.method, r.method)
        x0, y0 = to_px((r.mape, r.cost_per_kwh))
        w, h = len(label) * 6.5 * 0.55 * pt_px, 6.5 * 1.2 * pt_px
        # put the label on the side away from the nearest other point, so leader lines never cross
        d = np.hypot(pts[:, 0] - x0, pts[:, 1] - y0); d[d < 1e-6] = np.inf
        nn = int(np.argmin(d))
        order = cands if pts[nn, 0] <= x0 else [c for c in cands if c[0] < 0] + [c for c in cands if c[0] > 0]
        for dx, dy in order:
            bx = x0 + dx * pt_px if dx > 0 else x0 + dx * pt_px - w
            by = y0 + dy * pt_px
            box = (bx, by, bx + w, by + h)
            inside = ax_box.x0 + 2 <= box[0] and box[2] <= ax_box.x1 - 2 and box[3] <= ax_box.y1 - 2
            if inside and not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in boxes):
                break
        boxes.append(box)
        ax2.annotate(label, (r.mape, r.cost_per_kwh), fontsize=6.5, xytext=(dx, dy),
                     textcoords="offset points", ha="left" if dx > 0 else "right", va="bottom",
                     arrowprops=dict(arrowstyle="-", lw=0.4, color="#888888", shrinkA=0, shrinkB=2))
    ax2.set_xlabel("cross-chemistry MAPE, pooled over held-out cells (%)"); ax2.set_ylabel("grading cost ($/kWh)")
    ax2.set_title(f"(b) error versus grading cost (rank $\\rho$ = {reorder_rho:.2f})", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(REPO / "paper" / "figures" / "decision_cost.pdf")
    plt.close(fig)
    print("\nwrote results/decision_cost.csv, decision_cost.json, paper/figures/decision_cost.pdf")


if __name__ == "__main__":
    main()
