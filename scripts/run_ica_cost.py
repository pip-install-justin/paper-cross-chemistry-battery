"""The decision-cost layer under the incremental-capacity representation.

The main decision-cost analysis (run_decision_cost.py) prices the chemistry-blind
(leave-one-chemistry-out) elastic net on the Delta-Q features against a chemistry-matched model.
This script asks how much of that cost of chemistry shift is recovered by grading on the
incremental-capacity features instead.

Everything is recomputed on one cell set so the comparison is exact (same cells, same elastic net,
same prediction clip, same cost scenarios); only the feature representation of the chemistry-blind
model changes:

  * blind_dq   : chemistry-blind LOCO elastic net on the 10 Delta-Q features
  * blind_ica  : chemistry-blind LOCO elastic net on the 7 ICA features
  * within_dq  : chemistry-matched within-chemistry 5-fold CV on Delta-Q

For each chemistry and economic scenario we report the mean grading cost (\\$/kWh) of each, the
cost of chemistry shift (blind minus within), and the recovered amount = cost(blind_dq) -
cost(blind_ica): the part of the chemistry-shift cost that the representation alone buys back.

Writes results/ica_cost.csv. Usage: python scripts/run_ica_cost.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.econ.cost import SCENARIOS, summary  # noqa: E402
from xchem.features.ica import ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")
SEED = 0


def build():
    cfg = FeatureConfig()
    Xb, Xi, y, chem, ids = [], [], [], [], []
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
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry); ids.append(c.cell_id)
    return (np.array(Xb), np.array(Xi), np.array(y, float),
            np.array(chem, dtype=object).astype(str), np.array(ids, dtype=object).astype(str))


def loco_preds(X, y, chem):
    """Chemistry-blind out-of-chemistry predictions for every cell (experiment-layer clip)."""
    pred = np.full(len(y), np.nan)
    for held in CHEMS:
        te = chem == held; tr = ~te
        if tr.sum() < 5 or te.sum() < 1:
            continue
        lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
        pred[te] = np.clip(ElasticNetLife(seed=SEED).fit(X[tr], y[tr]).predict(X[te]), lo, hi)
    return pred


def within_preds(X, y, chem):
    """Chemistry-matched within-chemistry 5-fold CV predictions for every cell."""
    pred = np.full(len(y), np.nan)
    for c in CHEMS:
        idx = np.flatnonzero(chem == c)
        if idx.size < 5:
            continue
        kf = KFold(n_splits=min(5, idx.size), shuffle=True, random_state=SEED)
        for tr, te in kf.split(idx):
            a, b = idx[tr], idx[te]
            lo, hi = 0.5 * float(y[a].min()), 2.0 * float(y[a].max())
            pred[b] = np.clip(ElasticNetLife(seed=SEED).fit(X[a], y[a]).predict(X[b]), lo, hi)
    return pred


def main():
    Xb, Xi, y, chem, ids = build()
    print(f"{len(y)} cells | dq {Xb.shape[1]} + ica {Xi.shape[1]} features\n")
    preds = {"blind_dq": loco_preds(Xb, y, chem), "blind_ica": loco_preds(Xi, y, chem),
             "within_dq": within_preds(Xb, y, chem)}

    rows = ["chemistry,scenario,blind_dq_cost,blind_ica_cost,within_dq_cost,"
            "shift_dq,shift_ica,recovered,recovered_frac,"
            "blind_dq_fa,blind_ica_fa"]
    out = {}
    for c in CHEMS:
        m = chem == c
        out[c] = {}
        for sname, p in SCENARIOS.items():
            s_bdq = summary(y[m], preds["blind_dq"][m], p)
            s_bica = summary(y[m], preds["blind_ica"][m], p)
            s_wdq = summary(y[m], preds["within_dq"][m], p)
            shift_dq = s_bdq["mean_cost"] - s_wdq["mean_cost"]
            shift_ica = s_bica["mean_cost"] - s_wdq["mean_cost"]
            recovered = s_bdq["mean_cost"] - s_bica["mean_cost"]
            rfrac = recovered / shift_dq if shift_dq > 1e-9 else float("nan")
            out[c][sname] = {"blind_dq": s_bdq["mean_cost"], "blind_ica": s_bica["mean_cost"],
                             "within_dq": s_wdq["mean_cost"], "shift_dq": shift_dq,
                             "shift_ica": shift_ica, "recovered": recovered, "recovered_frac": rfrac,
                             "blind_dq_fa": s_bdq["false_accept_rate"],
                             "blind_ica_fa": s_bica["false_accept_rate"]}
            rows.append(f"{c},{sname},{s_bdq['mean_cost']:.3f},{s_bica['mean_cost']:.3f},"
                        f"{s_wdq['mean_cost']:.3f},{shift_dq:.3f},{shift_ica:.3f},{recovered:.3f},"
                        f"{rfrac:.4f},{s_bdq['false_accept_rate']:.4f},{s_bica['false_accept_rate']:.4f}")
    (REPO / "results" / "ica_cost.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    print(f"{'chem':5s}{'scen':11s}{'blind_dq':>10s}{'blind_ica':>10s}{'within':>9s}"
          f"{'shift_dq':>10s}{'recovered':>11s}{'rec_frac':>9s}")
    for c in CHEMS:
        for sname in SCENARIOS:
            d = out[c][sname]
            print(f"{c:5s}{sname:11s}{d['blind_dq']:10.1f}{d['blind_ica']:10.1f}{d['within_dq']:9.1f}"
                  f"{d['shift_dq']:10.1f}{d['recovered']:11.1f}{d['recovered_frac']*100:8.0f}%")
    print("\nRECOVERED = cost(chemistry-blind Delta-Q) - cost(chemistry-blind ICA): the share of the "
          "chemistry-shift\ncost bought back by the representation alone. wrote results/ica_cost.csv")


if __name__ == "__main__":
    main()
