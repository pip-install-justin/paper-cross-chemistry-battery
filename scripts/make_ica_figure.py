"""Figure of the incremental-capacity (ICA) result (paper/figures/ica_result.pdf).

  (a) per-chemistry leave-one-chemistry-out MAPE, Delta-Q features vs ICA features;
  (b, c) predicted vs true cycle life on the held-out NCA cells under each representation, coloured by
      test temperature and shaped by laboratory, so the within-condition and between-condition
      orderings (scripts/run_nca_condition.py) can be seen directly.

Usage: python scripts/make_ica_figure.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.eval.metrics import evaluate  # noqa: E402
from xchem.features.ica import ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")
TEMP_COLOR = {"15": "#56B4E9", "25": "#009E73", "35": "#E69F00", "45": "#D55E00"}
LAB_MARKER = {"TJU": "o", "SNL": "s"}


def build():
    cfg = FeatureConfig()
    Xb, Xi, y, chem, lab, ids = [], [], [], [], [], []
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
        lab.append(c.lab); ids.append(c.cell_id)
    as_str = lambda v: np.array(v, dtype=object).astype(str)  # noqa: E731
    return np.array(Xb), np.array(Xi), np.array(y, float), as_str(chem), as_str(lab), as_str(ids)


def loco_pred(X, y, chem, held):
    te = chem == held; tr = ~te
    lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
    return np.clip(ElasticNetLife(seed=0).fit(X[tr], y[tr]).predict(X[te]), lo, hi)


def temperature(cell_id: str) -> str:
    m = re.search(r"CY(\d+)-", cell_id) or re.search(r"_(\d+)C_", cell_id)
    return m.group(1) if m else "?"


def within_rho(pred, true, cond):
    keep = np.array([np.sum(cond == k) >= 3 for k in cond])
    idx = np.where(keep)[0]
    dm = lambda v: np.array([v[j] - v[keep & (cond == cond[j])].mean() for j in idx])  # noqa: E731
    return float(spearmanr(dm(pred), dm(true)).statistic)


def main():
    Xb, Xi, y, chem, lab, ids = build()
    mape = {}
    for name, X in (("dq", Xb), ("ica", Xi)):
        for held in CHEMS:
            te = chem == held
            mape[(name, held)] = float(evaluate(y[te], loco_pred(X, y, chem, held))["mape"])
    nca = chem == "NCA"
    yt, labn = y[nca], lab[nca]
    temp = np.array([temperature(i) for i in ids[nca]])
    cond = np.array([f"{a}_{b}" for a, b in zip(labn, temp)])
    preds = {"dq": loco_pred(Xb, y, chem, "NCA"), "ica": loco_pred(Xi, y, chem, "NCA")}
    stats = {k: (float(spearmanr(v, yt).statistic), within_rho(v, yt, cond)) for k, v in preds.items()}
    for k, (r, w) in stats.items():
        print(f"NCA {k}: pooled rho {r:+.2f}, within-condition rho {w:+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    plt.rcParams.update({"font.size": 10, "font.family": "serif", "savefig.dpi": 300,
                         "savefig.bbox": "tight"})
    GREY, BLUE = "#888888", "#0072B2"

    def clean_log_ticks(a, ticks=(200, 300, 400, 600, 1000)):
        for axis in (a.xaxis, a.yaxis):
            axis.set_major_locator(FixedLocator(list(ticks)))
            axis.set_minor_locator(NullLocator())
            fmt = ScalarFormatter(); fmt.set_scientific(False)
            axis.set_major_formatter(fmt)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.6, 3.4))
    x = np.arange(len(CHEMS)); w = 0.38
    ax1.bar(x - w / 2, [mape[("dq", c)] for c in CHEMS], w, label=r"$\Delta Q(V)$", color=GREY)
    ax1.bar(x + w / 2, [mape[("ica", c)] for c in CHEMS], w, label="incremental capacity", color=BLUE)
    ax1.set_xticks(x); ax1.set_xticklabels(CHEMS)
    ax1.set_ylabel("leave-one-chemistry-out MAPE (%)")
    ax1.set_title("(a) per held-out chemistry", loc="left", fontsize=10)
    top = max(mape.values())
    ax1.set_ylim(0, top * 1.32)  # headroom so the legend clears the tallest bar
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    allp = np.concatenate([yt, preds["dq"], preds["ica"]])
    lims = [0.8 * float(allp.min()), 1.45 * float(allp.max())]
    for ax, key, title in ((ax2, "dq", r"(b) NCA, $\Delta Q(V)$ features"),
                           (ax3, "ica", "(c) NCA, incremental-capacity features")):
        ax.plot(lims, lims, color="#444", lw=0.8, ls="--", zorder=0)
        for L, mk in LAB_MARKER.items():
            for T, col in TEMP_COLOR.items():
                m = (labn == L) & (temp == T)
                if m.any():
                    ax.scatter(yt[m], preds[key][m], s=20, marker=mk, color=col, edgecolor="white",
                               linewidth=0.3)
        r, wr = stats[key]
        ax.text(0.03, 0.97, f"pooled $\\rho={r:+.2f}$\nwithin-condition $\\rho={wr:+.2f}$",
                transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.55, pad=1.5))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
        clean_log_ticks(ax)
        ax.xaxis.set_major_locator(FixedLocator([200, 400, 1000]))  # fewer x ticks so labels do not collide
        ax.set_xlabel("true NCA cycle life"); ax.set_ylabel("predicted cycle life")
        ax.set_title(title, loc="left", fontsize=10)
    handles = [Line2D([], [], ls="", marker="o", color=c, label=f"{t} °C") for t, c in TEMP_COLOR.items()
               if np.any(temp == t)]
    handles += [Line2D([], [], ls="", marker=m, color="#555", mfc="none", label=L) for L, m in LAB_MARKER.items()]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.67, 0.0))  # below panels (b, c), clear of the data
    fig.tight_layout()
    fig.savefig(REPO / "paper" / "figures" / "ica_result.pdf")
    plt.close(fig)
    print("wrote paper/figures/ica_result.pdf")


if __name__ == "__main__":
    main()
