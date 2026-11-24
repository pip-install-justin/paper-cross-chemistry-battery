"""Regenerate the LOCO and feature-transfer figures and the summary LaTeX tables from results/.

Publication style: colorblind-safe Okabe-Ito palette, one axis per panel, recessive grid,
direct labels, text in ink (never the series colour). Figures are written to paper/figures/.

Each figure or table is skipped when its input file is missing.

Usage: python scripts/make_figures.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
FIGDIR = REPO / "paper" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colourblind-safe palette (print standard), assigned in fixed order.
OKABE = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
INK = "#222222"
MUTED = "#888888"
GRID = "#DDDDDD"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "font.family": "serif",
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})

# method display + role (baseline vs DG vs bound)
METHOD_ROLE = {
    "dummy": "baseline", "elastic_net": "baseline", "naive_transfer": "baseline",
    "erm_mlp": "erm", "dann": "dg", "coral": "dg", "irm": "dg", "vrex": "dg",
    "groupdro": "dg", "mixstyle": "dg", "oracle": "bound",
}
METHOD_LABEL = {
    "dummy": "Constant", "elastic_net": "Elastic net", "naive_transfer": "Naive transfer",
    "erm_mlp": "ERM (MLP)", "dann": "DANN", "coral": "Deep CORAL", "irm": "IRM",
    "vrex": "V-REx", "groupdro": "GroupDRO", "mixstyle": "MixStyle", "oracle": "Oracle (target)",
}
ROLE_COLOR = {"baseline": MUTED, "erm": OKABE["black"], "dg": OKABE["blue"], "bound": OKABE["green"]}


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _loco_by_method_fold(rows):
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["held_out"]][r["method"]].append(float(r["mape"]))
    return agg


def _loco_metric_by_method_fold(rows, metric):
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["held_out"]][r["method"]].append(float(r[metric]))
    return agg


def fig_loco_bars() -> None:
    rows = _read_csv(RESULTS / "loco_results.csv")
    if not rows:
        return
    agg = _loco_by_method_fold(rows)
    folds = [f for f in ("LFP", "NMC", "NCA") if f in agg]
    methods = [m for m in METHOD_LABEL if any(m in agg[f] for f in folds)]

    fig, axes = plt.subplots(1, len(folds), figsize=(2.6 * len(folds), 3.4), sharex=False)
    if len(folds) == 1:
        axes = [axes]
    for ax, fold in zip(axes, folds):
        means = {m: float(np.mean(agg[fold][m])) for m in methods if m in agg[fold]}
        stds = {m: float(np.std(agg[fold][m])) for m in methods if m in agg[fold]}
        order = sorted(means, key=means.get, reverse=True)  # worst at top
        y = np.arange(len(order))
        colors = [ROLE_COLOR[METHOD_ROLE.get(m, "dg")] for m in order]
        ax.barh(y, [means[m] for m in order], height=0.7, color=colors,
                xerr=[stds[m] for m in order], error_kw=dict(ecolor=MUTED, lw=0.8, capsize=2))
        ax.set_yticks(y); ax.set_yticklabels([METHOD_LABEL[m] for m in order], fontsize=7)
        # ERM reference line
        if "erm_mlp" in means:
            ax.axvline(means["erm_mlp"], color=OKABE["black"], lw=0.8, ls="--", alpha=0.7, zorder=1)
        xmax = max(means[m] + stds.get(m, 0) for m in order)
        for i, m in enumerate(order):
            ax.text(means[m] + stds.get(m, 0) + 0.03 * xmax, i, f"{means[m]:.0f}",
                    va="center", fontsize=6.5, color=INK, zorder=3,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
        ax.set_xlim(0, xmax * 1.2)
        ax.set_title(f"held-out: {fold}", fontsize=9, loc="left")
        ax.set_xlabel("MAPE (%)")
        ax.grid(axis="y", visible=False)
    # role legend so identity is never colour-alone; placed below the panels so it cannot collide
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=ROLE_COLOR["baseline"], label="baseline"),
               Patch(facecolor=ROLE_COLOR["erm"], label="ERM"),
               Patch(facecolor=ROLE_COLOR["dg"], label="domain generalization"),
               Line2D([], [], color=OKABE["black"], lw=0.8, ls="--", label="ERM reference")]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGDIR / "loco_bars.pdf")
    plt.close(fig)
    print("wrote loco_bars.pdf")


def table_loco_latex() -> None:
    rows = _read_csv(RESULTS / "loco_results.csv")
    if not rows:
        return
    agg = _loco_by_method_fold(rows)
    folds = [f for f in ("LFP", "NMC", "NCA") if f in agg]
    methods = [m for m in METHOD_LABEL if any(m in agg[f] for f in folds)]

    lines = [r"\begin{tabular}{l" + "c" * (len(folds) + 1) + "}", r"\toprule",
             "Method & " + " & ".join(folds) + " & Avg \\\\", r"\midrule"]
    for m in methods:
        cells = []
        vals = []
        for f in folds:
            if m in agg[f]:
                mu, sd = np.mean(agg[f][m]), np.std(agg[f][m])
                cells.append(f"{mu:.1f}$\\pm${sd:.1f}")
                vals.append(mu)
            else:
                cells.append("--")
        avg = np.mean(vals) if vals else float("nan")
        lines.append(f"{METHOD_LABEL[m]} & " + " & ".join(cells) + f" & {avg:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "loco_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/loco_table.tex")


def fig_feature_transfer_by_group() -> None:
    """Per-(chemistry, lab) correlation of each feature with log-life. Shows the same
    feature is strong in one dataset, absent/reversed in another."""
    rows = _read_csv(RESULTS / "feature_transfer_by_group.csv")
    if not rows:
        return
    groups = [k for k in rows[0].keys() if k != "feature"]
    # annotate each column with its cell count (from corpus_summary) so small-n groups are
    # visible and not over-interpreted.
    counts = {f"{r['chemistry']}/{r['lab']}": int(r["n_cells"])
              for r in _read_csv(RESULTS / "corpus_summary.csv")}
    lab_name = {"ISU": "ISU-ILCC", "MICH": "Michigan", "TJU": "Tongji"}
    group_labels = [f"{g.split('/')[0]}\n{lab_name.get(g.split('/')[1], g.split('/')[1])}\n(n={counts[g]})"
                    if g in counts else g for g in groups]
    feats = [r["feature"] for r in rows]
    nice = {"dq_log_var": r"$\Delta Q$ log variance", "dq_log_min": r"$\Delta Q$ log $|$min$|$",
            "dq_log_mean": r"$\Delta Q$ log $|$mean$|$", "dq_skew": r"$\Delta Q$ skewness",
            "dq_kurt": r"$\Delta Q$ kurtosis", "fade_slope": "fade slope", "fade_intercept": "fade intercept",
            "qd_cycle2": "capacity, cycle 2", "qd_max_minus_c2": "max minus cycle-2 capacity",
            "qd_var_2_100": "capacity variance, cycles 2–100"}
    M = np.array([[float(r[g]) if r[g] not in ("", "nan") else np.nan for g in groups]
                  for r in rows])

    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("corr", [OKABE["vermillion"], "#EDEDED", OKABE["blue"]])
    cmap.set_bad("#FFFFFF")
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

    fig, ax = plt.subplots(figsize=(0.6 * len(groups) + 1.9, 0.42 * len(feats) + 1.6))
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(group_labels, rotation=0, ha="center", fontsize=7.5)
    ax.set_yticks(range(len(feats))); ax.set_yticklabels([nice.get(f, f) for f in feats], fontsize=8)
    for i in range(len(feats)):
        for j in range(len(groups)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j]) > 0.55 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Pearson r", fontsize=8.5); cbar.ax.tick_params(labelsize=8)
    ax.grid(False)
    fig.savefig(FIGDIR / "feature_transfer_by_group.pdf")
    plt.close(fig)
    print("wrote feature_transfer_by_group.pdf")


def table_error_metrics_latex() -> None:
    """Per-method mean MAPE / RMSE / MAE, averaged over seeds within each fold then over folds
    (equal weight per chemistry fold), so method rankings can be compared across metrics."""
    rows = _read_csv(RESULTS / "loco_results.csv")
    if not rows:
        return
    metrics = ("mape", "rmse", "mae")
    aggs = {m: _loco_metric_by_method_fold(rows, m) for m in metrics}
    folds = [f for f in ("LFP", "NMC", "NCA") if f in aggs["mape"]]
    methods = [m for m in METHOD_LABEL if any(m in aggs["mape"][f] for f in folds)]

    def fold_avg(method, metric):
        fmeans = [float(np.mean(aggs[metric][f][method])) for f in folds
                  if method in aggs[metric][f]]
        return float(np.mean(fmeans)) if fmeans else float("nan")

    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Method & MAPE (\%) & RMSE (cycles) & MAE (cycles) \\", r"\midrule"]
    for m in methods:
        lines.append(f"{METHOD_LABEL[m]} & {fold_avg(m,'mape'):.1f} & {fold_avg(m,'rmse'):.0f} & "
                     f"{fold_avg(m,'mae'):.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "error_metrics_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/error_metrics_table.tex")


def table_exclusions_latex() -> None:
    """Per-dataset exclusion funnel (from scripts/run_exclusions.py) -> LaTeX table."""
    rows = _read_csv(RESULTS / "corpus_exclusions.csv")
    if not rows:
        return

    def gi(r, k):
        try:
            return int(r.get(k, 0) or 0)
        except ValueError:
            return 0

    cols = ("n_loaded", "dropped_blend", "dropped_partial", "dropped_censored", "dropped_short",
            "dropped_eol_in_window", "dropped_curves", "dropped_features", "n_admitted")
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"Dataset & Loaded & Blended & Partial DoD & Censored & $<$100 cyc & EOL $\le$100 & No Q(V) "
             r"& Bad feat. & Admitted \\",
             r"\midrule"]
    tot = {k: 0 for k in cols}
    for r in rows:
        for k in cols:
            tot[k] += gi(r, k)
        lines.append(" & ".join([r["lab"]] + [str(gi(r, k)) for k in cols]) + r" \\")
    lines += [r"\midrule",
              " & ".join(["Total"] + [str(tot[k]) for k in cols]) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "exclusions_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/exclusions_table.tex")


def table_level_latex() -> None:
    """Level versus ranking per feature set and model (from scripts/run_metric_decomposition.py)."""
    rows = _read_csv(RESULTS / "metric_decomposition.csv")
    if not rows:
        return
    avg = {(r["feature_set"], r["method"]): r for r in rows if r["held_out"] == "AVG"}
    # level miss: typical factor by which a fold's median prediction misses the held-out chemistry's
    # median life, 10^(mean over folds of |log10 median ratio|); a plain average of fold ratios cancels
    import math
    miss = {}
    for key in avg:
        rs = [float(r["median_ratio"]) for r in rows if (r["feature_set"], r["method"]) == key
              and r["held_out"] != "AVG"]
        miss[key] = 10 ** (sum(abs(math.log10(x)) for x in rs) / len(rs)) if rs else float("nan")
    fs_label = {"base": r"$\Delta Q$", "ica": "ICA", "baseica": r"$\Delta Q$+ICA", "reference": "--"}
    name = {"dummy": "Constant (source)", "elastic_net": "Elastic net", "naive_transfer": "Naive transfer",
            "erm_mlp": "ERM", "irm": "IRM", "groupdro": "GroupDRO", "dann": "DANN",
            "target_median_oracle": "Target-median constant"}
    order = [("base", m) for m in ("dummy", "elastic_net", "naive_transfer", "erm_mlp", "irm", "groupdro")]
    order += [("ica", m) for m in ("elastic_net", "erm_mlp", "irm", "groupdro")]
    order += [("baseica", m) for m in ("elastic_net", "erm_mlp")]
    order += [("reference", "target_median_oracle")]

    def f(r, k, fmt):
        try:
            v = float(r[k])
        except (KeyError, ValueError):
            return "--"
        return "--" if v != v else fmt.format(v)

    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r" & & & & & & \multicolumn{2}{c}{Level-corrected} \\", r"\cmidrule(lr){7-8}",
             r"Features & Model & MAPE & Sym.\ err. & Level miss & Rank & MAPE & Sym.\ err. \\", r"\midrule"]
    prev = None
    for key in order:
        r = avg.get(key)
        if r is None:
            continue
        if prev is not None and key[0] != prev:
            lines.append(r"\midrule")
        prev = key[0]
        lines.append(f"{fs_label[key[0]]} & {name.get(key[1], key[1])} & {f(r, 'mape', '{:.1f}')} & "
                     f"{f(r, 'sym_log_err', '{:.3f}')} & {miss[key]:.2f}$\\times$ & "
                     f"{f(r, 'within_lab_spearman', '{:+.2f}')} & {f(r, 'mape_level_corrected', '{:.1f}')} & "
                     f"{f(r, 'sym_log_err_level_corrected', '{:.3f}')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "level_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/level_table.tex")


def table_ica_latex() -> None:
    """Incremental-capacity vs Delta-Q: per-method leave-one-chemistry-out MAPE for each feature
    set (from run_ica_zoo.py)."""
    rows = _read_csv(RESULTS / "ica_zoo.csv")
    if not rows:
        return
    d = defaultdict(dict)
    for r in rows:
        d[r["method"]][r["feature_set"]] = float(r["avg_mape"])
    sets = ["base", "ica", "baseica"]
    setlabel = {"base": r"$\Delta Q$ (10)", "ica": "ICA (7)", "baseica": r"$\Delta Q$+ICA (17)"}
    order = ["dummy", "elastic_net", "naive_transfer", "erm_mlp", "dann", "coral", "irm",
             "vrex", "groupdro", "mixstyle"]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             "Method & " + " & ".join(setlabel[s] for s in sets) + r" \\", r"\midrule"]
    for m in order:
        if m not in d:
            continue
        lines.append(f"{METHOD_LABEL.get(m, m)} & "
                     + " & ".join(f"{d[m].get(s, float('nan')):.1f}" for s in sets) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "ica_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/ica_table.tex")


def main() -> None:
    fig_loco_bars()
    fig_feature_transfer_by_group()
    table_loco_latex()
    table_error_metrics_latex()
    table_exclusions_latex()
    table_ica_latex()
    table_level_latex()
    print("figures ->", FIGDIR)


if __name__ == "__main__":
    main()
