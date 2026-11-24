"""Quantities the paper derives from other result files (differences, shares, counts and ranges).

Every value here is arithmetic on files written by earlier pipeline steps; nothing is refitted.
Each row gives the quantity, its value, its rounded form, and the file it is computed from:
  * the elastic-net gain of the incremental-capacity features after level correction, and under
    initial-capacity normalization;
  * the share of the leave-one-chemistry-out gain that comes from ISU-ILCC;
  * how many chemistry-laboratory groups improve or worsen in within-laboratory ranking;
  * the gap between ERM and the elastic net on the incremental-capacity features;
  * the size of the life >= 200 cohort and the gap range across the protocol variants;
  * the over-prediction factors of the large laboratory/chemistry transfer errors;
  * the half-widths of the fold-level 90% intervals against ERM;
  * the false-accept and false-reject differences behind the NMC cost of chemistry shift;
  * the Tongji NCA temperature contrast (life and Delta-Q log-variance at 25 C and 45 C);
  * source-validated DG tuning against ERM (pair-level Wilcoxon and fold-level interval);
  * how many HUST predictions sit at the upper clip when LFP is held out;
  * the right-censored share per laboratory;
  * the MATR cells the 80%-of-initial rule cannot label, and the HUST label ratio to BatteryLife.

Writes results/derived_numbers.csv. Usage: python scripts/derived_numbers.py
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

MLP_METHODS = ("erm_mlp", "dann", "coral", "irm", "vrex", "groupdro", "mixstyle")
RANK_UNCHANGED = 0.05   # a within-laboratory Spearman change smaller than this counts as unchanged
LIFE_MIN = 200          # the life >= 200 cohort of the protocol checks
LARGE_ERROR = 100.0     # MAPE (%) above which a control contrast counts as a large transfer error


def rows(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"missing results/{name}; run scripts/run_all.py first")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(table: list[dict], **match) -> dict:
    hits = [r for r in table if all(r[k] == v for k, v in match.items())]
    if len(hits) != 1:
        raise SystemExit(f"expected one row matching {match}, found {len(hits)}")
    return hits[0]


def main() -> None:
    out: list[tuple[str, float, str, str]] = []

    md = rows("metric_decomposition.csv")
    lc = {fs: float(pick(md, feature_set=fs, method="elastic_net", held_out="AVG")["mape_level_corrected"])
          for fs in ("base", "ica")}
    gain_lc = lc["base"] - lc["ica"]
    out.append(("ica_gain_after_level_correction_points", gain_lc, f"{gain_lc:.1f}", "metric_decomposition.csv"))

    # How much removing each fold's level bias lowers the error of the Delta-Q neural models (percent of
    # the uncorrected symmetric error and MAPE).
    for metric, col in (("symmetric_error", "sym_log_err"), ("mape", "mape")):
        drops = []
        for m in MLP_METHODS:
            r = pick(md, feature_set="base", method=m, held_out="AVG")
            raw, corrected = float(r[col]), float(r[f"{col}_level_corrected"] if col != "mape" else r["mape_level_corrected"])
            drops.append(100 * (raw - corrected) / raw)
        out.append((f"level_correction_drop_pct_min[{metric}, dq mlp methods]", min(drops), f"{min(drops):.0f}%",
                    "metric_decomposition.csv"))
        out.append((f"level_correction_drop_pct_max[{metric}, dq mlp methods]", max(drops), f"{max(drops):.0f}%",
                    "metric_decomposition.csv"))

    pc = rows("protocol_checks.csv")
    gaps = {}
    for variant in ("nominal_kfold", "nominal_env_grouped_cv", "nominal_life200", "initial_kfold"):
        dq = float(pick(pc, variant=variant, feature_set="dq", held_out="AVG")["mape"])
        ica = float(pick(pc, variant=variant, feature_set="ica", held_out="AVG")["mape"])
        gaps[variant] = dq - ica
        out.append((f"ica_gain_points[{variant}]", dq - ica, f"{dq - ica:.1f}", "protocol_checks.csv"))
    lo, hi = min(gaps.values()), max(gaps.values())
    out.append(("ica_gain_min_over_protocol_variants_points", lo, f"{lo:.0f}", "protocol_checks.csv"))
    out.append(("ica_gain_max_over_protocol_variants_points", hi, f"{hi:.0f}", "protocol_checks.csv"))

    # Each fold's MAPE is a cell average, so a laboratory's share of the fold-level gain is its
    # cell-weighted gain; summed over the three folds this is three times the mean gain.
    fb = rows("fold_breakdown.csv")
    n_fold = defaultdict(int)
    for r in fb:
        n_fold[r["held_chem"]] += int(r["n"])
    contrib = {(r["held_chem"], r["lab"]): int(r["n"]) / n_fold[r["held_chem"]] * float(r["ica_gain"]) for r in fb}
    share = contrib[("NMC", "ISU")] / sum(contrib.values())
    out.append(("isu_share_of_loco_ica_gain_pct", 100 * share, f"{100 * share:.0f}%", "fold_breakdown.csv"))

    ibr = rows("ica_bias_rank.csv")
    rho = {(r["feature_set"], r["held_out"], r["group"]): float(r["within_spearman"])
           for r in ibr if r["group"] != "ALL" and r["feature_set"] in ("dq", "ica")}
    deltas = [rho[("ica", h, g)] - rho[("dq", h, g)] for (fs, h, g) in rho if fs == "dq"]
    improved = sum(d >= RANK_UNCHANGED for d in deltas)
    worsened = sum(d <= -RANK_UNCHANGED for d in deltas)
    out.append(("groups_ranking_improved", improved, str(improved), "ica_bias_rank.csv"))
    out.append(("groups_ranking_worsened", worsened, str(worsened), "ica_bias_rank.csv"))
    out.append(("groups_ranking_unchanged", len(deltas) - improved - worsened,
                str(len(deltas) - improved - worsened), "ica_bias_rank.csv"))

    zoo = rows("ica_zoo.csv")
    erm_gap = float(pick(zoo, feature_set="ica", method="erm_mlp")["avg_mape"]) - \
        float(pick(zoo, feature_set="ica", method="elastic_net")["avg_mape"])
    out.append(("erm_minus_elastic_net_on_ica_features_points", erm_gap, f"{erm_gap:.0f}", "ica_zoo.csv"))

    life = {}
    for r in rows("loco_predictions.csv"):
        life[r["cell_id"]] = float(r["y_true"])
    n200 = sum(v >= LIFE_MIN for v in life.values())
    out.append(("cells_with_life_ge_200", n200, str(n200), "loco_predictions.csv"))

    dc = rows("decomposition_controls.csv")
    ratios = [float(r["median_ratio"]) for r in dc if float(r["mape"]) > LARGE_ERROR]
    out.append(("overprediction_factor_min[mape>100]", min(ratios), f"{min(ratios):.1f}",
                "decomposition_controls.csv"))
    out.append(("overprediction_factor_max[mape>100]", max(ratios), f"{max(ratios):.1f}",
                "decomposition_controls.csv"))

    eq = [r for r in rows("equivalence.csv") if r["family"] == "feature"]
    half = [(float(r["fold_ci90_hi"]) - float(r["fold_ci90_lo"])) / 2 for r in eq]
    out.append(("fold_ci90_halfwidth_min_points", min(half), f"{min(half):.1f}", "equivalence.csv"))
    out.append(("fold_ci90_halfwidth_max_points", max(half), f"{max(half):.1f}", "equivalence.csv"))

    cost = pick(rows("decision_cost.csv"), chemistry="NMC", scenario="stationary")
    dfa = float(cost["cross_false_accept"]) - float(cost["within_false_accept"])
    dfr = float(cost["cross_false_reject"]) - float(cost["within_false_reject"])
    identity = float(cost["c_fail"]) * dfa + float(cost["c_waste"]) * dfr
    out.append(("nmc_delta_false_accept_pp", 100 * dfa, f"+{100 * dfa:.0f}", "decision_cost.csv"))
    out.append(("nmc_delta_false_reject_pp", 100 * dfr, f"+{100 * dfr:.0f}", "decision_cost.csv"))
    out.append(("nmc_cost_identity_check_per_kwh", identity - float(cost["cost_of_chem_shift_per_kwh"]),
                "0", "decision_cost.csv"))

    # Source-validated DG tuning against ERM: the pair-level Wilcoxon test of Table 2 over the fifteen
    # (fold, seed) pairs, and the fold-level mean difference with its 90% t-interval (folds as units).
    erm = {(r["held_out"], int(r["seed"])): float(r["mape"])
           for r in rows("loco_results.csv") if r["method"] == "erm_mlp"}
    sweep = {(r["method"], r["held_out"], float(r["penalty_weight"])): [float(x) for x in r["seeds"].split("|")]
             for r in rows("hp_sensitivity.csv")}
    tuned = rows("hp_sensitivity_summary.csv")
    for s in tuned:
        m = s["method"]
        chosen = dict(kv.split("=") for kv in s["source_selected_weight_per_fold"].split(";"))
        pairs, fold_means = [], []
        for fold, weight in chosen.items():
            diffs = [v - erm[(fold, seed)] for seed, v in enumerate(sweep[(m, fold, float(weight))])]
            pairs += diffs
            fold_means.append(float(np.mean(diffs)))
        p = float(wilcoxon(pairs).pvalue)
        mean = float(np.mean(fold_means))
        half = float(student_t.ppf(0.95, len(fold_means) - 1)) * float(np.std(fold_means, ddof=1)) / np.sqrt(len(fold_means))
        src = "hp_sensitivity.csv, loco_results.csv"
        out.append((f"source_tuned_minus_erm_pair_median_points[{m}]", float(np.median(pairs)),
                    f"{np.median(pairs):.1f}", src))
        out.append((f"source_tuned_vs_erm_pair_wilcoxon_p[{m}]", p, f"{p:.3f}", src))
        out.append((f"source_tuned_vs_erm_pair_p_bonferroni[{m}]", min(1.0, p * len(tuned)),
                    f"{min(1.0, p * len(tuned)):.2f}", src))
        out.append((f"source_tuned_minus_erm_fold_ci90_lo[{m}]", mean - half, f"{mean - half:.1f}", src))
        out.append((f"source_tuned_minus_erm_fold_ci90_hi[{m}]", mean + half, f"{mean + half:.1f}", src))

    # Predictions at the upper clip on the LFP fold: HUST cells per (method, seed) for the MLP methods.
    clipped = defaultdict(int)
    for r in rows("loco_predictions.csv"):
        if r["held_out"] == "LFP" and r["lab"] == "HUST" and r["method"] in MLP_METHODS and r["was_clipped"] == "1":
            clipped[(r["method"], r["seed"])] += 1
    erm_counts = [v for (m, _), v in clipped.items() if m == "erm_mlp"]
    out.append(("hust_cells_at_clip_lfp_fold_min[mlp methods]", min(clipped.values()), str(min(clipped.values())),
                "loco_predictions.csv"))
    out.append(("hust_cells_at_clip_lfp_fold_max[mlp methods]", max(clipped.values()), str(max(clipped.values())),
                "loco_predictions.csv"))
    out.append(("hust_cells_at_clip_lfp_fold_min[erm_mlp]", min(erm_counts), str(min(erm_counts)), "loco_predictions.csv"))
    out.append(("hust_cells_at_clip_lfp_fold_max[erm_mlp]", max(erm_counts), str(max(erm_counts)), "loco_predictions.csv"))

    # Right-censoring: cells that never reach end of life, out of the cells left after the scope,
    # blend and partial-depth exclusions.
    for r in rows("corpus_exclusions.csv"):
        cens = int(r["dropped_censored"])
        if cens == 0:
            continue
        base = int(r["n_loaded"]) - int(r["dropped_blend"]) - int(r["dropped_scope"]) - int(r["dropped_partial"])
        out.append((f"censored_cells[{r['lab']}]", cens, f"{cens} of {base}", "corpus_exclusions.csv"))
        out.append((f"censored_share_pct[{r['lab']}]", 100 * cens / base, f"{100 * cens / base:.0f}%",
                    "corpus_exclusions.csv"))

    # MATR cells whose recorded data end before 80% of their own initial capacity: the benchmark keeps
    # Severson's published lives for them; relabelling every cell by the 80%-of-initial rule drops them.
    n_lfp = sum(int(r["n_cells"]) for r in rows("corpus_summary.csv") if r["chemistry"] == "LFP")
    relabel = pick(rows("eol_sensitivity.csv"), rule="80%-initial", held_out="LFP")
    out.append(("matr_cells_unlabelled_by_80pct_initial_rule", n_lfp - int(relabel["n_test"]),
                str(n_lfp - int(relabel["n_test"])), "corpus_summary.csv, eol_sensitivity.csv"))

    # HUST lives under the benchmark's rule relative to the labels shipped with BatteryLife.
    hust = [float(r["computed_life"]) / float(r["reference_life"])
            for r in rows("label_parity.csv") if r["lab"] == "HUST"]
    out.append(("hust_life_ratio_benchmark_over_batterylife_median", float(np.median(hust)),
                f"{np.median(hust):.2f}", "label_parity.csv"))

    groups = rows("nca_condition_groups.csv")
    d = np.load(RESULTS / "corpus_features.npz", allow_pickle=True)
    names = [str(n) for n in d["feature_names"]]
    logvar = d["X"][:, names.index("dq_log_var")]
    ids, chem, lab = d["cell_ids"].astype(str), d["chemistry"].astype(str), d["lab"].astype(str)
    for temp in ("25", "45"):
        tag = f"TJU_{temp}C"
        sel = np.array([c == "NCA" and lb == "TJU" and bool(re.search(rf"CY{temp}-", i))
                        for i, c, lb in zip(ids, chem, lab)])
        mean_life = float(pick(groups, condition=tag)["mean_life"])
        out.append((f"tongji_nca_mean_life[{temp}C]", mean_life, f"{mean_life:.0f}", "nca_condition_groups.csv"))
        out.append((f"tongji_nca_mean_dq_log_var[{temp}C]", float(logvar[sel].mean()),
                    f"{logvar[sel].mean():.3f}", "corpus_features.npz"))

    with (RESULTS / "derived_numbers.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "value", "rounded", "source"])
        for q, v, s, src in out:
            w.writerow([q, f"{v:.4f}", s, src])
    for q, v, s, src in out:
        print(f"  {q:48s} {v:10.4f}  {s:>10s}  {src}")
    print("\nwrote results/derived_numbers.csv")


if __name__ == "__main__":
    main()
