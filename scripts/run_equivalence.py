"""Equivalence testing (TOST) to accompany the paired Wilcoxon.

The Wilcoxon test in run_significance.py can only FAIL TO REJECT the null that a method equals
ERM; a failure to reject is not evidence of equivalence. This script asks the complementary,
sharper question: is each method statistically EQUIVALENT to ERM within a margin of practical
irrelevance? We use two one-sided tests (TOST): a method is declared equivalent to ERM at level
alpha iff the (1-2*alpha) confidence interval for the mean paired MAPE difference lies entirely
inside (-delta, +delta).

Margin (SESOI). delta = 10 MAPE points. Rationale: every method's cross-chemistry error is
far above any deployable threshold; a difference below ~10 points does not change the operational
verdict (still unusable off-chemistry). We report delta = 5 and 15 as a sensitivity.

Two levels of analysis, because the five seeds within a held-out chemistry share a validation
split and are therefore correlated:
  * FOLD level (primary, conservative): average the seed differences within each held-out
    chemistry first, giving three INDEPENDENT fold differences, then TOST on n=3. This does
    not pretend the seeds are independent replicates.
  * PAIR level (secondary): TOST on all 15 (held-out x seed) differences, matching the
    Wilcoxon's pairing; anticonservative because it treats correlated seeds as independent.

Covers the feature-based method zoo (loco_results.csv) AND the raw-curve learned models
(raw_curve_loco.csv: cnn, transformer, patchtst, dlinear). The Wilcoxon p-values recomputed
here reproduce results/significance.csv (feature methods) and the raw-curve p-values reported in
the paper; equivalence.csv adds the TOST verdicts.

Writes results/equivalence.csv and results/raw_curve_table.tex.
Usage: python scripts/run_equivalence.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

REFERENCE = "erm_mlp"
MARGIN = 10.0                     # equivalence margin, MAPE points
SENSITIVITY = (5.0, 10.0, 15.0)
FEATURE_METHODS = ["naive_transfer", "elastic_net", "dann", "coral", "irm",
                   "vrex", "groupdro", "mixstyle"]
RAW_METHODS = ["cnn", "transformer", "patchtst", "dlinear"]


def _read_mape(path: Path, method_col: str) -> dict:
    """method -> {(held_out, seed): mape}."""
    d: dict = defaultdict(dict)
    for r in csv.DictReader(path.open()):
        d[r[method_col]][(r["held_out"], str(r["seed"]))] = float(r["mape"])
    return d


def tost(diffs: np.ndarray, margin: float, alpha: float = 0.05):
    """Two one-sided t-tests for equivalence within +/- margin.

    Returns (mean, ci_lo, ci_hi, tost_p, verdict) where ci is the (1-2*alpha) interval and
    verdict is 'equivalent' iff ci is inside (-margin, +margin) <=> tost_p < alpha.
    """
    diffs = np.asarray(diffs, dtype=float)
    n = diffs.size
    mean = float(diffs.mean()) if n else float("nan")
    if n < 2:
        return mean, float("nan"), float("nan"), float("nan"), "n<2"
    sd = float(diffs.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    if se == 0.0:
        verdict = "equivalent" if abs(mean) < margin else "inconclusive"
        return mean, mean, mean, (0.0 if verdict == "equivalent" else 1.0), verdict
    tcrit = float(student_t.ppf(1 - alpha, df))
    lo, hi = mean - tcrit * se, mean + tcrit * se
    p_lower = float(student_t.sf((mean + margin) / se, df))   # H0: mu <= -margin
    p_upper = float(student_t.cdf((mean - margin) / se, df))  # H0: mu >= +margin
    p = max(p_lower, p_upper)
    verdict = "equivalent" if (lo > -margin and hi < margin) else "inconclusive"
    return mean, lo, hi, p, verdict


RAW_DISPLAY = {"cnn": "1D-CNN", "transformer": "Transformer",
               "patchtst": "PatchTST", "dlinear": "DLinear"}


def _avg_mape(method_mape: dict) -> float:
    """Average of per-fold mean MAPE (mean over seeds within a fold, then over folds)."""
    by_fold: dict = defaultdict(list)
    for (ho, _seed), v in method_mape.items():
        by_fold[ho].append(v)
    return float(np.mean([np.mean(v) for v in by_fold.values()]))


def emit_raw_curve_table(raw_table: dict, ref: dict) -> None:
    """Write results/raw_curve_table.tex: per raw-curve model, average LOCO MAPE, the paired
    Wilcoxon p vs ERM, and the fold-level TOST equivalence verdict at the margin MARGIN."""
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Raw-curve model & Avg.\ MAPE (\%) & Wilcoxon $p$ & TOST ($\pm$10 pts) \\",
             r"\midrule"]
    for m in RAW_METHODS:
        if m not in raw_table:
            continue
        _keys, _pair, fold, wp = analyse(raw_table[m], ref)
        verdict = tost(fold, MARGIN)[4]
        lines.append(f"{RAW_DISPLAY[m]} & {_avg_mape(raw_table[m]):.1f} & {wp:.2f} & {verdict} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "raw_curve_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyse(method_mape: dict, ref: dict):
    """Return the per-method paired stats vs the reference."""
    keys = sorted(k for k in method_mape if k in ref)
    pair = np.array([method_mape[k] - ref[k] for k in keys])
    # fold-level: average seed diffs within each held-out chemistry
    by_fold: dict = defaultdict(list)
    for (ho, _seed), d in zip(keys, pair):
        by_fold[ho].append(d)
    fold = np.array([np.mean(v) for v in by_fold.values()])
    try:
        _, wp = wilcoxon(pair)
    except ValueError:
        wp = 1.0
    return keys, pair, fold, float(wp)


def main() -> None:
    loco = RESULTS / "loco_results.csv"
    raw = RESULTS / "raw_curve_loco.csv"
    if not loco.exists():
        raise SystemExit("run scripts/run_experiment.py first")
    feat = _read_mape(loco, "method")
    ref = feat[REFERENCE]

    families = [("feature", FEATURE_METHODS, feat)]
    if raw.exists():
        families.append(("raw-curve", RAW_METHODS, _read_mape(raw, "model")))

    out = ["method,family,n_pairs,mean_diff,wilcoxon_p,"
           "fold_ci90_lo,fold_ci90_hi,fold_tost_p,fold_verdict,pair_tost_p,pair_verdict"]
    print(f"TOST equivalence vs {REFERENCE}; margin delta = "
          f"+/-{MARGIN:.0f} MAPE points.\n")
    print(f"{'method':16s} {'family':10s} {'meandiff':>9s} {'wilcox_p':>9s} "
          f"{'fold 90% CI':>18s} {'fold@10':>10s} {'pair@10':>10s}")
    for fam, methods, table in families:
        for m in methods:
            if m not in table:
                continue
            keys, pair, fold, wp = analyse(table[m], ref)
            if pair.size == 0:
                continue
            _, flo, fhi, fp, fv = tost(fold, MARGIN)
            mean, _plo, _phi, pp, pv = tost(pair, MARGIN)
            print(f"{m:16s} {fam:10s} {mean:>+9.2f} {wp:>9.3f} "
                  f"[{flo:>6.1f},{fhi:>6.1f}] {fv:>10s} {pv:>10s}")
            out.append(f"{m},{fam},{pair.size},{mean:.2f},{wp:.4f},"
                       f"{flo:.2f},{fhi:.2f},{fp:.4f},{fv},{pp:.4f},{pv}")

    # sensitivity to the margin (fold level), printed only
    print("\nSensitivity: number of methods equivalent at each margin (fold level / pair level):")
    for delta in SENSITIVITY:
        nf = npair = ntot = 0
        for fam, methods, table in families:
            for m in methods:
                if m not in table:
                    continue
                _keys, pair, fold, _wp = analyse(table[m], ref)
                if pair.size == 0:
                    continue
                ntot += 1
                if tost(fold, delta)[4] == "equivalent":
                    nf += 1
                if tost(pair, delta)[4] == "equivalent":
                    npair += 1
        print(f"  delta=+/-{delta:>4.0f} pts:  fold {nf}/{ntot}   pair {npair}/{ntot}")

    (RESULTS / "equivalence.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\nwrote results/equivalence.csv")

    if raw.exists():
        emit_raw_curve_table(_read_mape(raw, "model"), ref)
        print("wrote results/raw_curve_table.tex")


if __name__ == "__main__":
    main()
