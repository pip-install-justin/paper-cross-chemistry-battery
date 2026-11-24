"""Fold-level inference for the ICA transfer result.

The incremental-capacity (ICA) result is tested with fold-level inference (folds as independent
units, t-CIs and Wilcoxon tests) under three fold structures. For three feature representations
built from the identical cycle-10 and cycle-100 discharge Q(V) curves --

  * dq   : the 10 Severson Delta-Q(V) voltage-moment features;
  * ica  : the 7 incremental-capacity (dQ/dV peak) features (src/xchem/features/ica.py);
  * fade : 4 PLAIN capacity-fade features -- normalised discharge capacity at cycle 10 and 100,
           their difference and ratio. This is the "is ICA just bulk capacity fade in disguise?"
           null: same two curves, bulk magnitude instead of dQ/dV peak shape.

-- we run the elastic net (the transparent, deterministic baseline) under three fold structures:

  LOCO : leave-one-chemistry-out          (3 folds)
  LOGO : leave-one-(chemistry,lab)-out    (9 folds)
  LOLO : leave-one-lab-out                (7 folds -- lab shift)

For each representation and structure we report per-fold MAPE and, versus dq, the paired
per-fold GAIN (MAPE_dq - MAPE_set) with a 90% t-CI and a Wilcoxon signed-rank p.

Writes results/ica_folds.csv (per structure x set x fold, mean over seeds) and
results/ica_folds_summary.csv.
Usage: python scripts/run_ica_folds.py [--seeds 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.eval.metrics import evaluate  # noqa: E402
from xchem.features.ica import ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features, qv_curve  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")
FADE_NAMES = ("fade_q10", "fade_q100", "fade_delta", "fade_ratio")


def fade_features(cell, cfg):
    """Plain bulk-capacity fade from the SAME two curves ICA uses: normalised discharge
    capacity at cycle early/late, their difference and ratio."""
    _, q10 = qv_curve(cell, cfg.early_cycle, cfg)
    _, q100 = qv_curve(cell, cfg.late_cycle, cfg)
    c10, c100 = float(np.max(q10)), float(np.max(q100))
    ratio = c100 / c10 if c10 > 0 else 0.0
    return np.array([c10, c100, c100 - c10, ratio], dtype=float)


def build():
    cfg = FeatureConfig()
    cells = load_corpus()
    Xb, Xi, Xf, y, chem, lab = [], [], [], [], [], []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        try:
            fb, fi, ff = extract_features(c, cfg), ica_features(c, cfg), fade_features(c, cfg)
            cl = compute_cycle_life(c)
        except (ValueError, KeyError):
            continue
        if not cl.observed or cl.cycles <= 0:
            continue
        if not (np.all(np.isfinite(fb)) and np.all(np.isfinite(fi)) and np.all(np.isfinite(ff))):
            continue
        Xb.append(fb); Xi.append(fi); Xf.append(ff); y.append(cl.cycles)
        chem.append(c.chemistry); lab.append(c.lab)
    return (np.array(Xb), np.array(Xi), np.array(Xf), np.array(y, float),
            np.array(chem, dtype=object).astype(str), np.array(lab, dtype=object).astype(str))


def fold_mape(X, y, src, test, seeds):
    """Mean MAPE over seeds for one train/test split (elastic net, experiment-layer clipping)."""
    lo, hi = 0.5 * float(y[src].min()), 2.0 * float(y[src].max())
    ms = [float(evaluate(y[test], np.clip(
        ElasticNetLife(seed=s).fit(X[src], y[src]).predict(X[test]), lo, hi))["mape"])
        for s in range(seeds)]
    return float(np.mean(ms))


def ci90(diffs):
    """(mean, lo, hi) 90% two-sided t-CI on the mean of paired per-fold gains."""
    d = np.asarray(diffs, float); n = d.size
    mean = float(d.mean())
    if n < 2:
        return mean, float("nan"), float("nan")
    se = float(d.std(ddof=1)) / np.sqrt(n)
    tc = float(student_t.ppf(0.95, n - 1))
    return mean, mean - tc * se, mean + tc * se


def run_structure(name, folds, Xsets, y, seeds, long_rows):
    """folds: list of (fold_label, test_mask). Xsets: dict set->X. Returns summary rows."""
    per = {s: {} for s in Xsets}  # set -> fold -> mape
    for flabel, test in folds:
        src = ~test
        if src.sum() < 5 or test.sum() < 3:
            continue
        for sname, X in Xsets.items():
            m = fold_mape(X, y, src, test, seeds)
            per[sname][flabel] = m
            long_rows.append(f"{name},{sname},{flabel},{m:.4f},{int(test.sum())}")
    used = list(per["dq"].keys())
    out = []
    print(f"\n=== {name} ({len(used)} folds) ===")
    print(f"  {'fold':14s}" + "".join(f"{s:>9s}" for s in Xsets))
    for f in used:
        print(f"  {f:14s}" + "".join(f"{per[s][f]:9.1f}" for s in Xsets))
    print(f"  {'AVG':14s}" + "".join(f"{np.mean([per[s][f] for f in used]):9.1f}" for s in Xsets))
    for sname in Xsets:
        avg = float(np.mean([per[sname][f] for f in used]))
        if sname == "dq":
            out.append((name, sname, avg, 0.0, 0.0, 0.0, 1.0, len(used)))
            continue
        gains = np.array([per["dq"][f] - per[sname][f] for f in used])  # >0 => set beats dq
        mean, lo, hi = ci90(gains)
        try:
            wp = float(wilcoxon(gains).pvalue) if len(used) >= 6 and np.any(gains != 0) else float("nan")
        except ValueError:
            wp = float("nan")
        sig = "*" if (lo > 0 or hi < 0) else " "
        print(f"    {sname:5s} vs dq: gain {mean:+6.1f}  90% CI [{lo:+6.1f},{hi:+6.1f}]{sig}"
              f"  wilcoxon p={wp:.3f}")
        out.append((name, sname, avg, mean, lo, hi, wp, len(used)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    Xb, Xi, Xf, y, chem, lab = build()
    groups = np.array([f"{c}|{l}" for c, l in zip(chem, lab)])
    print(f"corpus {len(y)} cells | dq {Xb.shape[1]} / ica {Xi.shape[1]} / fade {Xf.shape[1]} features")
    Xsets = {"dq": Xb, "ica": Xi, "fade": Xf}

    loco = [(c, chem == c) for c in CHEMS if np.any(chem == c)]
    logo = [(g, groups == g) for g in sorted(set(groups))]
    lolo = [(l, lab == l) for l in sorted(set(lab))]

    long_rows = ["structure,feature_set,fold,mape,n_test"]
    summ = []
    summ += run_structure("LOCO", loco, Xsets, y, args.seeds, long_rows)
    summ += run_structure("LOGO", logo, Xsets, y, args.seeds, long_rows)
    summ += run_structure("LOLO", lolo, Xsets, y, args.seeds, long_rows)

    (REPO / "results" / "ica_folds.csv").write_text("\n".join(long_rows) + "\n", encoding="utf-8")
    srows = ["structure,feature_set,avg_mape,mean_gain_vs_dq,ci90_lo,ci90_hi,wilcoxon_p,n_folds"]
    for (st, sn, avg, mean, lo, hi, wp, nf) in summ:
        srows.append(f"{st},{sn},{avg:.3f},{mean:.3f},{lo:.3f},{hi:.3f},{wp:.4f},{nf}")
    (REPO / "results" / "ica_folds_summary.csv").write_text("\n".join(srows) + "\n", encoding="utf-8")
    print("\nwrote results/ica_folds.csv, ica_folds_summary.csv")


if __name__ == "__main__":
    main()
