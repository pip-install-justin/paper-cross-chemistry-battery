"""Feature-life correlations pooled over test conditions versus within a test condition.

The feature map (scripts/run_ablations.py) correlates each early-cycle feature with log10 life pooled
over every cell of a (chemistry, laboratory) group. Tongji and SNL cycled their cells at several
temperatures, so a pooled correlation mixes two things: how the feature tracks life inside one test
condition, and how the condition means of feature and life line up. This script separates them for the
groups with several conditions (NCA and NMC from Tongji and SNL).

For each feature it reports the pooled Pearson r, the within-condition r (feature and log-life demeaned
by laboratory x temperature; conditions with >= 3 cells), the per-condition r for conditions with >= 5
cells, and stratified-bootstrap 95% CIs (cells resampled within each condition) for the pooled and
within-condition r. Temperatures are parsed from the cell ids (Tongji "CY25-...", SNL "..._25C_...").

Writes results/feature_within_condition.csv.
Usage: python scripts/run_feature_within_condition.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.features.ica import ICA_FEATURE_NAMES, ica_features  # noqa: E402
from xchem.features.severson import FEATURE_NAMES, FeatureConfig, extract_features  # noqa: E402

GROUPS = (("NCA", "TJU"), ("NCA", "SNL"), ("NMC", "TJU"), ("NMC", "SNL"))
N_BOOT = 2000
SEED = 0


def temperature(cell_id: str) -> str:
    m = re.search(r"CY(\d+)-", cell_id) or re.search(r"_(\d+)C_", cell_id)
    return m.group(1) if m else "unknown"


def r_within(x, y, cond, keep):
    idx = np.where(keep)[0]
    xd = np.array([x[j] - x[keep & (cond == cond[j])].mean() for j in idx])
    yd = np.array([y[j] - y[keep & (cond == cond[j])].mean() for j in idx])
    if np.std(xd) == 0 or np.std(yd) == 0:
        return float("nan")
    return float(pearsonr(xd, yd).statistic)


def main() -> None:
    cfg = FeatureConfig()
    rows = []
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
        rows.append((c.chemistry, c.lab, f"{c.lab}_{temperature(c.cell_id)}C", np.log10(cl.cycles),
                     np.concatenate([fb, fi])))
    names = list(FEATURE_NAMES) + list(ICA_FEATURE_NAMES)
    out = ["chemistry,lab,feature,n,n_conditions,pooled_r,pooled_ci_lo,pooled_ci_hi,within_r,within_ci_lo,"
           "within_ci_hi,n_within,per_condition_r"]
    rng = np.random.default_rng(SEED)
    for chem, lab in GROUPS:
        g = [r for r in rows if r[0] == chem and r[1] == lab]
        if len(g) < 6:
            continue
        cond = np.array([r[2] for r in g]); y = np.array([r[3] for r in g])
        X = np.array([r[4] for r in g])
        keep = np.array([np.sum(cond == k) >= 3 for k in cond])
        strata = {k: np.where(cond == k)[0] for k in sorted(set(cond))}
        boots = [np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in strata.values()])
                 for _ in range(N_BOOT)]
        print(f"\n{chem}/{lab}: n={len(g)}, " + ", ".join(f"{k}:{len(v)}" for k, v in strata.items()))
        for j, nm in enumerate(names):
            x = X[:, j]
            if np.std(x) == 0:
                continue
            rp = float(pearsonr(x, y).statistic)
            rw = r_within(x, y, cond, keep)
            bp, bw = [], []
            for ix in boots:
                xb, yb, cb, kb = x[ix], y[ix], cond[ix], keep[ix]
                if np.std(xb) > 0 and np.std(yb) > 0:
                    bp.append(pearsonr(xb, yb).statistic)
                w = r_within(xb, yb, cb, kb)
                if np.isfinite(w):
                    bw.append(w)
            ci = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)  # noqa: E731
            (pl, ph), (wl, wh) = ci(bp), ci(bw)
            per = " ".join(f"{k}:{pearsonr(x[cond == k], y[cond == k]).statistic:+.3f}"
                           for k in strata if np.sum(cond == k) >= 5 and np.std(x[cond == k]) > 0)
            out.append(f"{chem},{lab},{nm},{len(g)},{len(strata)},{rp:.4f},{pl:.4f},{ph:.4f},{rw:.4f},"
                       f"{wl:.4f},{wh:.4f},{int(keep.sum())},{per}")
            if nm in ("dq_log_var", "fade_slope", "qd_var_2_100", "ica_peakh_100", "ica_dpeakh"):
                print(f"  {nm:14s} pooled {rp:+.2f} [{pl:+.2f},{ph:+.2f}]  within {rw:+.2f} [{wl:+.2f},{wh:+.2f}]  {per}")
    (REPO / "results" / "feature_within_condition.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\nwrote results/feature_within_condition.csv")


if __name__ == "__main__":
    main()
