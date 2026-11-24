"""Protocol sensitivity of the main elastic-net contrast (Delta-Q vs ICA).

Two choices in the benchmark protocol could move the contrast, and one descriptive quantity is
reported alongside:
  * capacity normalisation: Q(V) is normalised by nameplate capacity by default; "initial" instead
    normalises by each cell's measured initial capacity (median of its first five cycles, the same
    reference the end-of-life label uses), removing any actual-to-nameplate ratio;
  * elastic-net model selection: by default the penalty is chosen by unshuffled 5-fold CV over the
    pooled source cells; "env" groups the folds by source (chemistry, laboratory) environment, so the
    penalty is chosen by how well it predicts held-out source environments;
  * the width of the cycle-100 |dQ/dV| peak (full width at half maximum, in grid points out of the
    1000-point normalised grid), per chemistry.
For each variant it reports, per held-out chemistry and averaged, MAPE, the symmetric error
mean |log10(predicted / true)|, the median predicted/true ratio and pooled and within-laboratory
Spearman correlations.

Writes results/protocol_checks.csv and results/ica_peak_width.csv.
Usage: python scripts/run_protocol_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402
from xchem.features.ica import ica_features, incremental_capacity  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features, qv_curve  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")


def fwhm_points(a: np.ndarray) -> int:
    """Width (grid points) of the region around the global maximum where |dQ/dV| >= half of it."""
    i = int(np.argmax(a)); half = a[i] / 2.0
    lo = i
    while lo > 0 and a[lo - 1] >= half:
        lo -= 1
    hi = i
    while hi < a.size - 1 and a[hi + 1] >= half:
        hi += 1
    return hi - lo + 1


def build(cells, cfg):
    Xb, Xi, y, chem, lab, width = [], [], [], [], [], []
    for c in cells:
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
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry); lab.append(c.lab)
        v, q = qv_curve(c, cfg.late_cycle, cfg)
        width.append(fwhm_points(np.abs(incremental_capacity(v, q))))
    s = lambda v: np.array(v, dtype=object).astype(str)  # noqa: E731
    return np.array(Xb), np.array(Xi), np.array(y, float), s(chem), s(lab), np.array(width)


def score(yt, yp, lab):
    ratio = yp / yt
    num, den = 0.0, 0
    for L in sorted(set(lab)):
        g = lab == L
        if g.sum() >= 4 and np.std(yp[g]) > 0:
            num += g.sum() * float(spearmanr(yp[g], yt[g]).statistic); den += g.sum()
    return (float(np.mean(np.abs(yp - yt) / yt) * 100), float(np.mean(np.abs(np.log10(ratio)))),
            float(np.median(ratio)), float(spearmanr(yp, yt).statistic), num / den if den else float("nan"))


def loco(X, y, chem, lab, grouped: bool):
    out = {}
    for held in CHEMS:
        te = chem == held; tr = ~te
        lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
        groups = np.array([f"{c}|{l}" for c, l in zip(chem[tr], lab[tr])]) if grouped else None
        pred = np.clip(ElasticNetLife(seed=0).fit(X[tr], y[tr], groups=groups).predict(X[te]), lo, hi)
        out[held] = score(y[te], pred, lab[te])
    return out


def main() -> None:
    cells = load_corpus()
    rows = ["variant,feature_set,held_out,mape,sym_log_err,median_ratio,pooled_spearman,within_lab_spearman"]
    widths = None
    for norm in ("nominal", "initial"):
        cfg = FeatureConfig(capacity_ref=norm)
        Xb, Xi, y, chem, lab, w = build(cells, cfg)
        if norm == "nominal":
            widths = (w, chem)
        print(f"normalisation={norm}: {len(y)} cells")
        # (name, environment-grouped penalty CV, minimum life): "nominal_life200" keeps only cells that live
        # at least 200 cycles, so the 10-100 window is at most half of every cell's life
        variants = [(f"{norm}_kfold", False, 0)] + (
            [("nominal_env_grouped_cv", True, 0), ("nominal_life200", False, 200)] if norm == "nominal" else [])
        for vname, grouped, min_life in variants:
            keep = y >= min_life
            if min_life:
                print(f"  {vname}: {int(keep.sum())} of {len(y)} cells live >= {min_life} cycles")
            for fs, X in (("dq", Xb), ("ica", Xi)):
                res = loco(X[keep], y[keep], chem[keep], lab[keep], grouped)
                for held, r in res.items():
                    rows.append(f"{vname},{fs},{held}," + ",".join(f"{v:.4f}" for v in r))
                avg = np.nanmean(np.array(list(res.values())), axis=0)
                rows.append(f"{vname},{fs},AVG," + ",".join(f"{v:.4f}" for v in avg))
                print(f"  {vname:24s} {fs:4s} MAPE {avg[0]:6.1f}  sym {avg[1]:.3f}  ratio {avg[2]:.2f}  "
                      f"pooled rho {avg[3]:+.2f}  within rho {avg[4]:+.2f}")
    (REPO / "results" / "protocol_checks.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    w, chem = widths
    wrows = ["chemistry,n,median_fwhm_points,iqr_lo,iqr_hi"]
    for c in CHEMS:
        m = chem == c
        wrows.append(f"{c},{m.sum()},{np.median(w[m]):.0f},{np.percentile(w[m], 25):.0f},{np.percentile(w[m], 75):.0f}")
    (REPO / "results" / "ica_peak_width.csv").write_text("\n".join(wrows) + "\n", encoding="utf-8")
    print("\n".join(wrows))
    print("wrote results/protocol_checks.csv and results/ica_peak_width.csv")


if __name__ == "__main__":
    main()
