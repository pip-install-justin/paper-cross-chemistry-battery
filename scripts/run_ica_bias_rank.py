"""Is the incremental-capacity gain better ranking or better level calibration?

MAPE punishes over-prediction without bound and caps under-prediction at 100%, so a representation
that only removes a level bias can cut MAPE sharply without ranking cells any better. For the
leave-one-chemistry-out elastic net on the Delta-Q and the ICA features, this script reports, per
held-out chemistry and per (chemistry, laboratory) group:
  * MAPE and a symmetric error, the mean |log10(predicted / true)|;
  * the level bias, the median predicted/true ratio;
  * the within-group ranking, Spearman rho between predicted and true life inside the group;
  * MAPE after removing each group's level bias (predictions divided by the group's median ratio,
    an oracle correction used only to separate level from ranking).
It also writes the standardized coefficients of the ICA elastic net fitted in each fold (trained on
the two source chemistries only), so the features that carry the transferring model are reported
from the models that actually transfer.

Writes results/ica_bias_rank.csv and results/ica_fold_coefficients.csv.
Usage: python scripts/run_ica_bias_rank.py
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
from xchem.features.ica import ICA_FEATURE_NAMES, ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ("LFP", "NMC", "NCA")


def build():
    cfg = FeatureConfig()
    Xb, Xi, y, chem, lab = [], [], [], [], []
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
        Xb.append(fb); Xi.append(fi); y.append(cl.cycles); chem.append(c.chemistry); lab.append(c.lab)
    s = lambda v: np.array(v, dtype=object).astype(str)  # noqa: E731
    return np.array(Xb), np.array(Xi), np.array(y, float), s(chem), s(lab)


def metrics(yt, yp):
    ratio = yp / yt
    med = float(np.median(ratio))
    mape = float(np.mean(np.abs(yp - yt) / yt) * 100)
    slog = float(np.mean(np.abs(np.log10(ratio))))
    rho = float(spearmanr(yp, yt).statistic) if len(yt) >= 4 and np.std(yp) > 0 else float("nan")
    unbiased = yp / med
    mape_unb = float(np.mean(np.abs(unbiased - yt) / yt) * 100)
    return mape, slog, med, rho, mape_unb


def main() -> None:
    Xb, Xi, y, chem, lab = build()
    rows = ["feature_set,held_out,group,n,mape,mean_abs_log10_ratio,median_pred_true_ratio,within_spearman,"
            "mape_after_level_correction"]
    coef_rows = ["held_out,feature,coefficient"]
    for held in CHEMS:
        te = chem == held; tr = ~te
        lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
        # reference: a constant at the held-out chemistry's own median life (uses target labels; an
        # oracle for the level only, with no ranking information)
        const = np.full(te.sum(), float(np.median(y[te])))
        r = metrics(y[te], const)
        rows.append(f"target_median_oracle,{held},ALL,{te.sum()}," + ",".join(f"{v:.4f}" for v in r))
        for name, X in (("dq", Xb), ("ica", Xi)):
            m = ElasticNetLife(seed=0).fit(X[tr], y[tr])
            pred = np.clip(m.predict(X[te]), lo, hi)
            yt, lt = y[te], lab[te]
            r = metrics(yt, pred)
            rows.append(f"{name},{held},ALL,{te.sum()}," + ",".join(f"{v:.4f}" for v in r))
            for L in sorted(set(lt)):
                g = lt == L
                r = metrics(yt[g], pred[g])
                rows.append(f"{name},{held},{L},{g.sum()}," + ",".join(f"{v:.4f}" for v in r))
            if name == "ica":
                for f, cval in sorted(zip(ICA_FEATURE_NAMES, m.coef_), key=lambda t: -abs(t[1])):
                    coef_rows.append(f"{held},{f},{cval:.4f}")
    (REPO / "results" / "ica_bias_rank.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (REPO / "results" / "ica_fold_coefficients.csv").write_text("\n".join(coef_rows) + "\n", encoding="utf-8")
    print("\n".join(rows)); print(); print("\n".join(coef_rows))


if __name__ == "__main__":
    main()
