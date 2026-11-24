"""Size-matched controls for the chemistry-versus-laboratory contrasts (elastic net, Delta-Q features).

The within-laboratory chemistry contrasts (train on a lab's NMC cells, test on the same lab's NCA
cells) train on very few cells (22 Tongji NMC, 7 SNL NMC), so their error mixes chemistry shift with
small-sample error. This script puts each contrast next to controls of matched training size:
  * same lab, other chemistry      -- e.g. Tongji NMC (22) -> Tongji NCA (the within-lab contrast);
  * other lab, same chemistry      -- e.g. SNL NCA (18) -> Tongji NCA (laboratory shift, no chemistry shift);
  * other lab, other chemistry, size-matched -- k NMC cells drawn from the laboratories other than the
    target's (k = the same-lab training size), 200 draws, median and interquartile range;
  * other lab, other chemistry, all cells   -- every non-target-lab NMC cell;
and adds a within-chemistry leave-one-laboratory-out reference (train on the chemistry's other
laboratories, test on one), which isolates laboratory shift at full training size.
Errors are MAPE and the symmetric mean |log10(predicted / true)|.

Writes results/decomposition_controls.csv. Reads results/corpus_features.npz.
Usage: python scripts/run_decomposition_controls.py [n_draws]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

N_DRAWS = 200
SEED = 0


def fit_predict(X, y, tr, te):
    """Elastic-net predictions clipped to [0.5 min, 2 max] of the training lives, and the clipped share."""
    lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
    raw = ElasticNetLife(seed=0).fit(X[tr], y[tr]).predict(X[te])
    return np.clip(raw, lo, hi), float(np.mean((raw < lo) | (raw > hi)))


def errs(yt, yp):
    """MAPE, symmetric log error, level (median predicted/true) and MAPE after dividing out that level."""
    med = float(np.median(yp / yt))
    return (float(np.mean(np.abs(yp - yt) / yt) * 100), float(np.mean(np.abs(np.log10(yp / yt)))), med,
            float(np.mean(np.abs(yp / med - yt) / yt) * 100))


def main() -> None:
    d = np.load(REPO / "results" / "corpus_features.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    chem, lab = d["chemistry"].astype(str), d["lab"].astype(str)
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else N_DRAWS
    rng = np.random.default_rng(SEED)
    rows = ["contrast,train,test,n_train,n_test,mape,sym_log_err,mape_q25,mape_q75,"
            "median_ratio,mape_level_corrected,frac_clipped"]

    def add(name, trm, tem):
        yp, fc = fit_predict(X, y, trm, tem)
        mape, sl, med, lc = errs(y[tem], yp)
        rows.append(f"{name},{_desc(trm)},{_desc(tem)},{trm.sum()},{tem.sum()},{mape:.4f},{sl:.4f},,,"
                    f"{med:.4f},{lc:.4f},{fc:.4f}")
        print(f"{name:32s} n_train={trm.sum():3d} -> MAPE {mape:6.1f}  sym {sl:.3f}  level {med:.2f}  "
              f"level-corrected {lc:5.1f}  clipped {fc:.0%}")

    def _desc(m):
        pairs = sorted({f"{c}/{l}" for c, l in zip(chem[m], lab[m])})
        return "+".join(pairs) if len(pairs) <= 3 else f"{len(pairs)} groups"

    def within_cv(c, L, k=5):
        """In-distribution reference: k-fold cross-validation inside the target group itself."""
        idx = np.where((chem == c) & (lab == L))[0]
        perm = np.random.default_rng(SEED).permutation(idx)
        yt_all, yp_all = [], []
        for f in np.array_split(perm, k):
            te = np.zeros(len(y), bool); te[f] = True
            tr = np.zeros(len(y), bool); tr[np.setdiff1d(idx, f)] = True
            yp, _ = fit_predict(X, y, tr, te); yt_all.append(y[te]); yp_all.append(yp)
        yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
        mape, sl, med, lc = errs(yt, yp)
        rows.append(f"within_lab_cv[{c}/{L}],{k}-fold within {c}/{L},{c}/{L},{len(idx) - len(idx) // k},"
                    f"{len(idx)},{mape:.4f},{sl:.4f},,,{med:.4f},{lc:.4f},")
        print(f"within_lab_cv[{c}/{L}]          -> MAPE {mape:6.1f}  sym {sl:.3f}  level {med:.2f}")

    for target_lab, other_lab in (("TJU", "SNL"), ("SNL", "TJU")):
        tem = (chem == "NCA") & (lab == target_lab)
        same_lab = (chem == "NMC") & (lab == target_lab)
        within_cv("NCA", target_lab)
        add(f"same_lab_other_chem[{target_lab}]", same_lab, tem)
        add(f"other_lab_same_chem[{target_lab}]", (chem == "NCA") & (lab == other_lab), tem)
        pool = np.where((chem == "NMC") & (lab != target_lab))[0]
        k = int(same_lab.sum())
        res = []
        for _ in range(n_draws):
            trm = np.zeros(len(y), bool); trm[rng.choice(pool, size=k, replace=False)] = True
            yp, fc = fit_predict(X, y, trm, tem)
            res.append((*errs(y[tem], yp), fc))
        res = np.array(res)
        mapes = res[:, 0]
        rows.append(f"other_lab_other_chem_matched_k[{target_lab}],NMC from other labs (k={k}),"
                    f"NCA/{target_lab},{k},{tem.sum()},{np.median(mapes):.4f},{np.median(res[:, 1]):.4f},"
                    f"{np.percentile(mapes, 25):.4f},{np.percentile(mapes, 75):.4f},"
                    f"{np.median(res[:, 2]):.4f},{np.median(res[:, 3]):.4f},{np.median(res[:, 4]):.4f}")
        print(f"other_lab_other_chem_matched[{target_lab}] k={k}: median MAPE {np.median(mapes):.1f} "
              f"(IQR {np.percentile(mapes, 25):.1f}-{np.percentile(mapes, 75):.1f})")
        allm = np.zeros(len(y), bool); allm[pool] = True
        add(f"other_lab_other_chem_all[{target_lab}]", allm, tem)

    for c in ("LFP", "NMC", "NCA"):
        for L in sorted(set(lab[chem == c])):
            tem = (chem == c) & (lab == L)
            trm = (chem == c) & (lab != L)
            if trm.sum() >= 5 and tem.sum() >= 4:
                add(f"within_chem_lolo[{c}/{L}]", trm, tem)

    (REPO / "results" / "decomposition_controls.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote results/decomposition_controls.csv")


if __name__ == "__main__":
    main()
