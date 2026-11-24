"""Condition-level inference for the NCA rank-correlation result.

A bootstrap over individual cells treats the held-out NCA cells as independent draws, which they
are not: each laboratory cycled them in a few test conditions (Tongji at 25, 35 and 45 C; SNL at
15, 25 and 35 C), and cells in one condition share temperature and protocol.
This script asks where the ICA-over-Delta-Q advantage comes from and how much it survives when the
condition, not the cell, is the resampling unit:

  * within-condition ranking: Spearman correlation after subtracting each condition's mean from the
    predictions and the true lives (conditions with >= 3 cells), i.e. does the model order cells
    correctly inside one test condition;
  * between-condition ranking: Spearman correlation of each cell's condition-mean prediction with its
    true life, i.e. does the model order the conditions correctly;
  * the paired difference (ICA minus Delta-Q) with a cell bootstrap and with a cluster bootstrap that
    resamples whole conditions, defined two ways: laboratory x temperature (primary), and
    laboratory x temperature x charge/discharge protocol.

Predictions come from the leave-one-chemistry-out elastic net (seed 0, experiment-layer clip)
trained on LFP and NMC and applied to every held-out NCA cell. Conditions are parsed from the
cell ids (Tongji "CY25-025_1": 25 C, 0.25C charge, 1C discharge; SNL "15C_0-100_0.5-1C": 15 C,
0-100% SOC, 0.5C/1C). With six or so clusters a cluster bootstrap is
coarse; it bounds how much of the cell-level precision is owed to condition structure.

Writes results/nca_condition.csv (summary), results/nca_condition_groups.csv (per condition) and
results/nca_condition_admission.csv (every loaded NCA-family cell by protocol condition and admission
outcome, to check for condition-dependent censoring).
Usage: python scripts/run_nca_condition.py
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
from xchem.features.ica import ica_features  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

SEED = 0
N_BOOT = 10000
MIN_WITHIN = 3   # a condition contributes to the within-condition correlation only with >= 3 cells


def build():
    """Benchmark-eligible cells with finite Delta-Q and ICA features and an observed life, plus cell ids."""
    cfg = FeatureConfig()
    Xb, Xi, y, chem, lab, ids = [], [], [], [], [], []
    global ADMISSION
    ADMISSION = []
    for c in load_corpus():
        if c.chemistry in ("NCA", "blend") and c.lab in ("TJU", "SNL"):
            # every loaded NCA-family cell, with its admission outcome, so the condition analysis can
            # be checked for condition-dependent censoring (censoring removes the longest-lived cells)
            if c.chemistry == "blend":
                status = "blend"
            elif not c.eol_observed:
                status = "eol_not_observed"
            elif c.n_cycles < 100:
                status = "short"
            elif not c.eol_after(100):
                status = "eol_in_window"
            else:
                status = "admitted"
            ADMISSION.append((condition(c.cell_id, c.lab)[1], status))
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
    return np.clip(ElasticNetLife(seed=SEED).fit(X[tr], y[tr]).predict(X[te]), lo, hi)


def condition(cell_id: str, lab: str) -> tuple[str, str]:
    """(lab x temperature, lab x temperature x protocol) parsed from the cell id."""
    m = re.search(r"CY(\d+)-([0-9.]+)_([0-9.]+)", cell_id)          # Tongji
    if m:
        return f"{lab}_{m.group(1)}C", f"{lab}_{m.group(0)}"
    m = re.search(r"_(\d+)C_(\d+-\d+)_([0-9.]+-[0-9.]+C)", cell_id)  # SNL
    if m:
        return f"{lab}_{m.group(1)}C", f"{lab}_{m.group(1)}C_{m.group(2)}_{m.group(3)}"
    return f"{lab}_unknown", f"{lab}_unknown"


def rho(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def within(pred, true, cond):
    keep = np.array([np.sum(cond == k) >= MIN_WITHIN for k in cond])
    if keep.sum() < 4:
        return float("nan"), int(keep.sum())
    def dm(v):
        return np.array([v[j] - v[keep & (cond == cond[j])].mean() for j in np.where(keep)[0]])
    return rho(dm(pred), dm(true)), int(keep.sum())


def between(pred, true, cond):
    cm = np.array([pred[cond == k].mean() for k in cond])
    return rho(cm, true) if np.std(cm) > 0 else float("nan")


def boot_diff(pd_, pi_, yt, cond, rng, clustered: bool):
    groups = {k: np.where(cond == k)[0] for k in sorted(set(cond))}
    keys = list(groups); out = []
    for _ in range(N_BOOT):
        if clustered:
            ix = np.concatenate([groups[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        else:
            ix = rng.integers(0, len(yt), size=len(yt))
        if np.std(pd_[ix]) == 0 or np.std(pi_[ix]) == 0 or np.std(yt[ix]) == 0:
            continue
        out.append(rho(pi_[ix], yt[ix]) - rho(pd_[ix], yt[ix]))
    a = np.array(out)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), float(np.mean(a <= 0))


def main() -> None:
    Xb, Xi, y, chem, lab, ids = build()
    nca = chem == "NCA"
    pd_all, pi_all = loco_pred(Xb, y, chem, "NCA"), loco_pred(Xi, y, chem, "NCA")
    yt, labn, idn = y[nca], lab[nca], ids[nca]
    c_temp = np.array([condition(i, l)[0] for i, l in zip(idn, labn)])
    c_prot = np.array([condition(i, l)[1] for i, l in zip(idn, labn)])
    print(f"NCA n={nca.sum()} | temperature conditions: "
          + ", ".join(f"{k}:{np.sum(c_temp == k)}" for k in sorted(set(c_temp))))

    rows = ["subset,n_cells,n_temp_conditions,n_protocol_conditions,rho_dq,rho_ica,diff,"
            "within_rho_dq,within_rho_ica,within_n,between_rho_dq,between_rho_ica,"
            "cell_ci_lo,cell_ci_hi,cell_p_le0,temp_cluster_ci_lo,temp_cluster_ci_hi,temp_cluster_p_le0,"
            "prot_cluster_ci_lo,prot_cluster_ci_hi,prot_cluster_p_le0"]
    for name, m in (("NCA_all", np.ones(len(yt), bool)), ("NCA_TJU", labn == "TJU"),
                    ("NCA_SNL", labn == "SNL")):
        if m.sum() < 6:
            continue
        d, i_, t = pd_all[m], pi_all[m], yt[m]
        ct, cp = c_temp[m], c_prot[m]
        wd, wn = within(d, t, ct); wi, _ = within(i_, t, ct)
        rng = np.random.default_rng(SEED)
        cell = boot_diff(d, i_, t, ct, rng, clustered=False)
        tclu = boot_diff(d, i_, t, ct, rng, clustered=True)
        pclu = boot_diff(d, i_, t, cp, rng, clustered=True)
        r = [name, int(m.sum()), len(set(ct)), len(set(cp)), rho(d, t), rho(i_, t), rho(i_, t) - rho(d, t),
             wd, wi, wn, between(d, t, ct), between(i_, t, ct), *cell, *tclu, *pclu]
        rows.append(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r))
        print(f"\n{name}: n={m.sum()}, {len(set(ct))} temperature / {len(set(cp))} protocol conditions")
        print(f"  pooled rho      dQ {rho(d, t):+.3f}  ICA {rho(i_, t):+.3f}  diff {rho(i_, t) - rho(d, t):+.3f}")
        print(f"  within-cond     dQ {wd:+.3f}  ICA {wi:+.3f}  ({wn} cells)")
        print(f"  between-cond    dQ {between(d, t, ct):+.3f}  ICA {between(i_, t, ct):+.3f}")
        print(f"  diff CI  cell [{cell[0]:+.2f}, {cell[1]:+.2f}]  temp-cluster [{tclu[0]:+.2f}, {tclu[1]:+.2f}]"
              f"  protocol-cluster [{pclu[0]:+.2f}, {pclu[1]:+.2f}]")
    (REPO / "results" / "nca_condition.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    g = ["condition,n,life_min,life_max,mean_life,mean_pred_dq,mean_pred_ica,rho_dq,rho_ica"]
    for k in sorted(set(c_temp)):
        m = c_temp == k
        rd = rho(pd_all[m], yt[m]) if m.sum() >= 4 else float("nan")
        ri = rho(pi_all[m], yt[m]) if m.sum() >= 4 else float("nan")
        g.append(f"{k},{int(m.sum())},{yt[m].min():.0f},{yt[m].max():.0f},{yt[m].mean():.1f},"
                 f"{pd_all[m].mean():.1f},{pi_all[m].mean():.1f},{rd:.4f},{ri:.4f}")
    (REPO / "results" / "nca_condition_groups.csv").write_text("\n".join(g) + "\n", encoding="utf-8")
    from collections import Counter
    cnt = Counter(ADMISSION)
    conds = sorted({k for k, _ in cnt}); stats = sorted({s for _, s in cnt})
    a = ["protocol_condition," + ",".join(stats)]
    for k in conds:
        a.append(k + "," + ",".join(str(cnt.get((k, s), 0)) for s in stats))
    (REPO / "results" / "nca_condition_admission.csv").write_text("\n".join(a) + "\n", encoding="utf-8")
    print("\n".join(a))
    print("\nwrote results/nca_condition.csv, results/nca_condition_groups.csv and "
          "results/nca_condition_admission.csv")


if __name__ == "__main__":
    main()
