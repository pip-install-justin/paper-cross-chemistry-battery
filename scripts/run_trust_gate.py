"""The trust gate: a prospective, label-free transferability (trust) score.

Loads the cached corpus, builds the directed pairwise transfer matrix, correlates the
label-free signals against realised transfer error, and runs the abstention-vs-random and
permutation validations. Writes:
  * results/trust_pairs.csv    -- one row per directed (source, target) group pair
  * results/trust_gate.json    -- per-signal rho/CI/p, risk-coverage, and the GO/NO-GO verdict
  * results/trust_logo.csv     -- deployment-unit (pooled-source -> held-out group) table
  * paper/figures/trust_gate.pdf

Usage: python scripts/run_trust_gate.py
       python scripts/run_trust_gate.py --plot-only   (redraw the figure from the two result files)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus  # noqa: E402
from xchem.trust.gate import run_gate  # noqa: E402


def load_corpus() -> Corpus:
    p = REPO / "results" / "corpus_features.npz"
    if not p.exists():
        raise SystemExit("no cached corpus. Run: python scripts/build_corpus.py")
    d = np.load(p, allow_pickle=True)
    return Corpus(
        X=d["X"], y=d["y"], chemistry=d["chemistry"].astype(str), lab=d["lab"].astype(str),
        cell_ids=d["cell_ids"].astype(str), feature_names=tuple(d["feature_names"]),
        label_source=d["label_source"].astype(str),
    )


def _f2(v: float) -> str:
    """Two decimals; a bound that rounds to -0.00 keeps three so its sign stays visible."""
    s = f"{v:.2f}"
    return f"{v:.3f}" if s == "-0.00" else s


def plot(df, res) -> None:
    """(a) distrust score vs realised MAPE; (b) risk-coverage curve. `res` is the trust_gate.json content."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "savefig.dpi": 300,
                         "savefig.bbox": "tight"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))

    cross = df["cross_chem"].to_numpy()
    ax1.scatter(df["distrust"][~cross], df["mape"][~cross], s=20, alpha=0.7,
                color="#0072B2", edgecolor="white", linewidth=0.3, label="within-chemistry")
    ax1.scatter(df["distrust"][cross], df["mape"][cross], s=20, alpha=0.7,
                color="#D55E00", edgecolor="white", linewidth=0.3, label="cross-chemistry")
    ax1.set_xlabel("label-free distrust score (z-sum of signals)")
    ax1.set_ylabel("realized transfer MAPE (%)")
    ax1.set_title("(a)", loc="left", fontsize=9)
    ax1.legend(frameon=False, fontsize=8)

    # risk-coverage
    mape = df["mape"].to_numpy()
    order = np.argsort(-df["distrust"].to_numpy())
    ranked = mape[order]
    n = len(mape)
    cov = [(n - k) / n for k in range(n - 1)]
    gated = [ranked[k:].mean() for k in range(n - 1)]
    ax2.plot(cov, gated, color="#0072B2", lw=1.6, label="trust-gated abstention")
    ax2.axhline(mape.mean(), color="#888", ls="--", lw=1.0, label="random abstention (mean)")
    ax2.set_xlabel("coverage (fraction of targets acted on)")
    ax2.set_ylabel("mean MAPE on retained targets (%)")
    ax2.set_title("(b)", loc="left", fontsize=9)
    ax2.legend(frameon=False, fontsize=8)
    ax2.invert_xaxis()

    fig.tight_layout()
    fig.savefig(REPO / "paper" / "figures" / "trust_gate.pdf")
    plt.close(fig)


def main() -> None:
    corpus = load_corpus()
    res = run_gate(corpus, min_n=5, n_boot=20, seed=0)
    df = res["pairs"]

    print(f"groups={res['n_groups']}  directed pairs={res['n_pairs']}")
    print("\nlabel-free signal vs realised transfer MAPE (Spearman rho, 95% cluster-bootstrap CI, perm p):")
    for sig, s in res["per_signal"].items():
        print(f"  {sig:9s} rho={s['rho']:+.3f}  CI[{s['ci_lo']:+.3f},{s['ci_hi']:+.3f}]  perm_p={s['perm_p']:.4f}")
    rc = res["risk_coverage"]
    print(f"\nabstention (risk-coverage): gated AURC={rc['gated_aurc']:.1f}  "
          f"random mean={rc['random_aurc_mean']:.1f} (p05={rc['random_aurc_p05']:.1f})  p={rc['p']:.4f}")
    print(f"  retained MAPE @25% abstention: gated={rc['retained_mape_at_25pct_gated']:.1f}  "
          f"random={rc['retained_mape_at_25pct_random']:.1f}")
    print(f"\nDECISION: {res['decision']}")

    # write CSVs
    df.to_csv(REPO / "results" / "trust_pairs.csv", index=False)
    res["logo"].to_csv(REPO / "results" / "trust_logo.csv", index=False)
    # Two views the pooled test does not give: (i) the cross-chemistry pairs only (the deployment case
    # the paper is about; within-chemistry pairs are lab shift), (ii) the multi-source leave-one-group-
    # out version, where each target is predicted from all other groups as in the benchmark.
    from scipy.stats import spearmanr
    from xchem.trust.gate import _cluster_bootstrap_rho, _permutation_p
    cc = df[df["cross_chem"]].reset_index(drop=True)
    cross_chem = {}
    for sig in res["per_signal"]:
        if sig not in cc.columns:
            continue
        rho, lo, hi = _cluster_bootstrap_rho(cc, sig, n_boot=2000, seed=0)
        cross_chem[sig] = {"rho": rho, "ci_lo": lo, "ci_hi": hi, "perm_p": _permutation_p(cc, sig, seed=0),
                           "n_pairs": int(len(cc))}
    lg = res["logo"]
    logo = {}
    for sig in ("mmd", "ood", "disagree"):
        if sig in lg.columns:
            r = float(spearmanr(lg[sig], lg["mape"]).statistic)
            rng = np.random.default_rng(0)
            perm = [spearmanr(lg[sig], rng.permutation(lg["mape"].to_numpy())).statistic for _ in range(5000)]
            logo[sig] = {"rho": r, "perm_p": float((1 + np.sum(np.array(perm) >= r)) / 5001), "n_targets": int(len(lg))}
    print("\ncross-chemistry pairs only:", {k: round(v["rho"], 3) for k, v in cross_chem.items()})
    print("multi-source LOGO targets:", {k: round(v["rho"], 3) for k, v in logo.items()})
    out = {"n_groups": res["n_groups"], "n_pairs": res["n_pairs"],
           "per_signal": res["per_signal"], "risk_coverage": res["risk_coverage"],
           "per_signal_cross_chem_pairs": cross_chem, "per_signal_logo_targets": logo,
           "decision": res["decision"], "go": res["go"]}
    (REPO / "results" / "trust_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    plot(df, out)
    print("\nwrote results/trust_pairs.csv, trust_logo.csv, trust_gate.json, "
          "paper/figures/trust_gate.pdf")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        import pandas as pd
        plot(pd.read_csv(REPO / "results" / "trust_pairs.csv"),
             json.loads((REPO / "results" / "trust_gate.json").read_text(encoding="utf-8")))
        print("wrote paper/figures/trust_gate.pdf")
    else:
        main()
