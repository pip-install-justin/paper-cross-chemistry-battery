"""The value-of-information curve: how many target-chemistry labels to collect.

An operator facing a new chemistry can collect a FEW labelled target-chemistry cells and add them
to the source data. This quantifies how few are needed.

For each target chemistry we hold out a test set, then train the elastic net on the source
(all other chemistries) PLUS k labelled target cells, for k = 0, 3, 5, ...; k = 0 is the zero-shot
cross-chemistry model. We measure the grading REGRET (decision cost, $/kWh, from econ.cost) on the
held-out target cells, averaged over many random draws of which k cells get labelled. The curve
regret(k) falls from the zero-shot value toward the within-chemistry floor; n* is the break-even
where the labels pay for themselves given a deployment size and a per-cell characterisation cost.

Writes results/voi.csv, results/voi.json, paper/figures/voi.pdf.
Usage: python scripts/run_voi.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus  # noqa: E402
from xchem.econ.cost import SCENARIOS, summary  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

CHEMS = ["LFP", "NMC", "NCA"]
K_GRID = [0, 3, 5, 8, 12, 16, 24, 32]
N_REPEATS = 25
SEED = 0
# representative value-of-information parameters (illustrative values, written to results/voi.json):
C_LABEL = 300.0        # $ to fully cycle ONE target cell to EOL (channel-days x day-rate)
DEPLOY_KWH = 1000.0    # a 1 MWh integrator batch


def load_corpus() -> Corpus:
    d = np.load(REPO / "results" / "corpus_features.npz", allow_pickle=True)
    return Corpus(X=d["X"], y=d["y"], chemistry=d["chemistry"].astype(str),
                  lab=d["lab"].astype(str), cell_ids=d["cell_ids"].astype(str),
                  feature_names=tuple(d["feature_names"]), label_source=d["label_source"].astype(str))


def plot(curves, nstar) -> None:
    """Grading regret versus labelled target cells, one curve per held-out chemistry."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "savefig.dpi": 300, "savefig.bbox": "tight"})
    OK = {"LFP": "#0072B2", "NMC": "#E69F00", "NCA": "#009E73"}
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for chem in CHEMS:
        ks = sorted(curves[chem])
        m = [curves[chem][k][0] for k in ks]
        s = [curves[chem][k][1] for k in ks]
        ax.errorbar(ks, m, yerr=s, marker="o", ms=3, lw=1.4, capsize=2, color=OK[chem], label=chem)
        if nstar[chem]:
            ax.axvline(nstar[chem], color=OK[chem], ls=":", lw=0.8)
    ax.set_xlabel("labelled target-chemistry cells collected (k)")
    ax.set_ylabel("grading regret ($/kWh)")
    ax.legend(frameon=False, fontsize=8, title="held-out chemistry")
    fig.tight_layout()
    fig.savefig(REPO / "paper" / "figures" / "voi.pdf")
    plt.close(fig)


def main() -> None:
    C = load_corpus()
    p = SCENARIOS["stationary"]
    rng = np.random.default_rng(SEED)
    rows = ["chemistry,k,regret_mean,regret_std,mape_mean"]
    curves = {}
    for chem in CHEMS:
        src = C.chemistry != chem
        tgt = np.flatnonzero(C.chemistry == chem)
        Xs, ys = C.X[src], C.y[src]
        n_t = len(tgt)
        h = max(15, n_t // 3)                    # held-out test size
        max_k = min(max(K_GRID), n_t - h)
        ks = [k for k in K_GRID if k <= max_k]
        regret = {k: [] for k in ks}
        mapes = {k: [] for k in ks}
        for _ in range(N_REPEATS):
            perm = rng.permutation(tgt)
            test, pool = perm[:h], perm[h:]
            Xte, yte = C.X[test], C.y[test]
            for k in ks:
                if k == 0:
                    Xtr, ytr = Xs, ys
                else:
                    add = pool[:k]
                    Xtr = np.vstack([Xs, C.X[add]]); ytr = np.concatenate([ys, C.y[add]])
                model = ElasticNetLife(seed=SEED).fit(Xtr, ytr)
                lo, hi = 0.5 * float(ytr.min()), 2.0 * float(ytr.max())
                pred = np.clip(model.predict(Xte), lo, hi)
                regret[k].append(summary(yte, pred, p)["mean_cost"])
                mapes[k].append(float(np.mean(np.abs(yte - pred) / yte) * 100))
        curves[chem] = {k: (float(np.mean(regret[k])), float(np.std(regret[k])),
                            float(np.mean(mapes[k]))) for k in ks}
        for k in ks:
            m, s, mp = curves[chem][k]
            rows.append(f"{chem},{k},{m:.4f},{s:.4f},{mp:.2f}")

    # break-even n*: smallest k>0 where cumulative labelling cost <= deployment saving
    nstar = {}
    for chem in CHEMS:
        ks = sorted(curves[chem])
        r0 = curves[chem][0][0]
        nstar[chem] = None
        for k in ks:
            if k == 0:
                continue
            saving = (r0 - curves[chem][k][0]) * DEPLOY_KWH   # $ saved over the batch
            if saving >= k * C_LABEL:
                nstar[chem] = k
                break

    (REPO / "results" / "voi.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (REPO / "results" / "voi.json").write_text(json.dumps(
        {"curves": {c: {str(k): v for k, v in curves[c].items()} for c in CHEMS},
         "nstar": nstar, "C_label": C_LABEL, "deploy_kwh": DEPLOY_KWH}, indent=2), encoding="utf-8")

    print(f"value of information (grading regret $/kWh vs # target labels k; C_label=${C_LABEL:.0f}, "
          f"deploy={DEPLOY_KWH:.0f} kWh):")
    for chem in CHEMS:
        ks = sorted(curves[chem])
        r0 = curves[chem][0][0]
        print(f"\n  {chem}: zero-shot regret ${r0:.1f}/kWh")
        for k in ks:
            m, s, mp = curves[chem][k]
            print(f"    k={k:2d}  regret=${m:5.1f}/kWh  MAPE={mp:5.1f}%  (drop {100*(r0-m)/r0:+.0f}%)")
        print(f"    break-even n* = {nstar[chem]}")

    plot(curves, nstar)
    print("\nwrote results/voi.csv, voi.json, paper/figures/voi.pdf")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:  # redraw the figure from results/voi.json
        d = json.loads((REPO / "results" / "voi.json").read_text(encoding="utf-8"))
        plot({c: {int(k): v for k, v in d["curves"][c].items()} for c in CHEMS}, d["nstar"])
        print("wrote paper/figures/voi.pdf")
    else:
        main()
