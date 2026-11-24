"""ORACLE penalty-weight sensitivity sweep for the penalty-based DG methods.

The main LOCO experiment fixes the DG penalty weight at 1.0. This script tests whether tuning
that weight changes the conclusion, using ORACLE weight selection. For each penalty-based DG
method and each LOCO fold, we sweep the method's penalty strength over a log grid and pick,
PER FOLD, the weight that MINIMISES the held-out TARGET MAPE -- i.e. we let DG cheat by
peeking at the target it is supposed to generalise to. If even this oracle-tuned upper bound
cannot beat naive transfer, then tuning the weight, even optimally and unfairly, does not
rescue DG.

Which hyperparameter scales each method's penalty (see src/xchem/models/dg.py):
  * IRM       -- penalty_weight (lambda) multiplies the invariance gradient penalty.
  * V-REx     -- penalty_weight multiplies the across-environment risk variance.
  * Deep CORAL-- penalty_weight multiplies the mean+covariance feature-alignment penalty.
  * DANN      -- penalty_weight scales the gradient-reversal strength (grl.alpha ramp).
  * GroupDRO  -- has NO penalty_weight term; its worst-group aggressiveness is controlled by
                 the exponentiated-gradient step size `eta` (groupdro_eta). So GroupDRO is
                 swept over the SAME log grid applied to `eta` instead. Noted explicitly in
                 the output (the `knob` column) so the reader knows it is eta, not lambda.

MixStyle is intentionally excluded: it carries no penalty term (it is ERM over a MixStyle
featurizer), so it has no penalty weight to tune.

Everything is target-blind DURING TRAINING (model selection uses a held-out SOURCE
environment, exactly as in the main LOCO experiment); the ONLY oracle step is the final
per-fold choice of which weight's result to report. It is a deliberate, clearly-labelled
upper bound, not a deployable procedure.

The same sweep also gives the deployable, DomainBed-style selection (training-domain validation):
for each fold, pick the weight with the lowest mean MAPE on the held-out SOURCE validation
environment (recorded by the trainer during early stopping), then report that weight's target MAPE.
This sits between the fixed default weight of the main LOCO experiment and the target-peeking oracle.

Writes:
  * results/hp_sensitivity.csv          -- one row per (method, held_out, penalty_weight):
        method,knob,held_out,penalty_weight,seed_mean_mape,seed_std_mape,n_seeds,seeds,seed_mean_val_mape
  * results/hp_sensitivity_summary.csv  -- one row per method:
        method,knob,oracle_best_avg_mape,best_weight_per_fold,beats_naive,beats_erm,naive_transfer_ref,
        erm_ref,source_selected_avg_mape,source_selected_weight_per_fold

Usage:
  python scripts/run_hp_sensitivity.py                    # 5 seeds, 1000 steps (default)
  python scripts/run_hp_sensitivity.py --seeds 3 --steps 600   # quicker run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus  # noqa: E402
from xchem.eval.experiment import run_fold  # noqa: E402
from xchem.models.dg import HParams  # noqa: E402
from xchem.models.trainer import TrainConfig  # noqa: E402

# --- the sweep definition (log grid, shared by every method) ---------------------------
PENALTY_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)

# Which HParams field the grid scales for each method. penalty_weight for the four
# penalty-regularised methods; groupdro_eta for GroupDRO (see module docstring).
PENALTY_KNOB: dict[str, str] = {
    "irm": "penalty_weight",
    "vrex": "penalty_weight",
    "coral": "penalty_weight",   # Deep CORAL
    "dann": "penalty_weight",
    "groupdro": "groupdro_eta",
}

CHEMISTRIES = ("LFP", "NMC", "NCA")

# References from the main LOCO table (results/loco_summary.csv), read at run time so they
# always match the LOCO results. erm_mlp is the in-family reference DG must beat;
# naive_transfer is the simple single-source baseline.
def _loco_ref(method: str) -> float:
    p = REPO / "results" / "loco_summary.csv"
    if not p.exists():
        raise SystemExit("results/loco_summary.csv missing. Run: python scripts/run_experiment.py")
    for line in p.read_text(encoding="utf-8").splitlines()[1:]:
        cols = line.split(",")
        if cols[0] == method:
            return round(float(cols[-1]), 1)
    raise SystemExit(f"{method} not found in results/loco_summary.csv")


NAIVE_TRANSFER_REF = _loco_ref("naive_transfer")
ERM_REF = _loco_ref("erm_mlp")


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


def make_hparams(method: str, weight: float, steps: int) -> HParams:
    """Build HParams with the grid value routed to this method's penalty knob."""
    hp = HParams(penalty_anneal_steps=steps // 4)
    knob = PENALTY_KNOB[method]
    setattr(hp, knob, float(weight))
    return hp


def sweep_method_fold(
    corpus: Corpus, method: str, held_out: str, *, seeds, steps: int, verbose: bool = False,
) -> dict[float, dict]:
    """Sweep one method on one LOCO fold over the whole penalty grid.

    Returns {weight: {"seed_mean_mape", "seed_std_mape", "mapes", "n_seeds"}}. A weight whose
    training diverges (non-finite predictions, e.g. an extreme GroupDRO eta) is recorded with
    an infinite mean MAPE so it is simply never chosen by the oracle rather than crashing the
    sweep.
    """
    cfg = TrainConfig(steps=steps, eval_every=25, patience_evals=15)
    out: dict[float, dict] = {}
    for w in PENALTY_GRID:
        mapes, vals = [], []
        for seed in seeds:
            hp = make_hparams(method, w, steps)
            try:
                r = run_fold(corpus, held_out, method, seed=seed, hp=hp, cfg=cfg)
                mape = float(r.metrics["mape"])
                val = float(r.metrics.get("val_mape", float("inf")))
                if not np.isfinite(mape):
                    mape = float("inf")
                if not np.isfinite(val):
                    val = float("inf")
            except Exception:  # divergence / non-finite predictions at extreme weights
                mape, val = float("inf"), float("inf")
            mapes.append(mape); vals.append(val)
        finite = [m for m in mapes if np.isfinite(m)]
        mean = float(np.mean(finite)) if finite else float("inf")
        std = float(np.std(finite)) if finite else float("nan")
        fval = [v for v in vals if np.isfinite(v)]
        out[w] = {"seed_mean_mape": mean, "seed_std_mape": std, "mapes": mapes, "n_seeds": len(mapes),
                  "seed_mean_val": float(np.mean(fval)) if fval else float("inf")}
        if verbose:
            print(f"      {PENALTY_KNOB[method]}={w:<7g} mean MAPE {mean:6.2f}%")
    return out


def oracle_select(weight_to_mape: dict[float, float]) -> tuple[float, float]:
    """ORACLE weight selection: return (best_weight, best_mean_mape) = the weight with the
    minimum mean target MAPE. Ties resolve to the smaller weight (deterministic). Raises if
    no weight has a finite MAPE."""
    finite = {w: m for w, m in weight_to_mape.items() if np.isfinite(m)}
    if not finite:
        raise ValueError("no finite MAPE among swept weights")
    best_w = min(finite, key=lambda w: (finite[w], w))
    return best_w, finite[best_w]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5, help="5, as in the main LOCO experiment")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--methods", nargs="*", default=list(PENALTY_KNOB))
    args = ap.parse_args()

    corpus = load_corpus()
    present = [c for c in CHEMISTRIES if np.any(corpus.chemistry == c)]
    seeds = list(range(args.seeds))
    print(f"corpus: {len(corpus)} cells | folds {present} | seeds {seeds} | steps {args.steps}")
    print(f"grid: {PENALTY_GRID}")
    print(f"references: naive_transfer={NAIVE_TRANSFER_REF}%  erm={ERM_REF}%\n")

    rows = ["method,knob,held_out,penalty_weight,seed_mean_mape,seed_std_mape,n_seeds,seeds,"
            "seed_mean_val_mape"]
    summary_rows = ["method,knob,oracle_best_avg_mape,best_weight_per_fold,beats_naive,"
                    "beats_erm,naive_transfer_ref,erm_ref,source_selected_avg_mape,"
                    "source_selected_weight_per_fold"]

    per_method_summary = {}
    t0 = time.time()
    for method in args.methods:
        knob = PENALTY_KNOB[method]
        print(f"== {method} (sweeping {knob}) ==")
        oracle_by_fold = {}       # fold -> best mean MAPE
        best_weight_by_fold = {}  # fold -> best weight
        srcsel_by_fold, srcsel_weight = {}, {}  # source-validated selection
        for chem in present:
            sweep = sweep_method_fold(corpus, method, chem, seeds=seeds,
                                      steps=args.steps, verbose=True)
            for w, s in sweep.items():
                seed_str = "|".join(f"{m:.4f}" for m in s["mapes"])
                rows.append(f"{method},{knob},{chem},{w:g},{s['seed_mean_mape']:.4f},"
                            f"{s['seed_std_mape']:.4f},{s['n_seeds']},{seed_str},{s['seed_mean_val']:.4f}")
            best_w, best_mape = oracle_select({w: s["seed_mean_mape"] for w, s in sweep.items()})
            oracle_by_fold[chem] = best_mape
            best_weight_by_fold[chem] = best_w
            print(f"    -> ORACLE {chem}: {knob}={best_w:g} @ {best_mape:.2f}% MAPE")
            sw, _ = oracle_select({w: s["seed_mean_val"] for w, s in sweep.items()})
            srcsel_weight[chem] = sw
            srcsel_by_fold[chem] = sweep[sw]["seed_mean_mape"]
            print(f"    -> SOURCE-VALIDATED {chem}: {knob}={sw:g} @ {srcsel_by_fold[chem]:.2f}% target MAPE")

        oracle_avg = float(np.mean([oracle_by_fold[c] for c in present]))
        beats = oracle_avg < NAIVE_TRANSFER_REF
        per_method_summary[method] = {
            "oracle_best_avg_mape": oracle_avg,
            "best_weight_per_fold": best_weight_by_fold,
            "beats_naive": beats,
        }
        bw = ";".join(f"{c}={best_weight_by_fold[c]:g}" for c in present)
        src_avg = float(np.mean([srcsel_by_fold[c] for c in present]))
        sw_str = ";".join(f"{c}={srcsel_weight[c]:g}" for c in present)
        summary_rows.append(f"{method},{knob},{oracle_avg:.4f},{bw},{beats},"
                            f"{oracle_avg < ERM_REF},{NAIVE_TRANSFER_REF},{ERM_REF},{src_avg:.4f},{sw_str}")
        print(f"    ORACLE-BEST AVG MAPE = {oracle_avg:.2f}%  beats_naive({NAIVE_TRANSFER_REF})="
              f"{beats}\n")

    (REPO / "results" / "hp_sensitivity.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (REPO / "results" / "hp_sensitivity_summary.csv").write_text(
        "\n".join(summary_rows) + "\n", encoding="utf-8")

    # --- console verdict ---
    print("=" * 68)
    print(f"{'method':10s}{'knob':14s}{'oracle_best_avg_mape':>22s}{'beats_naive':>13s}")
    for m in args.methods:
        s = per_method_summary[m]
        print(f"{m:10s}{PENALTY_KNOB[m]:14s}{s['oracle_best_avg_mape']:>21.2f}%"
              f"{str(s['beats_naive']):>13s}")
    any_beats = any(s["beats_naive"] for s in per_method_summary.values())
    best_method = min(per_method_summary, key=lambda m: per_method_summary[m]["oracle_best_avg_mape"])
    best_val = per_method_summary[best_method]["oracle_best_avg_mape"]
    print("-" * 68)
    print(f"naive_transfer reference: {NAIVE_TRANSFER_REF}%   erm reference: {ERM_REF}%")
    print(f"best oracle-tuned DG: {best_method} at {best_val:.2f}% avg MAPE")
    print(f"ANY oracle-tuned DG beats naive transfer? {any_beats}")
    if not any_beats:
        print("VERDICT: Even ORACLE penalty-weight selection leaves every DG method above naive\n"
              f"transfer ({NAIVE_TRANSFER_REF}%): tuning the weight -- even by cheating with the\n"
              "target -- does not help.")
    else:
        print("VERDICT: at least one oracle-tuned DG method beats naive transfer; see table.")
    print(f"\nwrote results/hp_sensitivity.csv, hp_sensitivity_summary.csv "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
