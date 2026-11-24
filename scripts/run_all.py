"""One-command reproduction of every reported result.

Regenerates every file in results/ and paper/figures/ that the paper cites. A step only runs after
the steps whose outputs it reads. Seed counts match those used for the reported numbers (5 seeds,
0 to 4, for every seeded step).

Stages:
  A. environment, corpus, label validation, and the Severson in-distribution correctness gate
  B. the leave-one-chemistry-out comparison on Delta-Q(V) features, its statistics, and the
     raw-curve learned-representation models
  C. finer hold-out structures (leave-one-group-out) and the penalty-weight sweep
  D. laboratory-versus-chemistry controls, the feature-transferability map, and robustness checks
  E. decision-cost layer, value of information, and label-free transfer screening
  F. incremental-capacity analyses and their robustness checks
  G. figures, LaTeX tables, and the quantities derived from other result files

Assumes the datasets are already downloaded (scripts/download_data.py). Any step that fails
stops the pipeline with its error, so a failed correctness gate never yields results.

Usage:
  python scripts/run_all.py                    # full reproduction, one step at a time
  python scripts/run_all.py --jobs 8           # run independent steps in parallel
  python scripts/run_all.py --from run_ica_zoo # resume from a named step
  python scripts/run_all.py --only run_unclipped,make_figures   # just these steps, in order
  python scripts/run_all.py --list             # print the steps and exit

With --jobs > 1 each step's output goes to logs/<step>.log instead of the console.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable

SEEDS = ("--seeds", "5")
STEPS_1000 = ("--steps", "1000")
GATE = ("reproduce_severson",)

# (script, args, steps whose outputs it reads). List order is the sequential order; with --jobs the
# dependencies decide when a step may start. Every analysis waits for the correctness gate.
STEPS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    # A. environment, corpus, labels, gate
    ("print_env", (), ()),
    ("build_corpus", (), ()),                                   # -> corpus_features.npz, corpus_summary.csv
    ("reproduce_severson", (), ("build_corpus",)),              # correctness gate
    ("run_exclusions", (), GATE),
    ("run_conditions", (), GATE),
    ("run_label_parity", (), GATE),
    # B. leave-one-chemistry-out comparison on Delta-Q(V) features
    ("run_experiment", (*SEEDS, *STEPS_1000), GATE),            # -> loco_results, loco_summary, loco_predictions
    ("run_significance", (), ("run_experiment",)),
    ("run_raw_curve", SEEDS, GATE),                             # -> raw_curve_loco
    ("run_equivalence", (), ("run_experiment", "run_raw_curve")),
    # C. finer hold-outs and tuning
    ("run_logo", (*SEEDS, *STEPS_1000), GATE),
    ("run_hp_sensitivity", (*SEEDS, *STEPS_1000), ("run_experiment",)),
    # D. controls, feature map, robustness
    ("run_decomposition_controls", (), GATE),
    ("run_ablations", (), GATE),
    ("run_resolution_ablation", (), GATE),
    ("run_eol_sensitivity", SEEDS, GATE),
    # E. decision layer and screening
    ("run_within_chem", (), GATE),                              # -> within_chem_predictions
    ("run_decision_cost", (), ("run_experiment", "run_within_chem")),
    ("run_decision_robustness", (), ("run_decision_cost",)),
    ("run_voi", (), GATE),
    ("run_trust_gate", (), GATE),
    # F. incremental-capacity analyses
    ("run_ica_zoo", SEEDS, GATE),                               # -> ica_zoo, ica_zoo_predictions
    ("run_metric_decomposition", (), ("run_ica_zoo",)),
    ("run_ica_bias_rank", (), GATE),
    ("run_protocol_checks", (), GATE),
    ("run_ica_folds", SEEDS, GATE),
    ("run_nca_condition", (), GATE),
    ("run_feature_within_condition", (), GATE),
    ("run_ica_cost", (), GATE),
    ("run_ica_robustness", SEEDS, GATE),
    ("run_ica_resolution", (), GATE),
    ("run_unclipped", (), GATE),
    ("run_eol_ica", SEEDS, GATE),
    ("run_window_sweep", SEEDS, GATE),
    ("run_fold_breakdown", SEEDS, GATE),
]
# G. run after every step above has finished
FINAL: list[tuple[str, tuple[str, ...]]] = [
    ("make_figures", ()),
    ("make_ica_figure", ()),
    ("derived_numbers", ()),
]


def run(step: str, args: tuple[str, ...], log: Path | None = None) -> float:
    cmd = [PY, "-u", str(REPO / "scripts" / f"{step}.py"), *args]
    t0 = time.time()
    if log is None:
        print(f"\n{'=' * 70}\n>>> {step} {' '.join(args)}\n{'=' * 70}", flush=True)
        r = subprocess.run(cmd, cwd=REPO)
    else:
        with log.open("w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if r.returncode != 0:
        where = f" (see {log.relative_to(REPO)})" if log else ""
        raise SystemExit(f"step {step} failed with exit {r.returncode} after {dt:.0f}s{where}; pipeline aborted.")
    print(f"<<< {step} done in {dt:.0f}s", flush=True)
    return dt


def run_parallel(steps, jobs: int) -> list[tuple[str, float]]:
    logs = REPO / "logs"
    logs.mkdir(exist_ok=True)
    pending = {s: (a, d) for s, a, d in steps}
    known = set(pending)
    done: set[str] = set()
    timings = []
    with ThreadPoolExecutor(jobs) as ex:
        running = {}
        while pending or running:
            ready = [s for s, (_, deps) in pending.items() if all(d in done or d not in known for d in deps)]
            for s in ready[: jobs - len(running)]:
                args, _ = pending.pop(s)
                print(f">>> {s} {' '.join(args)}", flush=True)
                running[ex.submit(run, s, args, logs / f"{s}.log")] = s
            if not running:
                raise SystemExit(f"steps cannot start (unmet dependencies): {sorted(pending)}")
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                s = running.pop(fut)
                timings.append((s, fut.result()))
                done.add(s)
    return timings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", help="resume from this step name (e.g. run_ica_zoo)")
    ap.add_argument("--only", help="comma-separated step names to run (in pipeline order) and nothing else")
    ap.add_argument("--jobs", type=int, default=1, help="number of steps to run at once (default 1)")
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    args = ap.parse_args()

    names = [s for s, _, _ in STEPS] + [s for s, _ in FINAL]
    if args.list:
        for i, s in enumerate(names, 1):
            a = dict((n, x) for n, x, _ in STEPS).get(s, ())
            print(f"{i:2d}. {s} {' '.join(a)}")
        return
    for name in ([args.start] if args.start else []) + (args.only.split(",") if args.only else []):
        if name not in names:
            raise SystemExit(f"unknown step {name!r}; see --list")
    start = names.index(args.start) if args.start else 0
    only = set(args.only.split(",")) if args.only else set(names)

    def wanted(step: str) -> bool:
        return names.index(step) >= start and step in only

    t_all = time.time()
    main_steps = [st for st in STEPS if wanted(st[0])]
    final_steps = [st for st in FINAL if wanted(st[0])]
    if args.jobs > 1:
        timings = run_parallel(main_steps, args.jobs)
    else:
        timings = [(s, run(s, a)) for s, a, _ in main_steps]
    timings += [(s, run(s, a)) for s, a in final_steps]
    print(f"\nAll {len(timings)} steps complete in {(time.time() - t_all) / 3600:.2f} h.")
    for step, dt in timings:
        print(f"  {dt:7.0f}s  {step}")
    print("See results/ and paper/figures/.")


if __name__ == "__main__":
    main()
