#!/usr/bin/env bash
# Single entry point for reproducing the reported results.
#
#   ./reproduce.sh data           download every dataset (about 24 GB) and verify checksums
#   ./reproduce.sh test           unit tests (no data needed)
#   ./reproduce.sh smoke          tests, corpus + correctness gate, and the fast deterministic steps,
#                                 compared exactly against the released results (about 10 min)
#   ./reproduce.sh all            every step (set JOBS=8 to run independent steps in parallel)
#   ./reproduce.sh fig1 ... fig6  one figure
#   ./reproduce.sh table1 ... table12   one table (tables 6 and 8 list files and parameters only)
#   ./reproduce.sh numbers        quantities derived from other result files
#
# Set PYTHON to choose the interpreter (default: python).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
JOBS="${JOBS:-1}"

steps() { "$PY" scripts/run_all.py --only "$1"; }

corpus() {
  if [ ! -f results/corpus_features.npz ]; then
    steps build_corpus,reproduce_severson
  fi
}

case "${1:-}" in
  data)
    "$PY" scripts/download_data.py --dataset matr
    for k in hust tongji snl xjtu sdu mich isu; do "$PY" scripts/download_data.py --batterylife "$k"; done
    ;;
  test)
    "$PY" -m pytest
    ;;
  smoke)
    "$PY" -m pytest
    ref="$(mktemp -d)"
    cp results/*.csv results/*.json results/*.tex "$ref/"
    steps build_corpus,reproduce_severson,run_significance,run_equivalence,run_within_chem,run_decision_cost,run_decision_robustness,run_metric_decomposition,make_figures,derived_numbers
    "$PY" scripts/compare_results.py "$ref" results
    ;;
  all)        "$PY" scripts/run_all.py --jobs "$JOBS" ;;
  fig1)       corpus; steps run_experiment,make_figures ;;
  fig2)       corpus; steps make_ica_figure ;;
  fig3)       corpus; steps run_ablations,make_figures ;;
  fig4)       corpus; steps run_experiment,run_within_chem,run_decision_cost ;;
  fig5)       corpus; steps run_trust_gate ;;
  fig6)       corpus; steps run_voi ;;
  table1)     steps build_corpus ;;
  table2)     corpus; steps run_experiment,run_significance,make_figures ;;
  table3)     corpus; steps run_raw_curve,run_equivalence ;;
  table4)     corpus; steps run_ica_zoo,run_metric_decomposition,make_figures ;;
  table5)     corpus; steps run_ica_zoo,make_figures ;;
  table7)     corpus; steps run_experiment,make_figures ;;
  table9)     corpus; steps run_unclipped ;;
  table10)    corpus; steps run_fold_breakdown,run_ica_bias_rank ;;
  table11)    corpus; steps run_exclusions,make_figures ;;
  table12)    corpus; steps run_conditions ;;
  numbers)    corpus; steps derived_numbers ;;
  *)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
