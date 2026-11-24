# Cross-chemistry transfer of early-cycle battery life prediction

Early-cycle life prediction is accurate within one lithium-ion chemistry. This repository
provides a reproducible leave-one-chemistry-out (LOCO) benchmark that asks whether it transfers to
a chemistry absent from training, with no labels from that chemistry. The benchmark holds out LFP,
NMC and NCA in turn over 514 cells from seven laboratories (nine chemistry-laboratory groups). It
compares the Severson Delta-Q(V) features with incremental-capacity (dQ/dV) features, and empirical
risk minimization with six domain-generalization objectives, simple baselines and four raw-curve
deep models. It splits each model's error into a level part and a ranking part, and prices
chemistry-blind intake grading with a decision-cost layer. The code downloads the public datasets,
builds the corpus, runs every model and analysis, and regenerates every result file, table and
figure.

## Citation

If you use this benchmark, please cite the archived release
([doi:10.5281/zenodo.24601956](https://doi.org/10.5281/zenodo.24601956); citation metadata in
[CITATION.cff](CITATION.cff)) and the datasets listed in [docs/DATASETS.md](docs/DATASETS.md).

## Install

Python 3.12. The pinned versions in `requirements.txt` are the environment that produced the
reported results (it pulls the CUDA 12.6 build of PyTorch from the PyTorch package index).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

On Windows, create the virtual environment at a short path (for example `C:\venvs\xchem`): a deeply
nested one can exceed the 260-character path limit while installing PyTorch. A CUDA GPU is used
when available; the neural models also train on the CPU, more slowly.

## Data

About 24 GB of public data from two releases: the MATR/Severson data (data.matr.io) and the
processed BatteryLife release on Zenodo (doi:10.5281/zenodo.19688272). Nothing is redistributed
here. The downloader fetches each file from its official source and verifies its checksum:

```bash
./reproduce.sh data
```

[docs/DATASETS.md](docs/DATASETS.md) lists every file with its size, checksum, licence and the
publication to cite, and states the cell-admission rules.

## Reproduce

`reproduce.sh` is the single entry point (it calls `scripts/run_all.py`, which holds every step's
arguments, including 5 seeds, 0 to 4, for every seeded step):

```bash
./reproduce.sh test      # unit tests, no data needed
./reproduce.sh smoke     # tests, corpus build, correctness gate and the fast deterministic steps,
                         # compared exactly against the released results
JOBS=8 ./reproduce.sh all   # every step; JOBS runs independent steps in parallel
```

The pipeline first rebuilds the corpus and reproduces the in-distribution result of Severson et
al. (2019) on the 124 MATR cells. That step is a correctness gate: the pipeline stops if it fails.
Every step overwrites its files in `results/` and `paper/figures/`; to check a rerun against the
released files, copy `results/` aside first and run
`python scripts/compare_results.py <copy> results/`. Without bash (for example on Windows), run
`python scripts/run_all.py` directly; `--list` shows the steps and `--only` runs a subset.

| Item | Command | Output |
|---|---|---|
| Figure 1, LOCO MAPE per chemistry and method | `./reproduce.sh fig1` | `paper/figures/loco_bars.pdf` |
| Figure 2, incremental-capacity result | `./reproduce.sh fig2` | `paper/figures/ica_result.pdf` |
| Figure 3, feature correlations per group | `./reproduce.sh fig3` | `paper/figures/feature_transfer_by_group.pdf`, `results/feature_transfer_by_group.csv` |
| Figure 4, cost of chemistry shift | `./reproduce.sh fig4` | `paper/figures/decision_cost.pdf`, `results/decision_cost.csv`, `results/decision_cost.json` |
| Figure 5, label-free transfer screening | `./reproduce.sh fig5` | `paper/figures/trust_gate.pdf`, `results/trust_gate.json`, `results/trust_pairs.csv` |
| Figure 6, value of information | `./reproduce.sh fig6` | `paper/figures/voi.pdf`, `results/voi.json`, `results/voi.csv` |
| Table 1, corpus | `./reproduce.sh table1` | `results/corpus_summary.csv` |
| Table 2, LOCO MAPE and Wilcoxon tests | `./reproduce.sh table2` | `results/loco_table.tex`, `results/loco_summary.csv`, `results/significance.csv` |
| Table 3, raw-curve models | `./reproduce.sh table3` | `results/raw_curve_table.tex`, `results/raw_curve_loco.csv`, `results/equivalence.csv` |
| Table 4, level versus ranking | `./reproduce.sh table4` | `results/level_table.tex`, `results/metric_decomposition.csv` |
| Table 5, models by feature set | `./reproduce.sh table5` | `results/ica_table.tex`, `results/ica_zoo.csv` |
| Table 6, result files per section | (a list) | n/a |
| Table 7, MAPE, RMSE and MAE | `./reproduce.sh table7` | `results/error_metrics_table.tex` |
| Table 8, grading-cost parameters | (parameters) | set in `src/xchem/econ/cost.py` |
| Table 9, with and without the clip | `./reproduce.sh table9` | `results/unclipped.csv` |
| Table 10, per-laboratory breakdown | `./reproduce.sh table10` | `results/fold_breakdown.csv`, `results/ica_bias_rank.csv` |
| Table 11, exclusion funnel | `./reproduce.sh table11` | `results/exclusions_table.tex`, `results/corpus_exclusions.csv` |
| Table 12, cycling conditions | `./reproduce.sh table12` | `results/conditions_table.tex`, `results/conditions.csv` |
| Numbers in the text | `./reproduce.sh all` | the files listed per section in Table 6; quantities derived from them (differences, shares, counts) in `results/derived_numbers.csv` |

## Hardware, runtime and expected agreement

The reported results come from one full run on Linux with an NVIDIA RTX 4080 SUPER, Python 3.12 and
PyTorch 2.13.0+cu126; `results/environment.json` records that environment. On a 48-core machine with
the same GPU model, `JOBS=24 ./reproduce.sh all` takes about 1.1 hours and `./reproduce.sh smoke`
about 10 minutes, most of it the corpus build. Downloading the data can take an hour, most of it the
10 GB ISU-ILCC archive, which Zenodo serves over a single connection. The longest pipeline steps are
the leave-one-group-out run, the incremental-capacity model comparison and the penalty-weight sweep.

Expected agreement: a full rerun from a fresh environment on a second machine with the same GPU
model reproduced every result file byte for byte except the raw-curve deep models, whose GPU
training is not bit-deterministic. Only the 1D-CNN moved, by 0.1 MAPE points on average, and no test
outcome changed. Across different GPU models the deep models can differ by up to about 2 MAPE
points. `results/environment.json` always differs from the released copy, since it records the
machine it runs on.

## Repository layout

```
src/xchem/data/       dataset loaders, the canonical cell record, end-of-life labels, the corpus
src/xchem/features/   Delta-Q(V) and incremental-capacity features
src/xchem/models/     elastic net, MLP, DANN, Deep CORAL, IRM, V-REx, GroupDRO, MixStyle, raw-curve models
src/xchem/eval/       leave-one-chemistry/group-out folds, metrics, feature-correlation map
src/xchem/econ/       grading-decision cost layer
src/xchem/trust/      label-free transfer-screening signals
scripts/              one script per analysis; run_all.py runs them in order
results/              every result file behind the reported numbers and tables
paper/figures/        the figures
tests/                unit tests for loaders, labels, features, metrics, models and cost layer
```

## Licence

Code: MIT ([LICENSE](LICENSE)). Results and figures: CC BY 4.0
([LICENSE-results.md](LICENSE-results.md)). The datasets keep their own licences
([docs/DATASETS.md](docs/DATASETS.md)).
