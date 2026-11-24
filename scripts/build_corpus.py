"""Build the unified corpus and write a summary table.

Loads every available dataset, filters to benchmark-eligible cells, extracts the normalised
cross-chemistry feature set, and writes:
  * results/corpus_summary.csv  -- per (chemistry, lab) cell counts + life stats
  * results/corpus_features.npz -- cached X, y, chemistry, lab, cell_ids (so experiments
                                   don't re-parse the multi-GB sources every run)

Usage: python scripts/build_corpus.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import available_specs, build_corpus, load_corpus  # noqa: E402
from xchem.features.severson import FeatureConfig  # noqa: E402

CFG = FeatureConfig(voltage_mode="normalised", grid_points=1000, early_cycle=10, late_cycle=100)


def main() -> None:
    specs = available_specs()
    print("available datasets:", [s.key for s in specs])
    if not specs:
        raise SystemExit("no datasets present. Run scripts/download_data.py first.")

    cells = load_corpus(specs=specs)
    print(f"loaded {len(cells)} raw cells")

    corpus = build_corpus(cells, CFG)
    print(f"benchmark-eligible with features: {len(corpus)} cells\n")

    # Per (chemistry, lab) summary
    stats = defaultdict(list)
    for i in range(len(corpus)):
        stats[(corpus.chemistry[i], corpus.lab[i])].append(corpus.y[i])

    rows = ["chemistry,lab,n_cells,life_min,life_median,life_max"]
    print(f"{'chemistry':10s} {'lab':6s} {'n':>4s}  {'min':>6s} {'median':>7s} {'max':>6s}")
    for (chem, lab) in sorted(stats):
        lives = np.array(stats[(chem, lab)])
        print(f"{chem:10s} {lab:6s} {len(lives):4d}  {lives.min():6.0f} "
              f"{np.median(lives):7.0f} {lives.max():6.0f}")
        rows.append(f"{chem},{lab},{len(lives)},{lives.min():.0f},"
                    f"{np.median(lives):.0f},{lives.max():.0f}")

    print("\nby chemistry (all labs):")
    for chem in ("LFP", "NMC", "NCA"):
        m = corpus.chemistry == chem
        n_labs = len(set(corpus.lab[m]))
        print(f"  {chem}: {int(m.sum())} cells across {n_labs} lab(s)")

    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "results" / "corpus_summary.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    np.savez_compressed(
        REPO / "results" / "corpus_features.npz",
        X=corpus.X, y=corpus.y, chemistry=corpus.chemistry, lab=corpus.lab,
        cell_ids=corpus.cell_ids, feature_names=np.array(corpus.feature_names),
        label_source=corpus.label_source,
    )
    print("\nwrote results/corpus_summary.csv and results/corpus_features.npz")


if __name__ == "__main__":
    main()
