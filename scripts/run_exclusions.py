"""Per-dataset exclusion accounting for the LOCO corpus.

For each source dataset this script reports the funnel from adapter-loaded (in-scope-chemistry)
cells to admitted benchmark cells, broken down by the reason each excluded cell was dropped, matching
exactly the filter in xchem.data.corpus.build_corpus (benchmark chemistry, observed EOL,
>= 100 cycles, cycle-10 and -100 Q(V) present, finite features, positive life).

Note on scope: out-of-scope chemistries are excluded UPSTREAM by each adapter's keep_chemistries
(the registry), so `n_loaded` counts in-scope-chemistry cells the adapter returned, not the raw
archive. Blended cathodes (e.g. Tongji3, NCM+NCA) are the exception: the adapter always returns them,
so they are counted here as their own exclusion reason rather than silently dropped. MATR is the
Severson-validated 124-cell set (its documented author-level exclusions are applied inside the
adapter). XJTU is not in the registry; a targeted diagnostic loads its archive with
keep_chemistries=None to show why none of its NMC cells is admitted.

Writes results/corpus_exclusions.csv; scripts/make_figures.py turns it into
results/exclusions_table.tex.

Usage: python scripts/run_exclusions.py
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from xchem.data.batterylife import load_batterylife_zip  # noqa: E402
from xchem.data.corpus import BL_DIR, REGISTRY, available_specs, load_corpus  # noqa: E402
from xchem.data.labels import PARTIAL_DISCHARGE_FRAC, compute_cycle_life, reference_capacity  # noqa: E402
from xchem.data.schema import BENCHMARK_CHEMISTRIES  # noqa: E402
from xchem.features.severson import FeatureConfig, extract_features  # noqa: E402

CFG = FeatureConfig(voltage_mode="normalised", grid_points=1000, early_cycle=10, late_cycle=100)
MIN_CYCLES = 100
REASONS = ["blend", "scope", "partial", "censored", "short", "eol_in_window", "curves", "features"]


def classify(cell) -> str:
    """Return 'admitted', or the FIRST gate the cell fails, in build_corpus order.

    Gates (mirror xchem.data.corpus.build_corpus):
      blend    -- blended cathode (e.g. NCM+NCA): not a single benchmark chemistry
      scope    -- chemistry not a benchmark chemistry
      partial  -- EOL not observed because the cell cycles a partial depth of discharge (initial
                  capacity below PARTIAL_DISCHARGE_FRAC of nameplate, flagged by the adapter)
      censored -- EOL not observed: the smoothed capacity never reaches 80% of initial (right-censored)
      short    -- fewer than MIN_CYCLES cycles (early window not fully present)
      eol_in_window -- end of life at or before cycle MIN_CYCLES: the cell is already dead inside the
                  observation window, so predicting its life from that window is not early prediction
      curves   -- missing the cycle-10 or cycle-100 Q(V) discharge curve
      features -- feature extraction fails, or non-finite features / non-positive life
    """
    if cell.chemistry == "blend":
        return "blend"
    if cell.chemistry not in BENCHMARK_CHEMISTRIES:
        return "scope"
    if not cell.eol_observed:
        if reference_capacity(cell) < PARTIAL_DISCHARGE_FRAC * cell.nominal_capacity_ah:
            return "partial"
        return "censored"
    if cell.n_cycles < MIN_CYCLES:
        return "short"
    if not cell.eol_after(MIN_CYCLES):
        return "eol_in_window"
    if CFG.early_cycle not in cell.qv_curves or CFG.late_cycle not in cell.qv_curves:
        return "curves"
    try:
        feats = extract_features(cell, CFG)
        cl = compute_cycle_life(cell)
    except (ValueError, KeyError):
        return "features"
    if not cl.observed or cl.cycles <= 0 or not np.all(np.isfinite(feats)):
        return "features"
    return "admitted"


def main() -> None:
    specs = available_specs()
    present_keys = {s.key for s in specs}
    print("available datasets:", sorted(present_keys))
    cells = load_corpus(specs=specs)
    print(f"loaded {len(cells)} in-scope cells across {len({c.lab for c in cells})} labs\n")

    funnel: dict[str, Counter] = defaultdict(Counter)
    for c in cells:
        funnel[c.lab][classify(c)] += 1

    rows = ["lab,key,n_loaded," + ",".join(f"dropped_{r}" for r in REASONS) + ",n_admitted,note"]
    print(f"{'lab':6s} {'loaded':>6s} " + " ".join(f"{r[:5]:>6s}" for r in REASONS) + f" {'admit':>6s}")
    total_admit = 0
    for s in REGISTRY:
        c = funnel.get(s.lab, Counter())
        loaded = sum(c.values())
        drops = [c.get(r, 0) for r in REASONS]
        admit = c.get("admitted", 0)
        total_admit += admit
        note = ""
        if s.key not in present_keys:
            note = "dataset file absent (not loaded)"
        elif loaded == 0:
            note = "no in-scope-chemistry cells returned by adapter"
        elif admit == 0:
            note = "all in-scope cells excluded"
        rows.append(f"{s.lab},{s.key},{loaded}," + ",".join(str(d) for d in drops) + f",{admit},{note}")
        print(f"{s.lab:6s} {loaded:6d} " + " ".join(f"{d:6d}" for d in drops) + f" {admit:6d}  {note}")

    (REPO / "results" / "corpus_exclusions.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"\ntotal admitted: {total_admit}")
    print("wrote results/corpus_exclusions.csv")

    # --- XJTU diagnostic: an NMC source kept off the registry because it contributes no admitted cell. ---
    xjtu_zip = BL_DIR / "XJTU.zip"
    if xjtu_zip.exists():
        raw = load_batterylife_zip(xjtu_zip, "XJTU", retain_cycles=(10, 100), keep_chemistries=None)
        chem_counts = Counter(c.chemistry for c in raw)
        nmc = [c for c in raw if c.chemistry == "NMC"]
        nmc_obs = sum(1 for c in nmc if c.eol_observed)
        nmc_ok = sum(1 for c in nmc if c.eol_observed and c.n_cycles >= MIN_CYCLES)
        print("\n--- XJTU diagnostic (keep_chemistries=None) ---")
        print(f"raw XJTU cells: {len(raw)}; chemistry distribution: {dict(chem_counts)}")
        print(f"XJTU NMC cells: {len(nmc)}; with observed EOL: {nmc_obs}; observed & >= {MIN_CYCLES} cyc: {nmc_ok}")
        print("This is why XJTU admits 0: see the counts above (chemistry naming and/or all "
              "right-censored / short cells).")


if __name__ == "__main__":
    main()
