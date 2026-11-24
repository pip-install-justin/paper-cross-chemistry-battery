"""MATR / Severson (Toyota-MIT-Stanford) 124-cell LFP adapter.

Converts the three batch .mat files into canonical CellRecords, reproducing the exact
124-cell corpus of Severson et al. (2019). The reconstruction (exclusions + the batch1/
batch2 continuation merge) follows the authors' own `LoadData.m` / `Load Data.ipynb`
(see docs/DATASETS.md).

The .mat files are MATLAB v7.3 (HDF5). Per cell the useful fields are:
  * batch/cycle_life[i]     -> scalar cycle life (we recompute our own label too)
  * batch/Vdlin[i]          -> 1000-pt voltage grid, 3.5 -> 2.0 V (descending)
  * batch/summary[i]        -> per-cycle scalars incl. QDischarge, IR, chargetime, cycle
  * batch/cycles[i].Qdlin   -> per-cycle 1000-pt discharge capacity on the Vdlin grid
Delta-Q(100-10)(V) uses Qdlin at cycles 10 and 100 directly -- Severson's own spline
interpolation, so the reproduction does not depend on our interpolation.

The batch1/batch2 merge trap
----------------------------
Five batch2 cells are CONTINUATIONS of five batch1 cells (the test was paused and resumed
in a later batch). Their cycles must be appended to the batch1 cell with cycle indices
continued, and the standalone batch2 entries dropped. Getting this wrong silently corrupts
both the label and the fade features for those cells. The mapping and appended cycle counts
are taken from the authors' code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xchem.data.schema import CellRecord, QVCurve

LAB = "MATR"
CHEMISTRY = "LFP"
NOMINAL_CAPACITY_AH = 1.1   # A123 APR18650M1A
V_MIN, V_MAX = 2.0, 3.5     # Severson LFP window (read Vdlin from file to confirm)

# The three core batches, in canonical order.
BATCH_FILES = {
    "batch1": "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "batch2": "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "batch3": "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}

# --- Exclusions, from the authors' LoadData.m (see docs/DATASETS.md) ---
# batch1 cells that never reach 80% / are removed.
BATCH1_EXCLUDE = {8, 10, 12, 13, 22}
# batch2 continuation cells: these are the SECOND halves of batch1 cells; after merging we
# drop the standalone batch2 entry. Mapping batch2_index -> batch1_index.
BATCH2_CONTINUATION = {7: 0, 8: 1, 9: 2, 15: 3, 16: 4}
# Cycles the authors add to those five batch1 cells' cycle_life (Load Data.ipynb: batch1_keys
# b1c0-b1c4, add_len = [662, 981, 1060, 208, 482]), giving published lives 1852, 2160, 2237, 1434
# and 1709. Without this the labels stop where batch1 paused. Mapping batch1_index -> cycles.
BATCH1_ADDED_LIFE = {0: 662, 1: 981, 2: 1060, 3: 208, 4: 482}
# batch3 noisy channels removed.
BATCH3_EXCLUDE = {37, 2, 23, 32, 42, 43}


def _read_batch(path: Path, retain_cycles: tuple[int, ...]) -> list[dict]:
    """Read one batch .mat into a list of raw per-cell dicts (not yet CellRecords).

    Each dict: {barcode, cycle_life, vdlin, cycle_idx (all), qd (all, scalar),
                curves {cycle -> (cap, volt)} for retain_cycles present}.
    """
    import h5py

    out: list[dict] = []
    with h5py.File(path, "r") as f:
        b = f["batch"]
        n = b["summary"].shape[0]
        for i in range(n):
            summ = f[b["summary"][i, 0]]
            qd = np.asarray(summ["QDischarge"]).ravel().astype(float)
            cyc_num = np.asarray(summ["cycle"]).ravel().astype(float)
            vdlin = np.asarray(f[b["Vdlin"][i, 0]]).ravel().astype(float)
            cl = float(np.asarray(f[b["cycle_life"][i, 0]]).ravel()[0])

            # Per-cycle Qdlin curves for the retained cycles (1-based cycle numbers).
            cyc_group = f[b["cycles"][i, 0]]
            qdlin_refs = cyc_group["Qdlin"]
            n_curve_cycles = qdlin_refs.shape[0]
            curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for c in retain_cycles:
                pos = c - 1  # cycle c is at 0-based position c-1
                if 0 <= pos < n_curve_cycles:
                    qv = np.asarray(f[qdlin_refs[pos, 0]]).ravel().astype(float)
                    if qv.shape == vdlin.shape:
                        curves[c] = (qv, vdlin.copy())

            out.append({
                "barcode_index": i,
                "cycle_life": cl,
                "vdlin": vdlin,
                "cycle_idx": cyc_num.astype(int),
                "qd": qd,
                "curves": curves,
            })
    return out


def _clean_series(cycle_idx: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop the leading cycle-0 / zero-capacity summary rows the dataset sometimes carries,
    and enforce strictly-increasing cycle indices."""
    # The summary arrays start at cycle 1 but the first QDischarge entry is often 0 (a
    # pre-cycle placeholder). Keep only cycles with a positive index and finite capacity.
    keep = (cycle_idx >= 1) & np.isfinite(qd) & (qd > 0)
    ci, q = cycle_idx[keep], qd[keep]
    # De-duplicate any repeated indices, keeping the first.
    _, first = np.unique(ci, return_index=True)
    first.sort()
    return ci[first], q[first]


def load_matr(data_dir: str | Path, *, retain_cycles: tuple[int, ...] = (10, 100)) -> list[CellRecord]:
    """Load the MATR corpus into canonical CellRecords (the reconstructed 124 cells).

    Args:
        data_dir: directory containing the three batch .mat files (e.g. data/matr).
        retain_cycles: which cycles to keep full Q(V) curves for (default {10, 100}).

    Returns:
        List of CellRecords, LFP chemistry, lab "MATR".
    """
    data_dir = Path(data_dir)
    for name in BATCH_FILES.values():
        if not (data_dir / name).exists():
            raise FileNotFoundError(
                f"missing {name} in {data_dir}. Run: python scripts/download_data.py --dataset matr"
            )

    raw = {k: _read_batch(data_dir / v, retain_cycles) for k, v in BATCH_FILES.items()}

    records: list[CellRecord] = []

    # --- batch1, with continuations from batch2 appended ---
    for i, cell in enumerate(raw["batch1"]):
        if i in BATCH1_EXCLUDE:
            continue
        ci, qd = _clean_series(cell["cycle_idx"], cell["qd"])
        curves = dict(cell["curves"])

        # Append the continuation batch2 cell, if this batch1 cell has one.
        cont_b2 = next((b2 for b2, b1 in BATCH2_CONTINUATION.items() if b1 == i), None)
        if cont_b2 is not None and cont_b2 < len(raw["batch2"]):
            b2cell = raw["batch2"][cont_b2]
            ci2, qd2 = _clean_series(b2cell["cycle_idx"], b2cell["qd"])
            # Continue cycle numbering after batch1's last cycle.
            offset = int(ci[-1])
            ci2_shift = ci2 + offset
            ci = np.concatenate([ci, ci2_shift])
            qd = np.concatenate([qd, qd2])
            # Continuation curves would land at shifted indices > 100, past our window; the
            # early-cycle curves (10, 100) always come from the batch1 head, so we keep those.

        # The raw batch1 cycle_life of a continued cell holds only the batch1 segment (the test
        # was paused there, not at end of life). Severson's published life adds the continuation
        # length, exactly as the authors' Load Data.ipynb does (BATCH1_ADDED_LIFE).
        life = cell["cycle_life"] + (BATCH1_ADDED_LIFE[i] if cont_b2 is not None else 0)
        records.append(_build_record(f"MATR/b1c{i}", ci, qd, curves, cell["vdlin"],
                                     reported_life=life))

    # --- batch2, excluding the continuation cells (already merged) ---
    for i, cell in enumerate(raw["batch2"]):
        if i in BATCH2_CONTINUATION:
            continue
        ci, qd = _clean_series(cell["cycle_idx"], cell["qd"])
        records.append(_build_record(f"MATR/b2c{i}", ci, qd, dict(cell["curves"]),
                                     cell["vdlin"], reported_life=cell["cycle_life"]))

    # --- batch3, excluding noisy channels ---
    for i, cell in enumerate(raw["batch3"]):
        if i in BATCH3_EXCLUDE:
            continue
        ci, qd = _clean_series(cell["cycle_idx"], cell["qd"])
        records.append(_build_record(f"MATR/b3c{i}", ci, qd, dict(cell["curves"]),
                                     cell["vdlin"], reported_life=cell["cycle_life"]))

    return records


def _build_record(
    cell_id: str,
    cycle_idx: np.ndarray,
    qd: np.ndarray,
    curves: dict[int, tuple[np.ndarray, np.ndarray]],
    vdlin: np.ndarray,
    *,
    reported_life: float | None = None,
) -> CellRecord:
    qv = {int(c): QVCurve(capacity_ah=cap, voltage_v=volt) for c, (cap, volt) in curves.items()}
    v_min = float(min(V_MIN, np.min(vdlin)))
    v_max = float(max(V_MAX, np.max(vdlin)))
    # A MATR cell reaches EOL within the data by construction (cells that never fade are in
    # the exclusion list), so eol_observed=True; the label layer re-checks the crossing.
    reported = None
    if reported_life is not None and np.isfinite(reported_life) and reported_life > 0:
        reported = float(reported_life)
    return CellRecord(
        cell_id=cell_id,
        chemistry=CHEMISTRY,
        lab=LAB,
        nominal_capacity_ah=NOMINAL_CAPACITY_AH,
        v_min_v=v_min,
        v_max_v=v_max,
        cycle_index=cycle_idx.astype(int),
        discharge_capacity_ah=qd.astype(float),
        qv_curves=qv,
        eol_observed=True,
        reported_cycle_life=reported,
    )
