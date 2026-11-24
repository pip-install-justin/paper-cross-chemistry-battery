"""Unified adapter for the BatteryLife-processed corpus (Tan et al., KDD 2025).

The BatteryLife team re-exported many public battery datasets into ONE uniform per-cell
pickle schema, hosted on Zenodo (record 19688272, CC-BY-4.0). We use their processed HUST,
Tongji, SNL, SDU, MICH and ISU-ILCC files so a SINGLE adapter covers six datasets instead of six
bespoke parsers -- far more reproducible, and it sidesteps the per-lab .mat/.csv quirks.

MATR is the exception: we keep our own raw-.mat adapter (src/xchem/data/matr.py) because it
is validated cell-for-cell against Severson's published Table 1 and anchors the correctness
gate. We do NOT use BatteryLife's labels anywhere -- we recompute cycle life ourselves from
the per-cycle discharge capacity (labels.py), so only their raw per-cycle series are trusted.

Per-cell pickle schema:
    {
      'cell_id': str,
      'cathode_material': 'LFP'|'NCA'|'NCM'|...,   'anode_material': 'graphite',
      'nominal_capacity_in_Ah': float,
      'max_voltage_limit_in_V': float, 'min_voltage_limit_in_V': float,
      'cycle_data': [ { 'cycle_number': int,
                        'current_in_A': [...], 'voltage_in_V': [...],
                        'charge_capacity_in_Ah': [...], 'discharge_capacity_in_Ah': [...],
                        'time_in_s': [...], 'temperature_in_C': [...] }, ... ],
      ...
    }
Discharge segment = points with current < 0; voltage runs high->low, discharge capacity
accumulates. Per-cycle scalar discharge capacity = max of discharge_capacity_in_Ah.
"""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

import numpy as np

from xchem.data.labels import N_REFERENCE_CYCLES, PARTIAL_DISCHARGE_FRAC, smooth_capacity
from xchem.data.schema import CellRecord, QVCurve

# Short cathode codes -> benchmark chemistry. Some datasets instead give the full chemical
# formula (e.g. XJTU: 'LiNi0.5Co0.2Mn0.3O2'), handled by element detection in _map_chemistry.
_CATHODE_MAP = {
    "LFP": "LFP",
    "NCA": "NCA",
    "NMC": "NMC",
    "NCM": "NMC",   # NCM and NMC are the same cathode family, different naming
    "LCO": "LCO",
}

_MIN_DISCHARGE_POINTS = 5   # a usable discharge segment needs at least this many samples


def _map_chemistry(cathode: str) -> str:
    """Map a cathode string (short code OR chemical formula) to a benchmark chemistry.

    A blended cathode (e.g. Tongji3: "42 wt.% Li(NiCoMn)O2 blended with 58 wt.% Li(NiCoAl)O2
    (NCM+NCA)") is not one benchmark chemistry and maps to "blend". It is detected first, because
    the substring search below would otherwise label it by whichever code it meets first.

    Element rules on the formula (checked in order, most specific first):
      * Fe                     -> LFP  (LiFePO4)
      * Al (with Ni/Co)        -> NCA  (LiNiCoAlO2)
      * Mn (with Ni/Co)        -> NMC  (LiNiCoMnO2 / NCM)
      * Co without Ni/Mn/Al/Fe -> LCO  (LiCoO2)
    Anything else -> "other" (loads but is not benchmark-eligible).
    """
    if cathode is None:
        return "other"
    s = str(cathode).strip()
    su = s.upper()
    code = _CATHODE_MAP.get(su)
    if code:
        return code
    families = {v for k, v in _CATHODE_MAP.items() if k in su}
    if "BLEND" in su or "+" in su or len(families) > 1:
        return "blend"
    # short code with a suffix, e.g. "NMC_532", "NCM523"
    for k, v in _CATHODE_MAP.items():
        if k in su:
            return v
    # element detection on a chemical formula
    has = lambda el: el in s  # noqa: E731  (element symbols are case-sensitive)
    if has("Fe"):
        return "LFP"
    if has("Al") and (has("Ni") or has("Co")):
        return "NCA"
    if has("Mn") and (has("Ni") or has("Co")):
        return "NMC"
    if has("Co") and not (has("Ni") or has("Mn") or has("Al") or has("Fe")):
        return "LCO"
    return "other"


def _discharge_segment(cycle: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(voltage, discharge_capacity) for the discharge portion of one cycle, or None."""
    I = np.asarray(cycle["current_in_A"], dtype=float)
    V = np.asarray(cycle["voltage_in_V"], dtype=float)
    Qd = np.asarray(cycle["discharge_capacity_in_Ah"], dtype=float)
    if I.size == 0 or not (I.shape == V.shape == Qd.shape):
        return None
    mask = (I < 0) & np.isfinite(V) & np.isfinite(Qd)
    if mask.sum() < _MIN_DISCHARGE_POINTS:
        return None
    return V[mask], Qd[mask]


def _scalar_discharge_capacity(cycle: dict) -> float:
    """Total discharge capacity for one cycle = max accumulated discharge capacity."""
    Qd = np.asarray(cycle["discharge_capacity_in_Ah"], dtype=float)
    Qd = Qd[np.isfinite(Qd)]
    return float(np.max(Qd)) if Qd.size else float("nan")


def _load_pickle(raw: bytes, lab: str, retain_cycles: tuple[int, ...]) -> CellRecord | None:
    obj = pickle.loads(raw)
    chem = _map_chemistry(obj.get("cathode_material", ""))
    nominal = float(obj.get("nominal_capacity_in_Ah") or 0.0)
    v_max = obj.get("max_voltage_limit_in_V")
    v_min = obj.get("min_voltage_limit_in_V")
    if nominal <= 0 or v_max is None or v_min is None or not (v_max > v_min):
        return None

    cycles = obj.get("cycle_data", [])
    idx_list, cap_list = [], []
    curves: dict[int, QVCurve] = {}
    last_idx = 0
    for cyc in cycles:
        cnum = int(cyc["cycle_number"])
        if cnum <= last_idx:  # enforce strictly increasing; skip out-of-order/dup cycles
            continue
        cap = _scalar_discharge_capacity(cyc)
        if not np.isfinite(cap) or cap <= 0:
            continue
        idx_list.append(cnum)
        cap_list.append(cap)
        last_idx = cnum
        if cnum in retain_cycles:
            seg = _discharge_segment(cyc)
            if seg is not None:
                v_seg, q_seg = seg
                curves[cnum] = QVCurve(capacity_ah=q_seg, voltage_v=v_seg)

    if len(idx_list) < 2:
        return None

    cycle_index = np.asarray(idx_list, dtype=int)
    disch = np.asarray(cap_list, dtype=float)

    # Observed EOL is defined relative to the cell's own INITIAL capacity (median of first
    # cycles), the field-standard reference, and requires the smoothed capacity to fall to
    # 80% of it within the recorded data. Two exclusions, both extrapolation-free:
    #   * right-censored cells (never reach 80% of their own initial, e.g. most Sandia LFP);
    #   * partial-discharge / partial-SOC cells, whose initial capacity is far below nameplate
    #     (e.g. SNL 20-80% / 40-60% SOC), for which a full-discharge cycle-life label is not
    #     meaningful -- detected as initial < PARTIAL_DISCHARGE_FRAC * nameplate.
    ref = float(np.median(disch[:min(N_REFERENCE_CYCLES, disch.size)]))
    is_partial = ref < PARTIAL_DISCHARGE_FRAC * nominal
    smoothed = smooth_capacity(disch)
    fades = bool(np.min(smoothed) <= 0.80 * ref)
    eol_observed = fades and not is_partial

    cell_id = f"{lab}/{obj.get('cell_id', 'unknown')}"
    return CellRecord(
        cell_id=cell_id,
        chemistry=chem,  # type: ignore[arg-type]
        lab=lab,
        nominal_capacity_ah=nominal,
        v_min_v=float(v_min),
        v_max_v=float(v_max),
        cycle_index=cycle_index,
        discharge_capacity_ah=disch,
        qv_curves=curves,
        eol_observed=eol_observed,
        reported_cycle_life=None,  # we recompute from capacity; never trust their label
        extra={"cathode_raw": obj.get("cathode_material"),
               "anode": obj.get("anode_material")},
    )


def load_batterylife_zip(
    zip_path: str | Path,
    lab: str,
    *,
    retain_cycles: tuple[int, ...] = (10, 100),
    keep_chemistries: tuple[str, ...] | None = None,
) -> list[CellRecord]:
    """Load every cell from a BatteryLife-processed dataset zip.

    Args:
        zip_path: path to e.g. Tongji.zip / SNL.zip / HUST.zip.
        lab: the laboratory/source label to stamp on every cell (e.g. "TJU", "SNL").
        retain_cycles: cycles to keep full Q(V) discharge curves for.
        keep_chemistries: if given, only cells of these chemistries are returned (others are
            dropped at load). Use e.g. ("NCA","NMC") to exclude a source's LFP cells. Blended
            cathodes are always returned, so the exclusion accounting can count them; the
            benchmark gate never admits them.

    Returns:
        List of CellRecords. Cells with an unusable format are skipped (not raised).
    """
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"missing {zip_path}; download it first (scripts/download_data.py)")

    records: list[CellRecord] = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.endswith(".pkl"):
                continue
            try:
                rec = _load_pickle(z.read(name), lab, retain_cycles)
            except Exception:
                rec = None
            if rec is None:
                continue
            if (keep_chemistries is not None and rec.chemistry not in keep_chemistries
                    and rec.chemistry != "blend"):
                continue
            records.append(rec)
    return records
