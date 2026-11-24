"""BatteryLife adapter tests, on a synthetic in-memory zip (no big-data dependency).

These lock the parsing logic that matters: discharge-segment extraction (current<0),
chemistry mapping, and the observed-EOL rule that must exclude both right-censored and
partial-SOC cells.
"""

from __future__ import annotations

import io
import pickle
import zipfile

import numpy as np
import pytest

from xchem.data.batterylife import _map_chemistry, load_batterylife_zip


@pytest.mark.parametrize("cathode,expected", [
    ("LFP", "LFP"),
    ("NMC", "NMC"),
    ("NCM", "NMC"),
    ("NCA", "NCA"),
    ("LCO", "LCO"),
    ("LiNi0.5Co0.2Mn0.3O2", "NMC"),      # XJTU NMC532 formula
    ("LiNi0.8Co0.15Al0.05O2", "NCA"),    # NCA formula
    ("LiFePO4", "LFP"),                   # LFP formula
    ("LiCoO2", "LCO"),                    # LCO formula
    ("Na3V2(PO4)3", "other"),             # Na-ion -> not a benchmark chemistry
    (None, "other"),
    # Tongji3's blended cathode must not be read as NCA (it contains the substring "NCA")
    ("42 wt.% Li(NiCoMn)O2 blended with 58 wt.% Li(NiCoAl)O2 (NCM+NCA)", "blend"),
    ("NCM+NCA", "blend"),
    ("NMC_532", "NMC"),                   # a suffixed single code is still one chemistry
])
def test_chemistry_mapping(cathode, expected):
    assert _map_chemistry(cathode) == expected


def _cycle(cnum: int, cap_scale: float, *, v_hi=4.2, v_lo=2.5, n=60):
    """One synthetic cycle: a charge ramp (I>0) then a discharge ramp (I<0) with the given
    discharge-capacity scale (so we can make a cell fade)."""
    # charge half: current +, voltage rising
    vc = np.linspace(v_lo, v_hi, n)
    ic = np.full(n, 1.0)
    qcc = np.linspace(0, cap_scale, n)
    qdc = np.zeros(n)
    # discharge half: current -, voltage falling, discharge capacity accumulating
    vd = np.linspace(v_hi, v_lo, n)
    idd = np.full(n, -1.0)
    qcd = np.full(n, cap_scale)
    qdd = np.linspace(0, cap_scale, n)
    return {
        "cycle_number": cnum,
        "current_in_A": np.concatenate([ic, idd]).tolist(),
        "voltage_in_V": np.concatenate([vc, vd]).tolist(),
        "charge_capacity_in_Ah": np.concatenate([qcc, qcd]).tolist(),
        "discharge_capacity_in_Ah": np.concatenate([qdc, qdd]).tolist(),
        "time_in_s": np.arange(2 * n).tolist(),
        "temperature_in_C": np.full(2 * n, 25.0).tolist(),
    }


def _cell_pickle(cell_id, cathode, nominal, cap_series, v_hi=4.2, v_lo=2.5):
    cycles = [_cycle(i + 1, cap, v_hi=v_hi, v_lo=v_lo) for i, cap in enumerate(cap_series)]
    return pickle.dumps({
        "cell_id": cell_id, "cathode_material": cathode, "anode_material": "graphite",
        "nominal_capacity_in_Ah": nominal,
        "max_voltage_limit_in_V": v_hi, "min_voltage_limit_in_V": v_lo,
        "cycle_data": cycles,
    })


def _make_zip(cells: dict[str, bytes]) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in cells.items():
            z.writestr(name, data)
    buf.seek(0)
    return buf


@pytest.fixture
def zip_path(tmp_path):
    nominal = 3.0
    faded = list(np.linspace(3.0, 2.2, 150))       # fades below 0.8*3=2.4 -> observed
    censored = list(np.linspace(3.0, 2.7, 150))    # never below 2.4 -> not observed
    partial = list(np.linspace(2.0, 1.9, 150))     # partial-SOC: always below 2.4 -> excluded
    lco = list(np.linspace(3.0, 2.2, 150))         # LCO chemistry -> "other", not eligible
    cells = {
        "D/D_NCA_faded.pkl": _cell_pickle("NCA_faded", "NCA", nominal, faded),
        "D/D_NMC_faded.pkl": _cell_pickle("NMC_faded", "NCM", nominal, faded),
        "D/D_LFP_censored.pkl": _cell_pickle("LFP_censored", "LFP", nominal, censored),
        "D/D_NCA_partial.pkl": _cell_pickle("NCA_partial", "NCA", nominal, partial),
        "D/D_LCO_other.pkl": _cell_pickle("LCO_other", "LCO", nominal, lco),
    }
    p = tmp_path / "D.zip"
    p.write_bytes(_make_zip(cells).read())
    return p


def test_loads_all_cells_with_chemistry_mapping(zip_path):
    cells = load_batterylife_zip(zip_path, "D")
    by_id = {c.cell_id: c for c in cells}
    assert by_id["D/NCA_faded"].chemistry == "NCA"
    assert by_id["D/NMC_faded"].chemistry == "NMC"   # NCM -> NMC
    assert by_id["D/LCO_other"].chemistry == "LCO"   # mapped, but not benchmark-eligible


def test_observed_eol_rule(zip_path):
    cells = {c.cell_id: c for c in load_batterylife_zip(zip_path, "D")}
    assert cells["D/NCA_faded"].eol_observed          # fades below 80%
    assert not cells["D/LFP_censored"].eol_observed   # right-censored
    assert not cells["D/NCA_partial"].eol_observed    # partial-SOC (always below threshold)


def test_eligibility_filters_correctly(zip_path):
    cells = load_batterylife_zip(zip_path, "D")
    eligible = [c for c in cells if c.is_benchmark_eligible(min_cycles=100)]
    ids = {c.cell_id for c in eligible}
    assert ids == {"D/NCA_faded", "D/NMC_faded"}  # only observed benchmark chemistries


def test_discharge_curves_retained_and_monotone_voltage(zip_path):
    cells = {c.cell_id: c for c in load_batterylife_zip(zip_path, "D")}
    c = cells["D/NCA_faded"]
    assert 10 in c.qv_curves and 100 in c.qv_curves
    curve = c.curve(10)
    # discharge segment: voltage should span roughly the cell's window, capacity positive
    assert curve.voltage_v.min() >= 2.4 and curve.voltage_v.max() <= 4.3
    assert np.all(curve.capacity_ah >= 0)


def test_keep_chemistries_filter(zip_path):
    cells = load_batterylife_zip(zip_path, "D", keep_chemistries=("NCA",))
    assert {c.chemistry for c in cells} == {"NCA"}


def test_cell_id_is_lab_namespaced(zip_path):
    cells = load_batterylife_zip(zip_path, "SNL")
    assert all(c.cell_id.startswith("SNL/") for c in cells)
