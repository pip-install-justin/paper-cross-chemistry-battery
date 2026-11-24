"""Label + schema tests.

These guard the errors that would silently corrupt every y in the benchmark: a units
mismatch, a noisy dip ending a cell early, and -- the one that matters most for label integrity --
extrapolated labels leaking in as if observed.
"""

from __future__ import annotations

import numpy as np
import pytest

from xchem.data.labels import compute_cycle_life, smooth_capacity
from xchem.data.schema import CellRecord


def _cell(
    caps: list[float],
    *,
    nominal: float = 1.1,
    cell_id: str = "MATR/test",
    chemistry: str = "LFP",
    lab: str = "MATR",
    v_min: float = 2.0,
    v_max: float = 3.6,
    eol_observed: bool = True,
) -> CellRecord:
    """Build a CellRecord from a list of per-cycle discharge capacities. Labelling uses only
    the scalar discharge series, so no Q(V) curves are retained here."""
    n = len(caps)
    return CellRecord(
        cell_id=cell_id,
        chemistry=chemistry,
        lab=lab,
        nominal_capacity_ah=nominal,
        v_min_v=v_min,
        v_max_v=v_max,
        cycle_index=np.arange(1, n + 1, dtype=int),
        discharge_capacity_ah=np.array(caps, dtype=float),
        qv_curves={},
        eol_observed=eol_observed,
    )


# ---------- median smoothing ----------

def test_median_smoothing_removes_single_downward_spike():
    # A one-cycle dip to 0.5 among ~1.0 neighbours must be erased by a width-5 median.
    cap = np.array([1.00, 0.99, 0.50, 0.98, 0.97, 0.96, 0.95])
    sm = smooth_capacity(cap, window=5)
    assert sm[2] > 0.9  # the spike is gone
    assert np.all(sm <= 1.01)


def test_median_smoothing_removes_single_upward_spike():
    cap = np.array([0.90, 0.89, 1.50, 0.88, 0.87, 0.86, 0.85])
    sm = smooth_capacity(cap, window=5)
    assert sm[2] < 0.95  # upward spike gone


def test_median_smoothing_preserves_trend():
    cap = np.linspace(1.0, 0.6, 50)
    sm = smooth_capacity(cap, window=5)
    # A monotone ramp is (nearly) unchanged by a median filter, except tiny edge effects.
    assert np.allclose(sm, cap, atol=0.02)


def test_smoothing_rejects_empty_and_even_window():
    with pytest.raises(ValueError):
        smooth_capacity(np.array([]))
    with pytest.raises(ValueError, match="odd"):
        smooth_capacity(np.array([1.0, 0.9, 0.8]), window=4)


def test_short_series_returned_unchanged():
    cap = np.array([1.0, 0.8])
    assert np.array_equal(smooth_capacity(cap, window=5), cap)


# ---------- cycle-life labelling (reference = INITIAL capacity, median of first 5 cycles) ----------

def _fading_caps(init, flat, fade_to, extra):
    """flat cycles at ~init, then a linear fade to fade_to over `extra` cycles."""
    return [init] * flat + list(np.linspace(init, fade_to, extra))


def test_basic_threshold_crossing():
    # initial ~1.0 (flat 5 cycles) -> threshold 0.8. Then fades; crosses 0.8 partway.
    caps = [1.0] * 5 + [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
    cl = compute_cycle_life(_cell(caps, nominal=1.0))
    assert cl.observed
    assert cl.threshold_ah == pytest.approx(0.8)   # 0.8 * initial(1.0)
    assert cl.cycles == 9   # first cycle at/below 0.8


def test_threshold_is_first_at_or_below_not_strictly_below():
    caps = [1.0] * 5 + [0.90, 0.85, 0.80, 0.75]   # initial 1.0, threshold 0.8
    cl = compute_cycle_life(_cell(caps, nominal=1.0))
    assert cl.cycles == 8   # exactly 0.8 counts


def test_single_noisy_dip_does_not_end_life_early():
    # A one-cycle dip to 0.70 at cycle 8, immediately recovered; the cell never truly fades.
    caps = [1.0] * 7 + [0.70] + [0.97, 0.96, 0.95, 0.94, 0.93]
    cl = compute_cycle_life(_cell(caps, nominal=1.0))
    assert not cl.observed   # smoothing erases the dip; min stays above 0.8


def test_transient_above_threshold_is_not_a_crossing():
    caps = [1.0] * 5 + [1.02, 0.98, 0.99, 0.97, 0.96] + [0.82, 0.81, 0.80, 0.75, 0.70]
    cl = compute_cycle_life(_cell(caps, nominal=1.0))
    assert cl.observed
    assert cl.cycles >= 12   # only the sustained fade at the end counts


def test_unobserved_eol_returns_not_observed_and_nan():
    caps = [1.0] * 5 + [0.98, 0.96, 0.94, 0.92]   # min 0.92 > 0.8*initial -> not observed
    cl = compute_cycle_life(_cell(caps, nominal=1.0))
    assert not cl.observed
    assert np.isnan(cl.cycles)


def test_reference_is_initial_not_nameplate():
    # Cell whose real initial (1.2) exceeds a mismatched nameplate (1.0). EOL must be 80% of
    # INITIAL (0.96), not 80% of nameplate (0.8) -- the HUST case.
    caps = [1.2] * 5 + [1.10, 1.00, 0.95, 0.90]
    cl = compute_cycle_life(_cell(caps, nominal=1.0))
    assert cl.threshold_ah == pytest.approx(0.96)   # 0.8 * initial(1.2)
    assert cl.observed
    assert cl.cycles == 8   # first at/below 0.96


def test_realistic_lfp_magnitudes():
    # Severson-like: nominal 1.1 Ah, fades from ~1.08 to below 0.88 over ~800 cycles.
    rng = np.random.default_rng(0)
    n = 800
    true_life = 700
    cap = 1.08 - 0.30 * (np.arange(n) / true_life)  # linear fade
    cap = cap + rng.normal(0, 0.003, size=n)  # measurement noise
    cl = compute_cycle_life(_cell(cap.tolist(), nominal=1.1))
    assert cl.observed
    # reference = initial ~1.08 -> threshold 0.8*1.08 = 0.864. Linear part hits 0.864 at
    # 1.08 - 0.30*(k/700) = 0.864 -> k = 700*0.216/0.30 ~= 504. Allow noise slack.
    assert 460 < cl.cycles < 550


# ---------- schema guards ----------

def test_cell_id_must_be_namespaced():
    with pytest.raises(ValueError, match="namespaced"):
        _cell([1.0, 0.8], cell_id="c0")


def test_non_monotone_cycle_index_raises():
    # This is the Severson b1/b2 merge trap: concatenating without re-indexing.
    with pytest.raises(ValueError, match="strictly increasing"):
        CellRecord(
            cell_id="MATR/x", chemistry="LFP", lab="MATR", nominal_capacity_ah=1.1,
            v_min_v=2.0, v_max_v=3.6,
            cycle_index=np.array([1, 1, 2]),  # duplicate index
            discharge_capacity_ah=np.array([1.0, 0.9, 0.8]),
            qv_curves={}, eol_observed=True,
        )


def test_curve_at_missing_cycle_raises_clear_error():
    cell = _cell([1.0, 0.9, 0.8], nominal=1.0)
    with pytest.raises(KeyError, match="no Q.V. curve retained"):
        cell.curve(2)


def test_voltage_bounds_checked():
    with pytest.raises(ValueError, match="v_max"):
        _cell([1.0, 0.8], v_min=3.6, v_max=2.0)


def test_benchmark_eligibility():
    # initial capacity 1.0 (median of the first five), smoothed capacity crosses 0.8 at cycle 9
    caps = [1.0, 1.0, 1.0, 1.0, 1.0, 0.95, 0.9, 0.85, 0.75, 0.7]
    observed = _cell(caps, nominal=1.0)
    assert observed.is_benchmark_eligible(min_cycles=4)
    assert not observed.is_benchmark_eligible(min_cycles=11)  # too few cycles
    # end of life at cycle 9 is inside a 9-cycle observation window: not early prediction
    assert not observed.is_benchmark_eligible(min_cycles=9)

    extrap = _cell(caps, nominal=1.0, eol_observed=False)
    assert not extrap.is_benchmark_eligible(min_cycles=4)  # unobserved EOL excluded

    lco = _cell(caps, nominal=1.0, chemistry="LCO")
    assert not lco.is_benchmark_eligible(min_cycles=4)  # chemistry not in benchmark
