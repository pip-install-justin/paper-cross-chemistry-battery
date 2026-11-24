"""Feature-extractor tests.

Real numerical validation against Severson's reported features needs the MATR data and
lives in the reproduction gate (scripts/reproduce_severson.py). Here we test the extractor
on SYNTHETIC cells with known degradation, where the correct qualitative behaviour of
Delta-Q(V) is known: a cell that fades more between cycle 10 and 100 must have a larger
|Delta-Q| and (per Severson's central finding) larger Delta-Q variance.
"""

from __future__ import annotations

import numpy as np
import pytest

from xchem.data.schema import QVCurve, CellRecord
from xchem.features.severson import (
    FEATURE_NAMES,
    FeatureConfig,
    delta_q,
    extract_features,
    qv_curve,
)


def _synthetic_cell(
    *,
    fade_per_cycle: float,
    n_cycles: int = 120,
    nominal: float = 1.1,
    v_min: float = 2.0,
    v_max: float = 3.5,
    n_points: int = 200,
    cell_id: str = "SYN/cell",
    chemistry: str = "LFP",
    retain: tuple[int, ...] = (10, 100),
) -> CellRecord:
    """A cell whose discharge curve is a smooth Q(V) shape that loses capacity linearly with
    cycle number. `fade_per_cycle` sets how fast the curve shrinks; Q(V) curves are retained
    only at `retain` cycles (mirroring how real adapters keep only the cycles features need)."""
    v = np.linspace(v_max, v_min, n_points)
    base_shape = np.linspace(0.0, 1.0, n_points) ** 0.8  # monotone 0 -> 1 as V falls

    idx = np.arange(1, n_cycles + 1, dtype=int)
    disch = np.array([nominal * (1.0 - fade_per_cycle * c) for c in idx], dtype=float)
    curves = {}
    for c in retain:
        if c <= n_cycles:
            scale = nominal * (1.0 - fade_per_cycle * c)
            curves[int(c)] = QVCurve(capacity_ah=base_shape * scale, voltage_v=v)
    return CellRecord(
        cell_id=cell_id, chemistry=chemistry, lab="SYN", nominal_capacity_ah=nominal,
        v_min_v=v_min, v_max_v=v_max, cycle_index=idx, discharge_capacity_ah=disch,
        qv_curves=curves, eol_observed=True,
    )


def test_qv_curve_shapes_and_range():
    cell = _synthetic_cell(fade_per_cycle=1e-4)
    cfg = FeatureConfig(grid_points=500, voltage_mode="normalised")
    grid, q = qv_curve(cell, 10, cfg)
    assert grid.shape == q.shape == (500,)
    assert grid[0] == pytest.approx(0.0)
    assert grid[-1] == pytest.approx(1.0)


def test_absolute_mode_uses_shared_grid_not_cell_cutoffs():
    # Absolute mode must use the SHARED configured grid, identical for every cell -- that
    # is what makes cross-chemistry mismatch visible. It must NOT follow the cell's cutoffs.
    cell = _synthetic_cell(fade_per_cycle=1e-4, v_min=2.5, v_max=4.2)
    cfg = FeatureConfig(voltage_mode="absolute", abs_v_min=2.0, abs_v_max=3.6)
    grid, _ = qv_curve(cell, 10, cfg)
    assert grid[0] == pytest.approx(2.0)   # shared grid, not the cell's 2.5
    assert grid[-1] == pytest.approx(3.6)  # shared grid, not the cell's 4.2


def test_delta_q_grows_with_fade_rate():
    """Severson's core signal: a faster-fading cell has larger |Delta-Q(V)|."""
    slow = _synthetic_cell(fade_per_cycle=1e-4, cell_id="SYN/slow")
    fast = _synthetic_cell(fade_per_cycle=1e-3, cell_id="SYN/fast")
    cfg = FeatureConfig()
    dq_slow = np.abs(delta_q(slow, cfg)).mean()
    dq_fast = np.abs(delta_q(fast, cfg)).mean()
    assert dq_fast > dq_slow


def test_dq_log_var_increases_with_fade():
    """log10(var Delta-Q) should be larger (less negative) for a faster-fading cell --
    this is THE feature Severson regress cycle life on."""
    slow = _synthetic_cell(fade_per_cycle=1e-4, cell_id="SYN/slow")
    fast = _synthetic_cell(fade_per_cycle=1e-3, cell_id="SYN/fast")
    f_slow = extract_features(slow)
    f_fast = extract_features(fast)
    i = FEATURE_NAMES.index("dq_log_var")
    assert f_fast[i] > f_slow[i]


def test_feature_vector_length_and_names_align():
    cell = _synthetic_cell(fade_per_cycle=5e-4)
    feats = extract_features(cell)
    assert feats.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(feats))


def test_fade_slope_is_negative_for_a_fading_cell():
    cell = _synthetic_cell(fade_per_cycle=5e-4)
    feats = extract_features(cell)
    assert feats[FEATURE_NAMES.index("fade_slope")] < 0.0


def test_qd_cycle2_near_nominal_for_fresh_cell():
    cell = _synthetic_cell(fade_per_cycle=1e-4)
    feats = extract_features(cell)
    qd_c2 = feats[FEATURE_NAMES.index("qd_cycle2")]
    # cycle-2 discharge capacity, normalised, should be ~1 (minus 2 cycles of tiny fade).
    assert 0.95 < qd_c2 <= 1.01


def test_normalisation_makes_two_chemistries_comparable():
    """The whole point of voltage normalisation: two cells with the SAME normalised Q(V)
    shape but different absolute voltage windows must yield near-identical Delta-Q features.
    Under absolute-voltage mode they would not."""
    lfp = _synthetic_cell(fade_per_cycle=5e-4, v_min=2.0, v_max=3.6, chemistry="LFP",
                          cell_id="SYN/lfp")
    nmc = _synthetic_cell(fade_per_cycle=5e-4, v_min=2.5, v_max=4.2, chemistry="NMC",
                          cell_id="SYN/nmc")
    cfg_norm = FeatureConfig(voltage_mode="normalised")
    f_lfp = extract_features(lfp, cfg_norm)
    f_nmc = extract_features(nmc, cfg_norm)
    # Delta-Q statistics should match closely (same normalised shape + fade).
    i = FEATURE_NAMES.index("dq_log_var")
    assert f_lfp[i] == pytest.approx(f_nmc[i], rel=0.05)


def test_missing_late_cycle_raises():
    short = _synthetic_cell(fade_per_cycle=1e-4, n_cycles=50)  # < late_cycle 100
    with pytest.raises(KeyError):
        extract_features(short)


def test_absolute_shared_grid_differs_from_normalised_for_offset_window():
    """A cell whose window (2.5-4.2 V) does NOT match the shared absolute grid (2.0-3.6 V)
    gets extrapolated flats in absolute mode, so its Delta-Q stats differ from normalised
    mode. This is the artefact the normalisation ablation measures."""
    cell = _synthetic_cell(fade_per_cycle=5e-4, v_min=2.5, v_max=4.2)
    f_norm = extract_features(cell, FeatureConfig(voltage_mode="normalised"))
    f_abs = extract_features(cell, FeatureConfig(voltage_mode="absolute",
                                                 abs_v_min=2.0, abs_v_max=3.6))
    assert not np.allclose(f_norm, f_abs)


def test_absolute_and_normalised_agree_when_window_matches_grid():
    """Conversely, when the cell's window EXACTLY matches the shared absolute grid, the two
    modes are a pure linear x-remap and yield identical Delta-Q statistics -- confirming the
    modes differ only because of window mismatch, not by construction."""
    cell = _synthetic_cell(fade_per_cycle=5e-4, v_min=2.0, v_max=3.6)
    f_norm = extract_features(cell, FeatureConfig(voltage_mode="normalised"))
    f_abs = extract_features(cell, FeatureConfig(voltage_mode="absolute",
                                                 abs_v_min=2.0, abs_v_max=3.6))
    # Delta-Q statistics (var/min/skew/kurt) are invariant to the linear grid remap.
    for name in ("dq_log_var", "dq_log_min", "dq_skew", "dq_kurt"):
        i = FEATURE_NAMES.index(name)
        assert f_norm[i] == pytest.approx(f_abs[i], rel=1e-6, abs=1e-6)
