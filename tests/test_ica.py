"""Tests for incremental-capacity (dQ/dV) features (src/xchem/features/ica.py)."""

from __future__ import annotations

import numpy as np

from xchem.data.schema import CellRecord, QVCurve
from xchem.features.ica import ICA_FEATURE_NAMES, ica_features, incremental_capacity
from xchem.features.severson import FeatureConfig


def _synthetic_cell(fade_per_cycle=1e-4, n_cycles=120, nominal=1.1, v_min=2.0, v_max=3.5,
                    n_points=300, retain=(10, 100)) -> CellRecord:
    v = np.linspace(v_max, v_min, n_points)
    base_shape = np.linspace(0.0, 1.0, n_points) ** 0.8
    idx = np.arange(1, n_cycles + 1, dtype=int)
    disch = np.array([nominal * (1.0 - fade_per_cycle * c) for c in idx], dtype=float)
    curves = {}
    for c in retain:
        if c <= n_cycles:
            scale = nominal * (1.0 - fade_per_cycle * c)
            curves[int(c)] = QVCurve(capacity_ah=base_shape * scale, voltage_v=v)
    return CellRecord(
        cell_id="SYN/cell", chemistry="LFP", lab="SYN", nominal_capacity_ah=nominal,
        v_min_v=v_min, v_max_v=v_max, cycle_index=idx, discharge_capacity_ah=disch,
        qv_curves=curves, eol_observed=True,
    )


def test_incremental_capacity_shape_and_peak():
    v = np.linspace(0, 1, 500)
    q = 1 - v + 0.2 * np.exp(-((v - 0.6) ** 2) / 0.002)  # a bump at v=0.6
    ic = incremental_capacity(v, q)
    assert ic.shape == v.shape
    assert np.isfinite(ic).all()
    # the bump in Q creates a strong local slope in dQ/dV
    assert np.max(np.abs(ic)) > 1.0


def test_ica_features_length_and_finite():
    cell = _synthetic_cell()
    f = ica_features(cell, FeatureConfig(grid_points=500))
    assert f.shape == (len(ICA_FEATURE_NAMES),)
    assert np.all(np.isfinite(f))


def test_ica_peak_voltage_in_unit_range():
    cell = _synthetic_cell()
    f = ica_features(cell, FeatureConfig(grid_points=500))
    peakv_10 = f[ICA_FEATURE_NAMES.index("ica_peakv_10")]
    assert 0.0 <= peakv_10 <= 1.0
