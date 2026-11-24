"""Tests for the per-dataset exclusion classifier (scripts/run_exclusions.py).

Verifies that `classify` attributes each cell to the correct gate, in the same order build_corpus
applies them, so the reported exclusion funnel is faithful.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from xchem.data.schema import CellRecord

REPO = Path(__file__).resolve().parents[1]


def _load_classify():
    spec = importlib.util.spec_from_file_location(
        "run_exclusions", REPO / "scripts" / "run_exclusions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.classify


classify = _load_classify()


def _cell(chemistry="NMC", n_cycles=120, eol_observed=True, curves=None):
    idx = np.arange(1, n_cycles + 1, dtype=int)
    cap = 1.0 - 0.0019 * (idx - 1)  # a plain fade reaching 80% of initial near cycle 108
    return CellRecord(
        cell_id="TEST/c0", chemistry=chemistry, lab="TEST",
        nominal_capacity_ah=1.0, v_min_v=2.5, v_max_v=4.2,
        cycle_index=idx, discharge_capacity_ah=cap,
        qv_curves=curves or {}, eol_observed=eol_observed,
    )


def test_scope_gate_first():
    # a non-benchmark chemistry is dropped as 'scope' regardless of other properties
    assert classify(_cell(chemistry="other")) == "scope"


def test_blend_gate_first():
    # a blended cathode (e.g. Tongji3 NCM+NCA) is its own reason, ahead of every other gate
    assert classify(_cell(chemistry="blend")) == "blend"


def test_partial_vs_censored():
    # unobserved EOL splits by cause: a cell whose initial capacity is far below nameplate cycles a
    # partial depth of discharge ('partial'); a full-depth cell that never fades is 'censored'
    partial = _cell(eol_observed=False)
    partial.discharge_capacity_ah[:] = 0.4  # initial 0.4 Ah on a 1.0 Ah nameplate
    assert classify(partial) == "partial"


def test_eol_inside_window_gate():
    # a cell that reaches end of life before the end of the observation window is excluded
    cell = _cell(n_cycles=120)
    cell.discharge_capacity_ah[:] = np.linspace(1.0, 0.5, 120)  # crosses 80% near cycle 48
    assert classify(cell) == "eol_in_window"


def test_censored_gate():
    # observed-EOL is required; an unobserved cell is 'censored' (XJTU's case)
    assert classify(_cell(eol_observed=False)) == "censored"


def test_short_gate():
    # fewer than 100 cycles -> 'short'
    assert classify(_cell(n_cycles=50)) == "short"


def test_curves_gate():
    # eligible on chemistry/EOL/length but missing the cycle-10/100 Q(V) curves -> 'curves'
    assert classify(_cell(n_cycles=120, curves={})) == "curves"


def test_gate_order_censored_before_short():
    # a cell that is BOTH unobserved and short is attributed to the earlier gate (censored)
    assert classify(_cell(n_cycles=50, eol_observed=False)) == "censored"
