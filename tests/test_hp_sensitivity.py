"""Tests for the oracle penalty-weight sensitivity sweep (scripts/run_hp_sensitivity.py).

Two things must hold for the sweep to be meaningful:
  1. the sweep utility returns FINITE mean MAPEs on a real (tiny synthetic) fold, and routes
     the grid value to the correct HParams knob per method (penalty_weight vs groupdro_eta);
  2. the ORACLE-selection logic picks the minimum-mean-MAPE weight, deterministically, and
     ignores diverged (infinite) weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# run_hp_sensitivity lives in scripts/, not the installed package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_hp_sensitivity import (  # noqa: E402
    PENALTY_GRID,
    PENALTY_KNOB,
    make_hparams,
    oracle_select,
    sweep_method_fold,
)

from xchem.data.corpus import Corpus  # noqa: E402


def _synthetic_corpus(seed=0) -> Corpus:
    """Six (chemistry, lab) environments so DG methods have >=2 training environments per
    LOCO fold (mirrors tests/test_experiment.py)."""
    rng = np.random.default_rng(seed)
    rows = []
    for chem, lab, n, base in [("LFP", "MATR", 40, 2.8), ("LFP", "HUST", 30, 2.7),
                               ("NMC", "TJU", 30, 2.6), ("NMC", "XJTU", 25, 2.5),
                               ("NCA", "TJU", 25, 2.6), ("NCA", "SNL", 20, 2.4)]:
        for _ in range(n):
            x = rng.normal(size=8)
            life = 10 ** (base + 0.2 * x[0] + 0.03 * rng.normal())
            rows.append((x, life, chem, lab))
    X = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    chem = np.array([r[2] for r in rows])
    lab = np.array([r[3] for r in rows])
    ids = np.array([f"{l}/{i}" for i, l in enumerate(lab)])
    return Corpus(X=X, y=y, chemistry=chem, lab=lab, cell_ids=ids,
                  feature_names=tuple(f"f{i}" for i in range(8)),
                  label_source=np.array(["computed"] * len(y)))


# --- grid / knob routing ----------------------------------------------------------------

def test_grid_is_the_specified_log_grid():
    assert PENALTY_GRID == (0.1, 1.0, 10.0, 100.0, 1000.0)


def test_penalty_knob_routing():
    # the four penalty-regularised methods scale penalty_weight; GroupDRO scales eta.
    assert PENALTY_KNOB["irm"] == "penalty_weight"
    assert PENALTY_KNOB["vrex"] == "penalty_weight"
    assert PENALTY_KNOB["coral"] == "penalty_weight"
    assert PENALTY_KNOB["dann"] == "penalty_weight"
    assert PENALTY_KNOB["groupdro"] == "groupdro_eta"
    # mixstyle is NOT penalty-based -> deliberately absent
    assert "mixstyle" not in PENALTY_KNOB


def test_make_hparams_routes_value_to_correct_field():
    hp_irm = make_hparams("irm", 100.0, steps=40)
    assert hp_irm.penalty_weight == 100.0
    assert hp_irm.groupdro_eta == 1e-2  # untouched default

    hp_gdro = make_hparams("groupdro", 100.0, steps=40)
    assert hp_gdro.groupdro_eta == 100.0
    assert hp_gdro.penalty_weight == 1.0  # untouched default


# --- oracle-selection logic (pure, exhaustive) ------------------------------------------

def test_oracle_selects_minimum_mean_mape():
    w2m = {0.1: 70.0, 1.0: 55.0, 10.0: 40.0, 100.0: 62.0, 1000.0: 88.0}
    best_w, best_mape = oracle_select(w2m)
    assert best_w == 10.0
    assert best_mape == 40.0


def test_oracle_ignores_infinite_diverged_weights():
    w2m = {0.1: float("inf"), 1.0: 51.0, 10.0: float("inf"), 100.0: 49.0}
    best_w, best_mape = oracle_select(w2m)
    assert best_w == 100.0
    assert best_mape == 49.0


def test_oracle_tie_breaks_to_smaller_weight():
    w2m = {0.1: 50.0, 1.0: 50.0, 10.0: 60.0}
    best_w, _ = oracle_select(w2m)
    assert best_w == 0.1


def test_oracle_raises_when_all_diverged():
    with pytest.raises(ValueError):
        oracle_select({0.1: float("inf"), 1.0: float("inf")})


# --- end-to-end sweep on a tiny synthetic fold ------------------------------------------

def test_sweep_returns_finite_mapes_and_full_grid():
    corpus = _synthetic_corpus()
    # tiny budget: this is a smoke/correctness test, not a measurement.
    sweep = sweep_method_fold(corpus, "vrex", "LFP", seeds=[0, 1], steps=40)
    assert set(sweep.keys()) == set(PENALTY_GRID)
    for w, s in sweep.items():
        assert s["n_seeds"] == 2
        assert len(s["mapes"]) == 2
        assert np.isfinite(s["seed_mean_mape"]), f"weight {w} produced non-finite mean MAPE"
        assert s["seed_mean_mape"] > 0

    # the sweep results feed straight into the oracle selector and yield a grid weight.
    best_w, best_mape = oracle_select({w: s["seed_mean_mape"] for w, s in sweep.items()})
    assert best_w in PENALTY_GRID
    assert np.isfinite(best_mape)


def test_sweep_groupdro_uses_eta_knob():
    """GroupDRO must still sweep and score finitely (its knob is eta, not penalty_weight)."""
    corpus = _synthetic_corpus()
    sweep = sweep_method_fold(corpus, "groupdro", "NCA", seeds=[0], steps=40)
    assert set(sweep.keys()) == set(PENALTY_GRID)
    # at least the moderate weights must produce a finite MAPE
    assert np.isfinite(sweep[1.0]["seed_mean_mape"])
