"""MATR adapter integration test.

Skipped unless the MATR .mat files are present (they are ~7.7 GB and gitignored). When
present, this locks the invariants that validate the whole early-cycle pipeline against
Severson et al. (2019): the reconstructed 124-cell corpus, the reported/computed label
agreement, and the hallmark strong negative correlation between dQ(V) log-variance and
log cycle life.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "matr"
_FILES = [
    "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
]
_HAVE_DATA = all((DATA / f).exists() for f in _FILES)

pytestmark = pytest.mark.skipif(not _HAVE_DATA, reason="MATR .mat files not downloaded")


@pytest.fixture(scope="module")
def cells():
    from xchem.data.matr import load_matr
    return load_matr(DATA)


def test_reconstructs_124_cells_in_expected_batches(cells):
    assert len(cells) == 124
    by_batch = {}
    for c in cells:
        b = c.cell_id.split("/")[1][:2]
        by_batch[b] = by_batch.get(b, 0) + 1
    assert by_batch == {"b1": 41, "b2": 43, "b3": 40}


def test_all_cells_have_observed_eol_and_reported_label(cells):
    from xchem.data.labels import compute_cycle_life
    for c in cells:
        assert c.reported_cycle_life is not None
        cl = compute_cycle_life(c)
        assert cl.observed
        assert cl.source == "reported"


def test_cycle_life_range_matches_severson(cells):
    from xchem.data.labels import compute_cycle_life
    lives = np.array([compute_cycle_life(c).cycles for c in cells])
    assert lives.min() >= 140
    assert lives.max() <= 2400
    assert 400 < np.median(lives) < 1100  # Severson corpus is centred here


def test_continued_cells_carry_published_lives(cells):
    """The five batch1 cells resumed in batch2 must carry Severson's published (merged) lives, not the
    batch1 pause point, and their merged capacity must end at the 0.88 Ah end-of-life threshold."""
    by_id = {c.cell_id: c for c in cells}
    published = {"MATR/b1c0": 1852, "MATR/b1c1": 2160, "MATR/b1c2": 2237, "MATR/b1c3": 1434, "MATR/b1c4": 1709}
    for cid, life in published.items():
        c = by_id[cid]
        assert c.reported_cycle_life == life
        assert abs(int(c.cycle_index[-1]) - life) <= 3
        assert abs(float(c.discharge_capacity_ah[-1]) - 0.88) < 0.01
    assert max(c.reported_cycle_life for c in cells) == 2237


def test_reported_and_computed_labels_agree_where_comparable(cells):
    from xchem.data.labels import crosscheck_reported_vs_computed
    fails = 0
    for c in cells:
        ok, _ = crosscheck_reported_vs_computed(c)
        fails += not ok
    assert fails == 0


def test_dq_logvar_strongly_anticorrelates_with_life(cells):
    """Severson's central empirical finding: log10(var dQ(100-10)(V)) ~ -0.9 corr with
    log10(cycle life). Reproducing it here validates the feature extractor end-to-end."""
    from xchem.data.labels import compute_cycle_life
    from xchem.features.severson import extract_features, FeatureConfig, FEATURE_NAMES

    cfg = FeatureConfig(voltage_mode="absolute", abs_v_min=2.0, abs_v_max=3.5, grid_points=1000)
    i = FEATURE_NAMES.index("dq_log_var")
    xs, ys = [], []
    for c in cells:
        if 10 in c.qv_curves and 100 in c.qv_curves and c.n_cycles >= 100:
            xs.append(extract_features(c, cfg)[i])
            ys.append(np.log10(compute_cycle_life(c).cycles))
    r = np.corrcoef(xs, ys)[0, 1]
    assert r < -0.80, f"dq_log_var vs log-life correlation {r:.3f} is not strongly negative"
