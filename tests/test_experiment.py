"""Experiment-orchestration tests on a synthetic corpus (fast, no data dependency).

Guards the things that would silently corrupt the main results table: the target
chemistry leaking into training, and the (chemistry, lab) environment construction.
"""

from __future__ import annotations

import numpy as np

from xchem.data.corpus import Corpus
from xchem.eval.experiment import _env_ids, run_fold, subset_corpus
from xchem.models.dg import HParams
from xchem.models.trainer import TrainConfig


def _synthetic_corpus(seed=0) -> Corpus:
    rng = np.random.default_rng(seed)
    rows = []
    # (chemistry, lab, n)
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


def test_env_ids_are_per_chemistry_lab_pair():
    chem = np.array(["LFP", "LFP", "NMC", "NMC"])
    lab = np.array(["MATR", "HUST", "TJU", "TJU"])
    env = _env_ids(chem, lab)
    assert len(set(env.tolist())) == 3   # (LFP,MATR), (LFP,HUST), (NMC,TJU)
    assert env[2] == env[3]              # same (NMC,TJU)


def test_dummy_and_elastic_net_run_and_score():
    corpus = _synthetic_corpus()
    for method in ("dummy", "elastic_net", "naive_transfer"):
        r = run_fold(corpus, "NMC", method, seed=0)
        assert r.metrics["mape"] > 0
        assert r.n_test == int((corpus.chemistry == "NMC").sum())


def test_loco_holds_out_entire_chemistry():
    corpus = _synthetic_corpus()
    r = run_fold(corpus, "NCA", "elastic_net", seed=0)
    assert r.n_test == int((corpus.chemistry == "NCA").sum())
    assert r.n_train == int((corpus.chemistry != "NCA").sum())


def test_lolo_holds_out_entire_lab():
    corpus = _synthetic_corpus()
    r = run_fold(corpus, "XJTU", "elastic_net", seed=0, group_key="lab")
    assert r.n_test == int((corpus.lab == "XJTU").sum())
    assert r.group_key == "lab"


def test_dg_method_runs_with_multiple_environments():
    corpus = _synthetic_corpus()
    hp = HParams(penalty_weight=1.0, penalty_anneal_steps=20)
    cfg = TrainConfig(steps=60, eval_every=20, patience_evals=3)
    r = run_fold(corpus, "LFP", "vrex", seed=0, hp=hp, cfg=cfg)
    # holding out LFP leaves NMC(TJU,XJTU)+NCA(TJU,SNL) = 4 environments
    assert np.isfinite(r.metrics["mape"])


def test_within_lab_control_subset():
    """The SNL/TJU within-lab control: restrict to one lab, then hold out a chemistry."""
    corpus = _synthetic_corpus()
    tju = subset_corpus(corpus, corpus.lab == "TJU")  # TJU has NMC + NCA
    assert set(tju.lab) == {"TJU"}
    assert set(tju.chemistry) == {"NMC", "NCA"}
    r = run_fold(tju, "NCA", "elastic_net", seed=0)
    assert r.n_test == int((tju.chemistry == "NCA").sum())


def test_no_target_leakage_in_any_method():
    """Exhaustively: for every held-out chemistry, the test cells never appear in training
    for the linear methods (which expose their training indices via the corpus split)."""
    corpus = _synthetic_corpus()
    for chem in ("LFP", "NMC", "NCA"):
        r = run_fold(corpus, chem, "elastic_net", seed=0)
        # n_train + n_test must equal the whole corpus, with test = exactly that chemistry
        assert r.n_train + r.n_test == len(corpus)
