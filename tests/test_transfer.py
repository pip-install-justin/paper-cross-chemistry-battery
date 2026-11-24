"""Feature-transferability map on a synthetic corpus with a known sign flip between labs."""

from __future__ import annotations

import numpy as np

from xchem.data.corpus import Corpus
from xchem.eval.transfer import correlation_matrix_by_group


def test_by_group_separates_labs_within_chemistry():
    """Two labs of the same chemistry with opposite feature-life relationships must show up as
    separate rows with opposite-sign correlations, which pooling the labs would hide."""
    rng = np.random.default_rng(0)
    X, y, chem, lab = [], [], [], []
    for l, sign in [("A", +1.0), ("B", -1.0)]:
        for _ in range(40):
            f = rng.normal()
            life = 10 ** (2.7 + 0.3 * sign * f + 0.02 * rng.normal())
            X.append([f, rng.normal()]); y.append(life); chem.append("LFP"); lab.append(l)
    corpus = Corpus(X=np.array(X), y=np.array(y), chemistry=np.array(chem), lab=np.array(lab),
                    cell_ids=np.array([str(i) for i in range(len(y))]),
                    feature_names=("f", "noise"), label_source=np.array(["computed"] * len(y)))
    labels, names, C = correlation_matrix_by_group(corpus)
    assert set(labels) == {"LFP/A", "LFP/B"}
    fa = C[labels.index("LFP/A"), names.index("f")]
    fb = C[labels.index("LFP/B"), names.index("f")]
    assert fa * fb < 0   # opposite signs across labs of the same chemistry


def test_small_groups_are_skipped():
    rng = np.random.default_rng(1)
    n_a, n_b = 20, 3
    X = rng.normal(size=(n_a + n_b, 1))
    y = 10 ** (2.7 + 0.1 * rng.normal(size=n_a + n_b))
    lab = np.array(["A"] * n_a + ["B"] * n_b)
    corpus = Corpus(X=X, y=y, chemistry=np.array(["NMC"] * (n_a + n_b)), lab=lab,
                    cell_ids=np.array([str(i) for i in range(n_a + n_b)]),
                    feature_names=("f",), label_source=np.array(["computed"] * (n_a + n_b)))
    labels, _, _ = correlation_matrix_by_group(corpus, min_n=5)
    assert labels == ["NMC/A"]
