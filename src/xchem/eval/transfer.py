"""Feature-transferability map: how each early-cycle feature relates to cycle life per group.

A feature whose correlation with log-life keeps its sign and rough magnitude across
chemistry-laboratory groups transfers; one whose sign flips is group-specific and will mislead a
pooled or transferred model.
"""

from __future__ import annotations

import numpy as np

from xchem.data.corpus import Corpus

__all__ = ["correlation_matrix_by_group"]


def correlation_matrix_by_group(corpus: Corpus, *, min_n: int = 5,
                                chemistries=("LFP", "NMC", "NCA")):
    """Per-(chemistry, lab) correlation of each feature with log10(cycle life).

    Pooling labs within a chemistry hides that the same feature can be strongly predictive in one
    dataset and absent or reversed in another (dq_log_var is strongly negative for MATR LFP,
    positive for HUST LFP, and near zero for both NCA laboratories). Returns
    (group_labels, feature_names, C) with groups ordered by chemistry then lab and C[i, j] the
    correlation for group i, feature j. Groups with fewer than min_n cells are skipped.
    """
    groups = []
    for chem in [c for c in chemistries if np.any(corpus.chemistry == c)]:
        for lab in sorted(set(corpus.lab[corpus.chemistry == chem])):
            if int(((corpus.chemistry == chem) & (corpus.lab == lab)).sum()) >= min_n:
                groups.append((chem, lab))
    C = np.full((len(groups), corpus.X.shape[1]), np.nan)
    for i, (chem, lab) in enumerate(groups):
        m = (corpus.chemistry == chem) & (corpus.lab == lab)
        yl = np.log10(corpus.y[m])
        for j in range(corpus.X.shape[1]):
            col = corpus.X[m, j]
            if np.std(col) > 0 and np.std(yl) > 0:
                C[i, j] = np.corrcoef(col, yl)[0, 1]
    labels = [f"{c}/{l}" for c, l in groups]
    return labels, corpus.feature_names, C
