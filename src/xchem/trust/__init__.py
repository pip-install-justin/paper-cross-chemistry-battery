"""Label-free cross-chemistry transferability ("trust") layer.

The question this package answers is the one a deployment operator actually faces: *before*
collecting any target-chemistry end-of-life labels, can we tell whether a life model trained
on the chemistries we have will transfer to a chemistry we do not? If yes, act on the
zero-shot prediction; if no, defer and characterise n* target cells.

`signals` computes the pre-deployment signals (all label-free on the target side).
`gate` builds the directed pairwise transfer matrix, correlates the signals against the
realised transfer error, and runs the prospective (leave-one-group-out) go/no-go validation
against a random-abstention baseline.
"""

from xchem.trust.signals import (
    ensemble_disagreement,
    mahalanobis_ood,
    mmd_rbf,
    source_ensemble,
)

__all__ = ["mmd_rbf", "mahalanobis_ood", "ensemble_disagreement", "source_ensemble"]
