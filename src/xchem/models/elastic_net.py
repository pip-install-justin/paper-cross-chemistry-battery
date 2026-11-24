"""Elastic-net regressor on log10(cycle life) -- the Severson baseline.

Severson et al. (2019) regress log10(cycle life) on the early-cycle features with an
elastic net, choosing the penalty by cross-validation. This wraps sklearn's ElasticNetCV
with standardisation, and always predicts/scores in CYCLE space (never log space) via the
eval.metrics helpers.

The estimator is deliberately thin: features come from features/severson.py, the target
transform (log10) lives here in ONE place, and hyperparameters are chosen by CV on the
TRAINING data only. For the LOCO experiments the same class is reused; only the feature
set and the train/test partition change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler

__all__ = ["ElasticNetLife"]


@dataclass
class ElasticNetLife:
    """Elastic net on log10(cycle life).

    Args:
        l1_ratios: candidate l1/l2 mix values for CV (1.0 = lasso, 0.0 = ridge).
        n_alphas: number of penalty strengths per l1_ratio for the CV path.
        cv: number of CV folds for hyperparameter selection (on training data only).
        seed: RNG seed for CV fold construction and the coordinate-descent solver.
        max_iter: solver iterations.
    """

    l1_ratios: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0)
    n_alphas: int = 100
    cv: int = 5
    seed: int = 0
    max_iter: int = 100_000

    scaler_: StandardScaler = field(default=None, init=False, repr=False)
    model_: ElasticNetCV = field(default=None, init=False, repr=False)

    def fit(self, X: NDArray, y_cycles: NDArray, groups: NDArray | None = None) -> "ElasticNetLife":
        """Fit on features X and cycle-life targets y_cycles (in CYCLES; log10 applied here).

        By default the penalty is chosen by `cv`-fold cross-validation over the training rows in
        their given order (scikit-learn's unshuffled KFold). If `groups` is given (e.g. one label per
        source (chemistry, laboratory) environment), folds are grouped instead, so the penalty is
        chosen by how well it predicts whole held-out source environments.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y_cycles, dtype=float).ravel()
        if np.any(y <= 0):
            raise ValueError("cycle-life targets must be positive (log10 target)")
        y_log = np.log10(y)

        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        cv = self.cv
        if groups is not None:
            from sklearn.model_selection import GroupKFold
            n_groups = len(set(np.asarray(groups).tolist()))
            cv = list(GroupKFold(n_splits=min(self.cv, n_groups)).split(Xs, y_log, groups))
        # sklearn's ElasticNetCV builds an alpha path automatically. Older versions took
        # n_alphas; newer ones dropped it, so we pass it only if the installed version
        # accepts it, keeping the code robust across the pinned and future environments.
        kwargs = dict(
            l1_ratio=list(self.l1_ratios),
            cv=cv,
            random_state=self.seed,
            max_iter=self.max_iter,
        )
        try:
            self.model_ = ElasticNetCV(n_alphas=self.n_alphas, **kwargs).fit(Xs, y_log)
        except TypeError:
            self.model_ = ElasticNetCV(**kwargs).fit(Xs, y_log)
        return self

    def predict(self, X: NDArray) -> NDArray:
        """Predict cycle life in CYCLES (maps the log10 prediction back)."""
        if self.model_ is None:
            raise RuntimeError("call fit() before predict()")
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        return np.power(10.0, self.model_.predict(Xs))

    @property
    def chosen_alpha(self) -> float:
        return float(self.model_.alpha_)

    @property
    def chosen_l1_ratio(self) -> float:
        return float(self.model_.l1_ratio_)

    @property
    def coef_(self) -> NDArray:
        return self.model_.coef_
