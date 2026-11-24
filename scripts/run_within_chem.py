"""Within-chemistry predictions -- the achievable-with-data ceiling for the decision-cost layer.

For each chemistry we run k-fold cross-validation WITHIN that chemistry (pooling its labs): train
an elastic net on the in-fold cells and predict the held-out cells, so every cell gets an
out-of-fold prediction from a chemistry-MATCHED model. Contrast with the leave-one-chemistry-out
predictions (a chemistry-BLIND model) gives the "cost of chemistry shift".

Same model class (elastic net) and same deployment clip as the LOCO folds, so the only difference
between the two prediction sets is whether the training data shares the target's chemistry.

Writes results/within_chem_predictions.csv (cell_id, chemistry, lab, y_true, y_pred).
Usage: python scripts/run_within_chem.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import Corpus  # noqa: E402
from xchem.models.elastic_net import ElasticNetLife  # noqa: E402

N_SPLITS = 5
SEED = 0


def load_corpus() -> Corpus:
    d = np.load(REPO / "results" / "corpus_features.npz", allow_pickle=True)
    return Corpus(X=d["X"], y=d["y"], chemistry=d["chemistry"].astype(str),
                  lab=d["lab"].astype(str), cell_ids=d["cell_ids"].astype(str),
                  feature_names=tuple(d["feature_names"]), label_source=d["label_source"].astype(str))


def main() -> None:
    C = load_corpus()
    rows = ["cell_id,chemistry,lab,y_true,y_pred"]
    for chem in sorted(set(C.chemistry)):
        idx = np.flatnonzero(C.chemistry == chem)
        X, y = C.X[idx], C.y[idx]
        n = len(idx)
        k = min(N_SPLITS, n)
        kf = KFold(n_splits=k, shuffle=True, random_state=SEED)
        preds = np.full(n, np.nan)
        for tr, te in kf.split(X):
            model = ElasticNetLife(seed=SEED).fit(X[tr], y[tr])
            lo, hi = 0.5 * float(y[tr].min()), 2.0 * float(y[tr].max())
            preds[te] = np.clip(model.predict(X[te]), lo, hi)
        for j, i in enumerate(idx):
            rows.append(f"{C.cell_ids[i]},{C.chemistry[i]},{C.lab[i]},{C.y[i]:.6f},{preds[j]:.6f}")
        mape = float(np.mean(np.abs(y - preds) / y) * 100)
        print(f"  {chem}: within-chemistry {k}-fold CV MAPE = {mape:.1f}%  (n={n})")
    (REPO / "results" / "within_chem_predictions.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote results/within_chem_predictions.csv")


if __name__ == "__main__":
    main()
