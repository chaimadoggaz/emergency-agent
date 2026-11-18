"""Non-temporal baselines used to show what the recurrent model adds.

* "RF (last reading)": Random Forest on the last reading only (what a static model sees).
* "RF (flattened window)": Random Forest on the 15 flattened values (sees the window, but has no notion of order or time).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .constants import SEED


def _rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
    )


def last_reading_features(X: np.ndarray) -> np.ndarray:
    return X[:, -1, :]


def flat_features(X: np.ndarray) -> np.ndarray:
    return X.reshape(len(X), -1)


BASELINES = {
    "RF (last reading)": last_reading_features,
    "RF (flattened window)": flat_features,
}


def train_baselines(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Return {name: (fitted_model, feature_fn)}."""
    fitted = {}
    for name, fn in BASELINES.items():
        fitted[name] = (_rf().fit(fn(X_train), y_train), fn)
    return fitted
