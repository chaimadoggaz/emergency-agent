"""Public inference API for the M3 Machine Learning module."""

from __future__ import annotations

import joblib
from functools import lru_cache
from numbers import Real
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from .dataset import LABELS, NUMERIC_FEATURES, SYMPTOM_FEATURES


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "ml" / "models" / "model.joblib"

RANGES = {
    "age": (0, 120),
    "hr": (20, 250),
    "bp": (40, 250),
    "spo2": (50, 100),
    "temp": (30.0, 45.0),
    "resp_rate": (5, 60),
}


@lru_cache(maxsize=1)
def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run: python -m ml.benchmark"
        )
    return joblib.load(MODEL_PATH)


def prepare_features(features: dict) -> np.ndarray:
    if not isinstance(features, dict):
        raise TypeError("features must be a dict")

    numeric_values = []
    for name in NUMERIC_FEATURES:
        if name not in features:
            raise ValueError(f"Missing feature: {name}")
        value = features[name]
        if not isinstance(value, Real) or isinstance(value, bool):
            raise ValueError(f"{name} must be a number")
        lo, hi = RANGES[name]
        if not lo <= value <= hi:
            raise ValueError(f"{name}={value} outside [{lo}, {hi}]")
        numeric_values.append(float(value))

    if "symptoms" not in features:
        raise ValueError("Missing feature: symptoms")
    symptoms = features["symptoms"]
    if not isinstance(symptoms, (list, tuple)):
        raise ValueError("symptoms must be a list")

    unknown = set(symptoms) - set(SYMPTOM_FEATURES)
    if unknown:
        raise ValueError(f"Unknown symptoms: {sorted(unknown)}")
    symptoms_set = set(symptoms)

    symptom_values = [
        float(name in symptoms_set)
        for name in SYMPTOM_FEATURES
    ]
    return np.asarray([numeric_values + symptom_values], dtype=np.float32)


def ml_predict_proba(features: dict) -> Dict[str, float]:
    artifact = load_model()
    X = prepare_features(features)
    probabilities = artifact["pipeline"].predict_proba(X)[0]
    return {
        label: round(float(probability), 4)
        for label, probability in zip(artifact["labels"], probabilities)
    }


def ml_predict(features: dict) -> Tuple[str, float]:
    """Return (risk label, probability) for one current patient state."""
    probabilities = ml_predict_proba(features)
    label = max(probabilities, key=probabilities.get)
    probability = min(round(probabilities[label], 2), 0.99)
    return label, float(probability)
