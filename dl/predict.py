"""Public inference API of the DL module (contract: ``dl_predict``).

``sequence`` is a list of readings ``[hr, bp_sys, spo2]`` (no time column),
oldest first, i.e. exactly ``patient.vitals_history``.

Length handling:
    * >= 5 readings  -> the last 5 are used
    * 3-4 readings   -> left-padded by repeating the earliest reading
    * 0-2 readings   -> ``InsufficientHistoryError``: skip DL, use ML only
"""

from __future__ import annotations

import json
from functools import lru_cache
from numbers import Real
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from .constants import BEST_CONFIG_PATH, DEFAULT_MODEL, FEATURES, LABELS, MIN_READINGS, MODEL_DIR, RANGES
from .dataset import featurize
from .generator import pad_sequence
from .model import model_from_checkpoint


class InsufficientHistoryError(ValueError):
    """Raised when there are fewer than MIN_READINGS readings.

    The agent should catch it and not emit a DL_Risk fact for that patient.
    """


def has_enough_history(sequence: Sequence) -> bool:
    """True when ``dl_predict`` can be called on this history."""
    return sequence is not None and len(sequence) >= MIN_READINGS


def prepare_sequence(sequence: Sequence) -> np.ndarray:
    """Validate a history and return a (5, 3) float array."""
    if sequence is None or len(sequence) < MIN_READINGS:
        n = 0 if sequence is None else len(sequence)
        raise InsufficientHistoryError(
            f"DL needs at least {MIN_READINGS} readings, got {n}."
        )
    for i, row in enumerate(sequence):
        if len(row) != len(FEATURES) or not all(
            isinstance(v, Real) and not isinstance(v, bool) for v in row
        ):
            raise ValueError(f"Reading {i} must be [hr, bp_sys, spo2] numbers, got {row!r}.")
        for v, name in zip(row, FEATURES):
            lo, hi = RANGES[name]
            if not lo <= v <= hi:
                raise ValueError(f"Reading {i}: {name}={v} outside [{lo}, {hi}].")
    return pad_sequence(np.asarray(sequence, dtype=float))


@lru_cache(maxsize=None)
def main_model_name() -> str:
    """Model chosen by dl.train ("main_model" in best_config.json), else DEFAULT_MODEL."""
    if BEST_CONFIG_PATH.exists():
        return json.loads(BEST_CONFIG_PATH.read_text(encoding="utf-8")).get("main_model", DEFAULT_MODEL)
    return DEFAULT_MODEL


@lru_cache(maxsize=None)
def load_model(name: Optional[str] = None):
    """Load a trained checkpoint once and cache it."""
    path = MODEL_DIR / f"{name or main_model_name()}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m dl.train")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return model_from_checkpoint(ckpt), ckpt["norm"], float(ckpt["temperature"])


def predict_proba_batch(X: np.ndarray, name: Optional[str] = None) -> np.ndarray:
    """Calibrated class probabilities for raw sequences of shape (N, 5, 3)."""
    model, norm, temperature = load_model(name)
    with torch.no_grad():
        logits = model(torch.from_numpy(featurize(X, norm)))
        return torch.softmax(logits / temperature, dim=1).numpy()


def dl_predict_proba(sequence: Sequence, model: Optional[str] = None) -> Dict[str, float]:
    """All four class probabilities, e.g. for display in the UI."""
    probs = predict_proba_batch(prepare_sequence(sequence)[None], model)[0]
    return {label: round(float(p), 4) for label, p in zip(LABELS, probs)}


def dl_predict(sequence: Sequence, model: Optional[str] = None) -> Tuple[str, float]:
    """Predict the risk label from the evolution of vital signs.

    Returns ``(label, probability)`` with label in Low/Medium/High/Critical
    and probability rounded to 2 decimals and capped at 0.99 (a model is
    never certain; also keeps facts like ``DL_Risk(P1,Critical,0.99)``
    instead of ``...,1)``), e.g. ``("Critical", 0.91)``.
    """
    probs = predict_proba_batch(prepare_sequence(sequence)[None], model)[0]
    idx = int(probs.argmax())
    return LABELS[idx], min(round(float(probs[idx]), 2), 0.99)
