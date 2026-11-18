"""Deep Learning module (M4): risk from the evolution of vital signs."""

from .constants import LABELS, MIN_READINGS, SEQ_LEN
from .predict import (
    InsufficientHistoryError,
    dl_predict,
    dl_predict_proba,
    has_enough_history,
)

__all__ = [
    "LABELS",
    "MIN_READINGS",
    "SEQ_LEN",
    "InsufficientHistoryError",
    "dl_predict",
    "dl_predict_proba",
    "has_enough_history",
]
