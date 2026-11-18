"""Tests for the Deep Learning module (M4)."""

import time

import numpy as np
import pytest

from dl import (
    LABELS,
    MIN_READINGS,
    InsufficientHistoryError,
    dl_predict,
    dl_predict_proba,
    has_enough_history,
)
from dl.generator import generate_dataset, label_sequence
from dl.predict import prepare_sequence

# Trajectory from the project statement (t1..t5).
P1_SEQ = [[105, 110, 95], [112, 105, 93], [118, 98, 91], [125, 90, 89], [132, 84, 87]]
STABLE_SEQ = [[82, 118, 97], [84, 119, 97], [85, 120, 97], [86, 120, 98], [85, 120, 97]]


def test_output_follows_contract():
    label, prob = dl_predict(STABLE_SEQ)
    assert label in LABELS
    assert isinstance(prob, float) and 0.0 <= prob <= 1.0
    assert prob == round(prob, 2)


def test_project_example_is_critical_above_rule_threshold():
    label, prob = dl_predict(P1_SEQ)
    assert label == "Critical"
    assert prob > 0.8  # DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)


def test_stable_patient_is_low():
    assert dl_predict(STABLE_SEQ)[0] == "Low"


def test_deteriorating_reading_raises_risk():
    """Scenario C: one VITALS_UPDATE appended to a stable history."""
    before = LABELS.index(dl_predict(STABLE_SEQ)[0])
    after = LABELS.index(dl_predict(STABLE_SEQ + [[110, 95, 91]])[0])
    assert after > before


def test_long_history_uses_last_five():
    long_seq = STABLE_SEQ + P1_SEQ  # 10 readings
    assert dl_predict(long_seq) == dl_predict(P1_SEQ)


@pytest.mark.parametrize("n", [3, 4])
def test_short_history_is_padded(n):
    seq = P1_SEQ[-n:]
    arr = prepare_sequence(seq)
    assert arr.shape == (5, 3)
    assert (arr[0] == seq[0]).all()
    assert dl_predict(seq)[0] in LABELS


@pytest.mark.parametrize("seq", [[], [[90, 120, 97]], [[90, 120, 97]] * 2, None])
def test_insufficient_history_raises(seq):
    assert not has_enough_history(seq)
    with pytest.raises(InsufficientHistoryError):
        dl_predict(seq)


def test_insufficient_history_is_a_value_error():
    # Existing `except ValueError` handlers keep working.
    assert issubclass(InsufficientHistoryError, ValueError)
    assert MIN_READINGS == 3


@pytest.mark.parametrize(
    "bad", [[[90, 120]] * 5, [[90, 120, "97"]] * 5, [[90, 120, 97, 1]] * 5, [[90, 999, 97]] * 5]
)
def test_invalid_readings_raise(bad):
    with pytest.raises(ValueError):
        dl_predict(bad)


def test_proba_sums_to_one():
    probs = dl_predict_proba(P1_SEQ)
    assert set(probs) == set(LABELS)
    assert abs(sum(probs.values()) - 1.0) < 1e-3


def test_deterministic_and_fast():
    dl_predict(P1_SEQ)  # warm-up (model load)
    start = time.perf_counter()
    results = {dl_predict(P1_SEQ) for _ in range(20)}
    assert len(results) == 1
    assert (time.perf_counter() - start) / 20 < 0.05


def test_generator_is_reproducible_and_labels_follow_rule():
    a = generate_dataset(n=50, seed=7, label_noise=0.0)
    b = generate_dataset(n=50, seed=7, label_noise=0.0)
    assert all(np.array_equal(x["seq"], y["seq"]) for x, y in zip(a, b))
    assert all(r["label"] == label_sequence(r["seq"]) for r in a)


def test_rule_uses_trend_not_only_last_reading():
    last = [118, 92, 91]
    flat = np.array([last] * 5, dtype=float)
    worse = np.array([[100, 108, 95], [104, 103, 94], [109, 99, 93], [114, 95, 92], last], dtype=float)
    assert LABELS.index(label_sequence(worse)) > LABELS.index(label_sequence(flat))
