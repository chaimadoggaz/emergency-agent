"""Synthetic vital-sign trajectory generator and labelling rule.

Each sample is a window of SEQ_LEN readings ``[hr, bp_sys, spo2]``.
Trajectory *patterns* only ensure coverage of situations; the risk *label*
comes from a documented scoring rule applied to the sequence itself:

    score = level_points(last reading) + trend_points(window) + acute_points(last step)

The level bands are inspired by the NEWS2 early-warning score. This is a
simulation for an educational project, not a clinical tool.

Run ``python -m dl.generator`` to (re)build ``data/timeseries/vitals_sequences.csv``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .constants import DATASET_PATH, DATASET_SIZE, FEATURES, LABELS, MIN_READINGS, RANGES, SEED, SEQ_LEN

# --------------------------------------------------------------------------
# Labelling rule
# --------------------------------------------------------------------------

# Score thresholds: score < 3 Low, < 6 Medium, < 10 High, otherwise Critical.
SCORE_THRESHOLDS = (3, 6, 10)


def _hr_level(hr: float) -> int:
    if hr <= 40 or hr >= 131:
        return 3
    if hr >= 111:
        return 2
    if hr <= 50 or hr >= 91:
        return 1
    return 0


def _bp_level(bp: float) -> int:
    if bp <= 90:
        return 3
    if bp <= 100:
        return 2
    if bp <= 110:
        return 1
    return 0


def _spo2_level(spo2: float) -> int:
    if spo2 <= 91:
        return 3
    if spo2 <= 93:
        return 2
    if spo2 <= 95:
        return 1
    return 0


def level_points(reading: Sequence[float]) -> int:
    """Severity of the most recent reading (0..9)."""
    hr, bp, spo2 = reading
    return _hr_level(hr) + _bp_level(bp) + _spo2_level(spo2)


def _slope(values: np.ndarray) -> float:
    """Least-squares slope per step."""
    x = np.arange(len(values), dtype=float)
    x -= x.mean()
    return float((x * (values - values.mean())).sum() / (x * x).sum())


def _banded(value: float, bands: Tuple[float, float, float], improving: float) -> int:
    """Points for a deterioration magnitude (positive = worse)."""
    if value >= bands[2]:
        return 3
    if value >= bands[1]:
        return 2
    if value >= bands[0]:
        return 1
    if value <= -improving:
        return -1
    return 0


def trend_points(seq: np.ndarray) -> int:
    """Direction and speed of change over the window (-3..9)."""
    hr_s = _slope(seq[:, 0])
    bp_s = _slope(seq[:, 1])
    spo2_s = _slope(seq[:, 2])
    # Deterioration = HR rising, BP falling, SpO2 falling.
    return (
        _banded(hr_s, (1.5, 3.0, 6.0), improving=3.0)
        + _banded(-bp_s, (1.2, 2.5, 5.0), improving=2.5)
        + _banded(-spo2_s, (0.4, 0.8, 1.5), improving=0.8)
    )


def acute_points(seq: np.ndarray) -> int:
    """Sudden change between the last two readings (0..3)."""
    d = seq[-1] - seq[-2]
    return int(d[0] >= 15) + int(-d[1] >= 15) + int(-d[2] >= 4)


def risk_score(seq: np.ndarray) -> int:
    seq = np.asarray(seq, dtype=float)
    return level_points(seq[-1]) + trend_points(seq) + acute_points(seq)


def score_to_label(score: int) -> str:
    for threshold, label in zip(SCORE_THRESHOLDS, LABELS):
        if score < threshold:
            return label
    return LABELS[-1]


def label_sequence(seq: np.ndarray) -> str:
    """Ground-truth label for a (SEQ_LEN, 3) sequence."""
    return score_to_label(risk_score(seq))


# --------------------------------------------------------------------------
# Trajectory patterns
# --------------------------------------------------------------------------

NOISE_SD = np.array([2.0, 3.0, 0.6])


def _mask(rng: np.random.Generator, keep: float = 0.8) -> np.ndarray:
    """Randomly drop variables from a trend (at least one is kept)."""
    m = rng.random(3) < keep
    if not m.any():
        m[rng.integers(3)] = True
    return m.astype(float)


def _linear(rng, base, step) -> np.ndarray:
    t = np.arange(SEQ_LEN, dtype=float)[:, None]
    return np.asarray(base, dtype=float)[None, :] + t * np.asarray(step)[None, :]


def _stable_normal(rng):
    base = [rng.uniform(58, 92), rng.uniform(110, 145), rng.uniform(95, 99.5)]
    return _linear(rng, base, [0, 0, 0])


def _stable_abnormal(rng):
    base = [rng.uniform(88, 128), rng.uniform(86, 115), rng.uniform(88, 96)]
    return _linear(rng, base, [0, 0, 0])


def _recovering(rng):
    base = [rng.uniform(100, 145), rng.uniform(78, 102), rng.uniform(84, 93)]
    step = np.array([-rng.uniform(2, 8), rng.uniform(2, 7), rng.uniform(0.5, 2.0)])
    return _linear(rng, base, step * _mask(rng))


def _slow_deterioration(rng):
    base = [rng.uniform(68, 102), rng.uniform(100, 138), rng.uniform(92, 99)]
    step = np.array([rng.uniform(1.5, 4.5), -rng.uniform(1.5, 4.5), -rng.uniform(0.3, 1.1)])
    return _linear(rng, base, step * _mask(rng))


def _rapid_deterioration(rng):
    base = [rng.uniform(72, 112), rng.uniform(95, 132), rng.uniform(90, 98)]
    step = np.array([rng.uniform(5, 10), -rng.uniform(4.5, 9), -rng.uniform(1.2, 3.0)])
    return _linear(rng, base, step * _mask(rng))


def _acute_late(rng):
    """Flat trajectory, then a sudden change on the last 1 or 2 readings."""
    seq = _stable_normal(rng) if rng.random() < 0.7 else _stable_abnormal(rng)
    jump = np.array([rng.uniform(8, 35), -rng.uniform(8, 35), -rng.uniform(2, 8)])
    jump *= _mask(rng, keep=0.7)
    if rng.random() < 0.5:
        seq[-1] += jump
    else:
        seq[-2] += jump / 2
        seq[-1] += jump
    return seq


PATTERNS: Dict[str, Callable[[np.random.Generator], np.ndarray]] = {
    "stable_normal": _stable_normal,
    "stable_abnormal": _stable_abnormal,
    "recovering": _recovering,
    "slow_deterioration": _slow_deterioration,
    "rapid_deterioration": _rapid_deterioration,
    "acute_late": _acute_late,
}
PATTERN_WEIGHTS = {
    "stable_normal": 0.30,
    "stable_abnormal": 0.15,
    "recovering": 0.15,
    "slow_deterioration": 0.17,
    "rapid_deterioration": 0.10,
    "acute_late": 0.13,
}


def clip_and_round(seq: np.ndarray) -> np.ndarray:
    lows = np.array([RANGES[k][0] for k in FEATURES])
    highs = np.array([RANGES[k][1] for k in FEATURES])
    return np.round(np.clip(seq, lows, highs))


def pad_sequence(readings: np.ndarray) -> np.ndarray:
    """Use the last SEQ_LEN readings; left-pad shorter ones with the earliest."""
    readings = np.asarray(readings, dtype=float)[-SEQ_LEN:]
    missing = SEQ_LEN - len(readings)
    if missing > 0:
        readings = np.vstack([np.repeat(readings[:1], missing, axis=0), readings])
    return readings


def generate_sample(rng: np.random.Generator, pattern: str, n_real: int = SEQ_LEN) -> np.ndarray:
    seq = PATTERNS[pattern](rng) + rng.normal(0, NOISE_SD, size=(SEQ_LEN, 3))
    seq = clip_and_round(seq)
    if n_real < SEQ_LEN:
        # Same padding as dl_predict uses at inference time for 3-4 readings.
        seq = pad_sequence(seq[-n_real:])
    return seq


def generate_dataset(
    n: int = DATASET_SIZE,
    seed: int = SEED,
    label_noise: float = 0.03,
    short_fraction: float = 0.2,
) -> List[dict]:
    """Generate ``n`` labelled sequences.

    ``short_fraction`` of samples have only 3-4 real readings (padded), so the
    model is trained on the same padding it sees in production.
    ``label_noise`` of labels are moved to an adjacent class to simulate
    imperfect annotation.
    """
    rng = np.random.default_rng(seed)
    names = list(PATTERN_WEIGHTS)
    probs = np.array([PATTERN_WEIGHTS[k] for k in names])
    rows = []
    for i in range(n):
        pattern = names[rng.choice(len(names), p=probs / probs.sum())]
        n_real = SEQ_LEN
        if rng.random() < short_fraction:
            n_real = int(rng.integers(MIN_READINGS, SEQ_LEN))
        seq = generate_sample(rng, pattern, n_real)
        score = risk_score(seq)
        clean = score_to_label(score)
        idx = LABELS.index(clean)
        if rng.random() < label_noise:
            idx = int(np.clip(idx + rng.choice([-1, 1]), 0, len(LABELS) - 1))
        rows.append(
            {
                "id": i,
                "pattern": pattern,
                "n_real": n_real,
                "seq": seq,
                "score": score,
                "clean_label": clean,
                "label": LABELS[idx],
            }
        )
    return rows


# --------------------------------------------------------------------------
# CSV persistence
# --------------------------------------------------------------------------

_SEQ_COLS = [f"{f}_{t}" for t in range(1, SEQ_LEN + 1) for f in ("hr", "bp", "spo2")]
_COLUMNS = ["id", "pattern", "n_real", *_SEQ_COLS, "score", "clean_label", "label"]


def save_dataset(rows: List[dict], path: Path = DATASET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(_COLUMNS)
        for r in rows:
            flat = [int(v) for v in r["seq"].reshape(-1)]
            writer.writerow([r["id"], r["pattern"], r["n_real"], *flat, r["score"], r["clean_label"], r["label"]])
    return path


def load_dataset(path: Path = DATASET_PATH) -> List[dict]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            seq = np.array([float(rec[c]) for c in _SEQ_COLS]).reshape(SEQ_LEN, 3)
            rows.append(
                {
                    "id": int(rec["id"]),
                    "pattern": rec["pattern"],
                    "n_real": int(rec["n_real"]),
                    "seq": seq,
                    "score": int(rec["score"]),
                    "clean_label": rec["clean_label"],
                    "label": rec["label"],
                }
            )
    return rows


def main() -> None:
    rows = generate_dataset()
    path = save_dataset(rows)
    counts = {lab: sum(r["label"] == lab for r in rows) for lab in LABELS}
    print(f"Saved {len(rows)} sequences to {path}")
    for lab, c in counts.items():
        print(f"  {lab:<8} {c:5d} ({c / len(rows):.1%})")


if __name__ == "__main__":
    main()
