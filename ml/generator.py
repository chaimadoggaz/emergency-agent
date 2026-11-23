"""Synthetic tabular patient data generator for the M3 machine-learning module."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


LABELS = ("Low", "Medium", "High", "Critical")
SYMPTOMS = (
    "ChestPain",
    "ShortnessOfBreath",
    "Fever",
    "AbdominalPain",
    "Headache",
    "Dizziness",
    "Trauma",
)

DATASET_SIZE = 3000
SEED = 42
LABEL_NOISE = 0.03

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "labeled_data_for_ml" / "patients.csv"


def score_patient(
    age: int,
    hr: int,
    bp: int,
    spo2: int,
    temp: float,
    resp_rate: int,
    symptoms: Sequence[str],
) -> int:
    """Calculate a documented synthetic urgency score."""
    score = 0

    if hr <= 40 or hr >= 131:
        score += 3
    elif hr <= 50 or hr >= 111:
        score += 2
    elif hr >= 91:
        score += 1

    if bp < 70:
        score += 3
    elif bp < 90:
        score += 2
    elif bp < 110:
        score += 1

    if spo2 <= 88:
        score += 3
    elif spo2 <= 92:
        score += 2
    elif spo2 <= 95:
        score += 1

    if temp >= 39.5 or temp <= 35:
        score += 2
    elif temp >= 38.5:
        score += 1

    if resp_rate >= 30:
        score += 3
    elif resp_rate >= 24:
        score += 2
    elif resp_rate >= 20:
        score += 1

    if age >= 75:
        score += 1

    if "ChestPain" in symptoms:
        score += 2
    if "ShortnessOfBreath" in symptoms:
        score += 2
    if "Trauma" in symptoms:
        score += 2
    if "Fever" in symptoms:
        score += 1
    if "AbdominalPain" in symptoms:
        score += 1
    if "Headache" in symptoms:
        score += 1
    if "Dizziness" in symptoms:
        score += 1

    return score


def score_to_label(score: int) -> str:
    if score < 3:
        return "Low"
    if score < 6:
        return "Medium"
    if score < 10:
        return "High"
    return "Critical"


def _generate_symptoms(rng: np.random.Generator) -> List[str]:
    count = int(rng.choice([0, 1, 1, 1, 2, 2, 3], p=None))
    return sorted(rng.choice(SYMPTOMS, size=count, replace=False).tolist())


def generate_dataset(
    n: int = DATASET_SIZE,
    seed: int = SEED,
    label_noise: float = LABEL_NOISE,
) -> List[dict]:
    rng = np.random.default_rng(seed)
    rows: List[dict] = []

    patterns = ("low", "medium", "high", "critical")
    pattern_weights = np.array([0.30, 0.30, 0.25, 0.15])

    for i in range(n):
        pattern = patterns[int(rng.choice(len(patterns), p=pattern_weights))]

        if pattern == "low":
            age = int(rng.integers(18, 61))
            hr = int(rng.integers(58, 93))
            bp = int(rng.integers(110, 146))
            spo2 = int(rng.integers(95, 100))
            temp = round(float(rng.uniform(36.5, 37.8)), 1)
            resp_rate = int(rng.integers(12, 20))
        elif pattern == "medium":
            age = int(rng.integers(18, 81))
            hr = int(rng.integers(88, 116))
            bp = int(rng.integers(95, 131))
            spo2 = int(rng.integers(92, 97))
            temp = round(float(rng.uniform(37.0, 38.8)), 1)
            resp_rate = int(rng.integers(18, 24))
        elif pattern == "high":
            age = int(rng.integers(30, 91))
            hr = int(rng.integers(105, 145))
            bp = int(rng.integers(82, 116))
            spo2 = int(rng.integers(88, 96))
            temp = round(float(rng.uniform(37.5, 39.5)), 1)
            resp_rate = int(rng.integers(21, 29))
        else:
            age = int(rng.integers(45, 91))
            hr = int(rng.integers(120, 166))
            bp = int(rng.integers(55, 101))
            spo2 = int(rng.integers(78, 92))
            temp = round(float(rng.uniform(35.5, 40.5)), 1)
            resp_rate = int(rng.integers(28, 36))

        symptoms = _generate_symptoms(rng)
        score = score_patient(age, hr, bp, spo2, temp, resp_rate, symptoms)
        clean_label = score_to_label(score)

        label = clean_label
        if rng.random() < label_noise:
            clean_index = LABELS.index(clean_label)
            direction = int(rng.choice([-1, 1]))
            label = LABELS[int(np.clip(clean_index + direction, 0, len(LABELS) - 1))]

        rows.append(
            {
                "id": f"P{i + 1}",
                "pattern": pattern,
                "age": age,
                "hr": hr,
                "bp": bp,
                "spo2": spo2,
                "temp": temp,
                "resp_rate": resp_rate,
                "symptoms": "|".join(symptoms),
                "score": score,
                "clean_label": clean_label,
                "label": label,
            }
        )

    return rows


def save_dataset(rows: List[dict], path: Path = DATASET_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "id",
        "pattern",
        "age",
        "hr",
        "bp",
        "spo2",
        "temp",
        "resp_rate",
        "symptoms",
        "score",
        "clean_label",
        "label",
    )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    rows = generate_dataset()
    path = save_dataset(rows)
    counts: Dict[str, int] = {
        label: sum(row["label"] == label for row in rows)
        for label in LABELS
    }
    print(f"Saved {len(rows)} patients to {path}")
    for label in LABELS:
        print(f"  {label:<8} {counts[label]:4d} ({counts[label] / len(rows):.1%})")


if __name__ == "__main__":
    main()
