"""Dataset loading, stratified splitting, and feature encoding for M3."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split


LABELS = ("Low", "Medium", "High", "Critical")
NUMERIC_FEATURES = ("age", "hr", "bp", "spo2", "temp", "resp_rate")
SYMPTOM_FEATURES = (
    "ChestPain",
    "ShortnessOfBreath",
    "Fever",
    "AbdominalPain",
    "Headache",
    "Dizziness",
    "Trauma",
)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "labeled_data_for_ml" / "patients.csv"
SPLIT_DIR = DATASET_PATH.parent / "splits"


def load_dataset(path: Path = DATASET_PATH) -> List[dict]:
    rows: List[dict] = []
    with Path(path).open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            parsed = dict(row)
            for name in NUMERIC_FEATURES:
                parsed[name] = float(parsed[name])
            for name in ("age", "hr", "bp", "spo2", "resp_rate"):
                parsed[name] = int(parsed[name])
            parsed["symptoms"] = [
                symptom
                for symptom in parsed["symptoms"].split("|")
                if symptom
            ]
            rows.append(parsed)
    return rows


def split_indices(y: np.ndarray, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Create deterministic stratified train/validation/test indices."""
    indices = np.arange(len(y))
    train, rest = train_test_split(
        indices,
        test_size=0.30,
        stratify=y,
        random_state=seed,
    )
    validation, test = train_test_split(
        rest,
        test_size=0.50,
        stratify=y[rest],
        random_state=seed,
    )
    return {
        "train": train,
        "validation": validation,
        "test": test,
    }


def rows_to_arrays(rows: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Encode numeric and one-hot symptom features and class labels."""
    features: List[List[float]] = []
    for row in rows:
        numeric = [float(row[name]) for name in NUMERIC_FEATURES]
        symptoms = set(row["symptoms"])
        symptom_flags = [float(name in symptoms) for name in SYMPTOM_FEATURES]
        features.append(numeric + symptom_flags)

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray([LABELS.index(row["label"]) for row in rows], dtype=np.int64)
    return X, y


def save_splits(
    rows: List[dict],
    splits: Dict[str, np.ndarray],
    output_dir: Path = SPLIT_DIR,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    fieldnames = list(rows[0].keys())
    fieldnames[fieldnames.index("symptoms")] = "symptoms"

    for name, indices in splits.items():
        path = output_dir / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for index in indices:
                row = dict(rows[index])
                row["symptoms"] = "|".join(row["symptoms"])
                writer.writerow(row)
        paths[name] = path

    return paths


def main() -> None:
    rows = load_dataset()
    labels = np.asarray([LABELS.index(row["label"]) for row in rows])
    splits = split_indices(labels)
    paths = save_splits(rows, splits)

    print(
        f"Prepared {len(rows)} rows "
        "(70% train / 15% validation / 15% test)"
    )
    for name in ("train", "validation", "test"):
        print(f"  {name:<10} {len(splits[name]):4d} -> {paths[name]}")

    X, y = rows_to_arrays(rows)
    print(f"  feature matrix: {X.shape}; label matrix: {y.shape}")


if __name__ == "__main__":
    main()
