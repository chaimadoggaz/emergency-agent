"""Visualize M3 dataset and split distributions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .dataset import DATASET_PATH, LABELS, NUMERIC_FEATURES, SPLIT_DIR


FIGURES_DIR = Path(__file__).resolve().parents[1] / "report" / "figures" / "ml"


def plot_split_distribution(output_dir: Path = FIGURES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_frames = {
        name: pd.read_csv(SPLIT_DIR / f"{name}.csv")
        for name in ("train", "validation", "test")
    }

    counts = pd.DataFrame(
        {
            name: frame["label"].value_counts()
            for name, frame in split_frames.items()
        }
    ).reindex(LABELS).fillna(0)

    counts.plot(kind="bar", figsize=(9, 5))
    plt.title("M3 label distribution by split")
    plt.xlabel("Risk label")
    plt.ylabel("Number of patients")
    plt.xticks(rotation=0)
    plt.tight_layout()

    path = output_dir / "label_distribution_by_split.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_numeric_features(output_dir: Path = FIGURES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATASET_PATH)

    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes_flat = axes.ravel()
    for axis, feature in zip(axes_flat, NUMERIC_FEATURES):
        axis.hist(frame[feature], bins=30, edgecolor="black", alpha=0.75)
        axis.set_title(feature)
        axis.set_xlabel(feature)
        axis.set_ylabel("Count")

    plt.suptitle("M3 numeric feature distributions")
    plt.tight_layout()

    path = output_dir / "numeric_feature_distributions.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def main() -> None:
    if not SPLIT_DIR.exists():
        raise FileNotFoundError(
            "Run `python -m ml.dataset` before visualizing the M3 dataset."
        )
    split_path = plot_split_distribution()
    feature_path = plot_numeric_features()
    print(f"Saved {split_path}")
    print(f"Saved {feature_path}")


if __name__ == "__main__":
    main()
