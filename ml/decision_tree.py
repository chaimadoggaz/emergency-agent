"""Train and visualize a baseline decision-tree classifier for M3."""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.tree import DecisionTreeClassifier, plot_tree

from .dataset import (
    LABELS,
    NUMERIC_FEATURES,
    SYMPTOM_FEATURES,
    load_dataset,
    rows_to_arrays,
    split_indices,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "ml" / "models"
RESULTS_PATH = ROOT / "report" / "ml_decision_tree.md"
FIGURES_DIR = ROOT / "report" / "figures" / "ml"
MODEL_PATH = MODEL_DIR / "decision_tree.json"

FEATURE_NAMES = NUMERIC_FEATURES + SYMPTOM_FEATURES
TOP_FEATURE_COUNT = 4


def train_and_select_depth() -> tuple[DecisionTreeClassifier, np.ndarray, np.ndarray, np.ndarray, dict]:
    rows = load_dataset()
    X, y = rows_to_arrays(rows)
    y_label_indices = np.asarray([LABELS.index(row["label"]) for row in rows])
    splits = split_indices(y_label_indices)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    best_model = None
    best_depth = None
    best_score = -1.0
    results = {}

    for depth in range(2, 16):
        model = DecisionTreeClassifier(
            max_depth=depth,
            criterion="gini",
            random_state=42,
        )
        model.fit(X[train], y[train])
        predictions = model.predict(X[validation])
        macro_f1 = f1_score(y[validation], predictions, average="macro")
        accuracy = accuracy_score(y[validation], predictions)
        results[depth] = {
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
        }
        if macro_f1 > best_score:
            best_score = macro_f1
            best_model = model
            best_depth = depth

    selection = {
        "selected_depth": best_depth,
        "validation_macro_f1": best_score,
        "depth_results": results,
    }
    assert best_model is not None
    return best_model, train, validation, test, selection


def save_feature_importances(model: DecisionTreeClassifier) -> list[tuple[str, float]]:
    rows = sorted(
        zip(FEATURE_NAMES, model.feature_importances_, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    output = ROOT / "report" / "ml_feature_importances.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", "importance"])
        writer.writerows(rows)

    return [(name, float(importance)) for name, importance in rows]


def plot_feature_importances(importances: list[tuple[str, float]]) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    names = [name for name, _ in importances]
    values = [value for _, value in importances]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.barh(names[::-1], values[::-1])
    axis.set_xlabel("Feature importance")
    axis.set_title("Decision Tree feature importances")
    plt.tight_layout()
    path = FIGURES_DIR / "decision_tree_feature_importances.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_top_feature_pairs(X: np.ndarray, y: np.ndarray, top_features: list[str]) -> list[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    indices = {name: index for index, name in enumerate(FEATURE_NAMES)}
    palette = {
        0: "#2ca02c",
        1: "#f0b429",
        2: "#e67e22",
        3: "#d62728",
    }

    paths = []
    for first_name, second_name in itertools.combinations(top_features, 2):
        first = indices[first_name]
        second = indices[second_name]
        figure, axis = plt.subplots(figsize=(8, 6))

        for label_index, label in enumerate(LABELS):
            mask = y == label_index
            if not mask.any():
                continue
            axis.scatter(
                X[mask, first],
                X[mask, second],
                s=18,
                alpha=0.55,
                color=palette[label_index],
                label=label,
            )

        axis.set_xlabel(first_name)
        axis.set_ylabel(second_name)
        axis.set_title(f"{first_name} vs {second_name}")
        axis.legend()
        plt.tight_layout()

        pair_name = f"{first_name}_vs_{second_name}"
        path = FIGURES_DIR / f"pair_{pair_name}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)

    return paths


def plot_decision_tree(model: DecisionTreeClassifier) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(18, 9))
    plot_tree(
        model,
        feature_names=list(FEATURE_NAMES),
        class_names=list(LABELS),
        filled=True,
        rounded=True,
        impurity=False,
        fontsize=7,
        ax=axis,
    )
    plt.tight_layout()
    path = FIGURES_DIR / "decision_tree.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main() -> None:
    model, train, validation, test, selection = train_and_select_depth()
    rows = load_dataset()
    X, y = rows_to_arrays(rows)

    importances = save_feature_importances(model)
    top_features = [name for name, _ in importances[:TOP_FEATURE_COUNT]]

    train_accuracy = accuracy_score(y[train], model.predict(X[train]))
    validation_accuracy = accuracy_score(y[validation], model.predict(X[validation]))
    test_predictions = model.predict(X[test])
    test_accuracy = accuracy_score(y[test], test_predictions)
    test_macro_precision = precision_recall_fscore_support(
        y[test], test_predictions, average="macro", zero_division=0
    )[0]
    test_macro_recall = precision_recall_fscore_support(
        y[test], test_predictions, average="macro", zero_division=0
    )[1]
    test_macro_f1 = f1_score(y[test], test_predictions, average="macro")

    report = {
        "seed": 42,
        "selected_depth": selection["selected_depth"],
        "train_accuracy": float(train_accuracy),
        "validation_accuracy": float(validation_accuracy),
        "validation_macro_f1": float(selection["validation_macro_f1"]),
        "test_accuracy": float(test_accuracy),
        "test_macro_precision": float(test_macro_precision),
        "test_macro_recall": float(test_macro_recall),
        "test_macro_f1": float(test_macro_f1),
        "top_features": top_features,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    importance_path = plot_feature_importances(importances)
    tree_path = plot_decision_tree(model)
    pair_paths = plot_top_feature_pairs(X, y, top_features)

    lines = [
        "# M3 Decision Tree results",
        "",
        f"Selected depth: **{selection['selected_depth']}**",
        f"Validation macro-F1: **{selection['validation_macro_f1']:.4f}**",
        f"Test accuracy: **{test_accuracy:.4f}**",
        f"Test macro-F1: **{test_macro_f1:.4f}**",
        "",
        "## Top features",
        "",
    ]
    lines.extend(
        f"- `{name}`: {importance:.4f}"
        for name, importance in importances[:TOP_FEATURE_COUNT]
    )
    lines.extend(["", "## Figures", "", f"- `{tree_path}`", f"- `{importance_path}`"])
    for path in pair_paths:
        lines.append(f"- `{path}`")

    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved model report to {MODEL_PATH}")
    print(f"Saved decision-tree report to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
