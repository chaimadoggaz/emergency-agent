"""SVM benchmark for the M3 machine-learning module."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
MODEL_PATH = MODEL_DIR / "svm.joblib"
REPORT_PATH = ROOT / "report" / "ml_svm.md"
RESULTS_PATH = ROOT / "report" / "ml_svm.json"

TOP_FEATURES = ("hr", "bp", "resp_rate", "spo2")
C_VALUES = (0.1, 1.0, 10.0, 100.0)
KERNELS = ("linear", "rbf")


def select_feature_columns() -> list[int]:
    feature_names = NUMERIC_FEATURES + SYMPTOM_FEATURES
    indices = {name: index for index, name in enumerate(feature_names)}
    return [indices[name] for name in TOP_FEATURES]


def train_and_select_svm() -> tuple[Pipeline, np.ndarray, np.ndarray, np.ndarray, dict]:
    rows = load_dataset()
    X, y = rows_to_arrays(rows)
    y_label_indices = np.asarray([LABELS.index(row["label"]) for row in rows])
    splits = split_indices(y_label_indices)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    columns = select_feature_columns()

    best_model = None
    best_params = None
    best_score = -1.0
    candidates = {}

    for kernel in KERNELS:
        for c_value in C_VALUES:
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        SVC(
                            C=c_value,
                            kernel=kernel,
                            gamma="scale",
                            probability=True,
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(X[np.ix_(train, columns)], y[train])
            predictions = model.predict(X[np.ix_(validation, columns)])
            accuracy = accuracy_score(y[validation], predictions)
            macro_f1 = f1_score(y[validation], predictions, average="macro")

            key = f"C={c_value}, kernel={kernel}"
            candidates[key] = {
                "accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
            }
            if macro_f1 > best_score:
                best_score = macro_f1
                best_params = {"C": c_value, "kernel": kernel}
                best_model = model

    assert best_model is not None
    assert best_params is not None

    selection = {
        "features": list(TOP_FEATURES),
        "selected_params": best_params,
        "validation_macro_f1": best_score,
        "candidates": candidates,
    }
    return best_model, train, validation, test, selection


def main() -> None:
    model, train, validation, test, selection = train_and_select_svm()
    rows = load_dataset()
    X, y = rows_to_arrays(rows)
    columns = select_feature_columns()
    X_selected = X[:, columns]

    train_predictions = model.predict(X_selected[train])
    validation_predictions = model.predict(X_selected[validation])
    test_predictions = model.predict(X_selected[test])

    train_accuracy = accuracy_score(y[train], train_predictions)
    validation_accuracy = accuracy_score(y[validation], validation_predictions)
    test_accuracy = accuracy_score(y[test], test_predictions)
    test_macro_precision = precision_recall_fscore_support(
        y[test],
        test_predictions,
        average="macro",
        zero_division=0,
    )[0]
    test_macro_recall = precision_recall_fscore_support(
        y[test],
        test_predictions,
        average="macro",
        zero_division=0,
    )[1]
    test_macro_f1 = f1_score(y[test], test_predictions, average="macro")
    test_report = classification_report(
        y[test],
        test_predictions,
        target_names=list(LABELS),
        digits=4,
        zero_division=0,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "feature_names": list(TOP_FEATURES),
            "feature_columns": columns,
            "labels": list(LABELS),
        },
        MODEL_PATH,
    )

    result = {
        "seed": 42,
        "features": list(TOP_FEATURES),
        "selected_params": selection["selected_params"],
        "train_accuracy": float(train_accuracy),
        "validation_accuracy": float(validation_accuracy),
        "validation_macro_f1": float(selection["validation_macro_f1"]),
        "test_accuracy": float(test_accuracy),
        "test_macro_precision": float(test_macro_precision),
        "test_macro_recall": float(test_macro_recall),
        "test_macro_f1": float(test_macro_f1),
    }
    RESULTS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# M3 SVM benchmark",
        "",
        f"Features: **{', '.join(TOP_FEATURES)}**",
        f"Selected parameters: **C={selection['selected_params']['C']}**, "
        f"kernel={selection['selected_params']['kernel']}",
        f"Validation macro-F1: **{selection['validation_macro_f1']:.4f}**",
        f"Validation accuracy: **{validation_accuracy:.4f}**",
        f"Test accuracy: **{test_accuracy:.4f}**",
        f"Test macro precision: **{test_macro_precision:.4f}**",
        f"Test macro recall: **{test_macro_recall:.4f}**",
        f"Test macro-F1: **{test_macro_f1:.4f}**",
        "",
        "## Test classification report",
        "",
        "```text",
        test_report.rstrip(),
        "```",
        "",
        "## Candidate results",
        "",
        "| Candidate | Accuracy | Macro-F1 |",
        "|---|---:|---:|",
    ]
    for candidate, metrics in selection["candidates"].items():
        lines.append(
            f"| `{candidate}` | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} |"
        )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(result, indent=2))
    print("\nTest classification report:")
    print(test_report)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
