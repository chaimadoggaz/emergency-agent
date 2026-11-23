"""Benchmark all M3 models and select the model used for production."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "report" / "ml_benchmark.md"
RESULTS_PATH = ROOT / "report" / "ml_benchmark.json"
BEST_MODEL_PATH = ROOT / "ml" / "models" / "best_model.json"


def load_results() -> dict[str, dict]:
    paths = {
        "Decision Tree": ROOT / "ml" / "models" / "decision_tree.json",
        "KNN": ROOT / "report" / "ml_knn.json",
        "Logistic Regression": ROOT / "report" / "ml_logistic_regression.json",
        "SVM": ROOT / "report" / "ml_svm.json",
    }
    return {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in paths.items()
    }


def benchmark() -> tuple[dict[str, dict], str]:
    results = load_results()
    best_name = max(
        results,
        key=lambda name: results[name]["validation_macro_f1"],
    )
    return results, best_name


def main() -> None:
    results, best_name = benchmark()

    comparison = {
        "selection_metric": "validation_macro_f1",
        "best_model": best_name,
        "models": results,
    }
    RESULTS_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_PATH.write_text(
        json.dumps(
            {
                "model": best_name,
                "selection_metric": "validation_macro_f1",
                "validation_macro_f1": results[best_name]["validation_macro_f1"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# M3 model benchmark",
        "",
        "Models are compared on the fixed test set. "
        "The winner is selected only from validation macro-F1.",
        "",
        "| Model | Train accuracy | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro precision | Test macro recall | Test macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            "| "
            + " | ".join(
                (
                    name,
                    f"{result['train_accuracy']:.4f}",
                    f"{result['validation_accuracy']:.4f}",
                    f"{result['validation_macro_f1']:.4f}",
                    f"{result['test_accuracy']:.4f}",
                    f"{result['test_macro_precision']:.4f}",
                    f"{result['test_macro_recall']:.4f}",
                    f"{result['test_macro_f1']:.4f}",
                )
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Selected model",
            "",
            f"**{best_name}**",
            "",
            f"Validation macro-F1: **{results[best_name]['validation_macro_f1']:.4f}**",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(comparison, indent=2))
    print(f"Saved benchmark report to {REPORT_PATH}")
    print(f"Saved selected model to {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
