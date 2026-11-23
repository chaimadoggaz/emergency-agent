"""Tests for M3 dataset preparation and Decision Tree baseline."""

import numpy as np

from ml.dataset import LABELS, NUMERIC_FEATURES, SYMPTOM_FEATURES, load_dataset, rows_to_arrays
from ml.decision_tree import FEATURE_NAMES, TOP_FEATURE_COUNT, train_and_select_depth
from ml.knn import TOP_FEATURES, train_and_select_knn
from ml.logistic_regression import (
    C_VALUES,
    train_and_select_logistic_regression,
)
from ml.svm import C_VALUES as SVM_C_VALUES
from ml.svm import train_and_select_svm
from ml.benchmark import benchmark


def test_ml_dataset_contract_and_feature_matrix_shape():
    rows = load_dataset()
    X, y = rows_to_arrays(rows)

    assert len(rows) == 3000
    assert X.shape == (3000, len(NUMERIC_FEATURES) + len(SYMPTOM_FEATURES))
    assert y.shape == (3000,)
    assert set(row["label"] for row in rows) == set(LABELS)
    assert all(
        set(row["symptoms"]) <= set(SYMPTOM_FEATURES)
        for row in rows
    )


def test_decision_tree_selects_depth_and_top_features():
    model, train, validation, test, selection = train_and_select_depth()

    assert len(train) + len(validation) + len(test) == 3000
    assert 2 <= selection["selected_depth"] <= 15
    assert len(FEATURE_NAMES) == 13
    assert model.feature_importances_.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(model.feature_importances_).all()
    assert TOP_FEATURE_COUNT == 4


def test_knn_selects_scaled_top_features():
    model, train, validation, test, selection = train_and_select_knn()

    assert len(train) + len(validation) + len(test) == 3000
    assert selection["features"] == list(TOP_FEATURES)
    assert selection["selected_params"]["k"] in (3, 5, 7, 9, 11, 15, 21)
    assert model.named_steps["scaler"] is not None


def test_logistic_regression_selects_scaled_top_features():
    model, train, validation, test, selection = (
        train_and_select_logistic_regression()
    )

    assert len(train) + len(validation) + len(test) == 3000
    assert selection["features"] == ["hr", "bp", "resp_rate", "spo2"]
    assert selection["selected_params"]["C"] in C_VALUES
    assert model.named_steps["scaler"] is not None


def test_svm_selects_scaled_top_features():
    model, train, validation, test, selection = train_and_select_svm()

    assert len(train) + len(validation) + len(test) == 3000
    assert selection["features"] == ["hr", "bp", "resp_rate", "spo2"]
    assert selection["selected_params"]["C"] in SVM_C_VALUES
    assert selection["selected_params"]["kernel"] in ("linear", "rbf")
    assert model.named_steps["scaler"] is not None


def test_benchmark_selects_decision_tree():
    results, best_name = benchmark()

    assert best_name == "Decision Tree"
    assert set(results) == {
        "Decision Tree",
        "KNN",
        "Logistic Regression",
        "SVM",
    }
