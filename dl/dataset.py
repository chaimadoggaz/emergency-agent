"""Splitting, normalisation and feature construction for the DL models."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from .constants import LABELS, SEED


def rows_to_arrays(rows: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Return X (N, SEQ_LEN, 3) raw vitals and y (N,) class indices."""
    X = np.stack([r["seq"] for r in rows]).astype(np.float32)
    y = np.array([LABELS.index(r["label"]) for r in rows], dtype=np.int64)
    return X, y


def split_indices(y: np.ndarray, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Stratified 70 / 15 / 15 split, deterministic for a given seed."""
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return {"train": train, "val": val, "test": test}


def subsample_train(splits: Dict[str, np.ndarray], n_train: int | None, seed: int = SEED) -> Dict[str, np.ndarray]:
    """Use only the first ``n_train`` sequences of a fixed shuffle of the train split.

    Subsets are nested (5k is contained in 10k, ...) and val/test never change,
    so results for different training sizes are directly comparable.
    """
    if n_train is None or n_train >= len(splits["train"]):
        return splits
    order = np.random.default_rng(seed).permutation(splits["train"])
    return {**splits, "train": np.sort(order[:n_train])}


def fit_normalizer(X_train: np.ndarray) -> Dict[str, list]:
    """Per-variable mean/std of values and of step differences (train set only)."""
    diffs = np.diff(X_train, axis=1)
    return {
        "mean": X_train.reshape(-1, 3).mean(0).tolist(),
        "std": (X_train.reshape(-1, 3).std(0) + 1e-6).tolist(),
        "diff_std": (diffs.reshape(-1, 3).std(0) + 1e-6).tolist(),
    }


def featurize(X: np.ndarray, norm: Dict[str, list]) -> np.ndarray:
    """Build model input: z-scored vitals + scaled step differences (6 channels).

    The first difference is 0 for the first reading. Input (N, T, 3) -> (N, T, 6).
    """
    X = np.asarray(X, dtype=np.float32)
    mean = np.asarray(norm["mean"], dtype=np.float32)
    std = np.asarray(norm["std"], dtype=np.float32)
    dstd = np.asarray(norm["diff_std"], dtype=np.float32)
    values = (X - mean) / std
    diffs = np.concatenate([np.zeros_like(X[:, :1]), np.diff(X, axis=1)], axis=1) / dstd
    return np.concatenate([values, diffs], axis=2).astype(np.float32)
