"""Dataset loading, stratified train/validation/test splitting, leakage-free scaling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BUILTIN_DATASETS = ("breast_cancer", "noisy_synthetic", "digits")


@dataclass(frozen=True)
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_classes(self) -> int:
        return int(max(self.y_train.max(), self.y_val.max(), self.y_test.max())) + 1


def load_raw(name: str, csv_path: Optional[str] = None, target: Optional[str] = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (features, integer labels). `name` may be a built-in dataset or 'csv'."""
    if name == "breast_cancer":
        bunch = load_breast_cancer()
        return bunch.data, bunch.target
    if name == "digits":
        bunch = load_digits()
        return bunch.data, bunch.target
    if name == "noisy_synthetic":
        # Small, wide, 15% label noise: a deliberate stress test that rewards regularization.
        return make_classification(n_samples=800, n_features=40, n_informative=10, n_redundant=10,
                                   flip_y=0.15, class_sep=0.8, random_state=0)
    if name == "csv":
        if not csv_path or not target:
            raise ValueError("--csv and --target are required for a custom dataset")
        frame = pd.read_csv(Path(csv_path)).dropna()
        labels, _ = pd.factorize(frame[target])
        features = pd.get_dummies(frame.drop(columns=[target]), dtype=float)
        return features.to_numpy(dtype=float), labels
    raise ValueError(f"unknown dataset '{name}'. Choose from {BUILTIN_DATASETS} or 'csv'")


def make_split(X: np.ndarray, y: np.ndarray, seed: int, val_size: float = 0.2, test_size: float = 0.2) -> Split:
    """Stratified 60/20/20 split. The scaler is fitted on the training set ONLY (no leakage)."""
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size), stratify=y_rest, random_state=seed)
    scaler = StandardScaler().fit(X_train)
    return Split(scaler.transform(X_train), y_train, scaler.transform(X_val), y_val,
                 scaler.transform(X_test), y_test)
