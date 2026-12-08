"""Held-out test metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from .nn import MLP, softmax_cross_entropy


def test_metrics(model: MLP, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    logits, _ = model.forward(X)
    loss, probs = softmax_cross_entropy(logits, y)
    pred = probs.argmax(axis=1)
    if probs.shape[1] == 2:
        auc = roc_auc_score(y, probs[:, 1])
    else:
        auc = roc_auc_score(y, probs, multi_class="ovr")
    return {"test_loss": loss, "test_acc": float((pred == y).mean()),
            "test_f1": float(f1_score(y, pred, average="macro")), "test_auc": float(auc)}
