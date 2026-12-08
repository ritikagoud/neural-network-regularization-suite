"""Training loop with per-epoch train/validation tracking and optional early stopping."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .data import Split
from .nn import MLP, Adam, softmax_cross_entropy


@dataclass(frozen=True)
class TrainConfig:
    hidden: tuple[int, ...] = (256, 256)
    dropout: float = 0.0
    weight_decay: float = 0.0           # L2 strength (coupled, applied to weights only)
    lr: float = 1e-3
    epochs: int = 300
    batch_size: int = 32
    patience: Optional[int] = None      # None disables early stopping


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    best_epoch: int = 0                 # 1-indexed epoch with the lowest validation loss
    epochs_run: int = 0
    final_epoch: int = 0                # epoch the returned model corresponds to (best if restored)


def evaluate(model: MLP, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(cross-entropy, accuracy) with dropout OFF and no regularisation penalty, so every model's
    curve measures the same quantity and is directly comparable."""
    logits, _ = model.forward(X)
    loss, _ = softmax_cross_entropy(logits, y)
    return loss, float((logits.argmax(axis=1) == y).mean())


def train(split: Split, cfg: TrainConfig, seed: int) -> tuple[MLP, History]:
    """Train one model. With early stopping the best-validation weights are restored."""
    init_rng, batch_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    model = MLP(split.n_features, cfg.hidden, split.n_classes, cfg.dropout, init_rng)
    optimizer = Adam(model.parameters(), MLP.decay_flags(len(model.weights)), cfg.lr, cfg.weight_decay)

    history, best_loss, best_weights, since_best = History(), np.inf, None, 0
    n = len(split.y_train)
    for epoch in range(1, cfg.epochs + 1):
        order = batch_rng.permutation(n)
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            _, grads = model.loss_and_grads(split.X_train[idx], split.y_train[idx], batch_rng)
            optimizer.step(grads)

        tr_loss, tr_acc = evaluate(model, split.X_train, split.y_train)
        va_loss, va_acc = evaluate(model, split.X_val, split.y_val)
        history.train_loss.append(tr_loss)
        history.val_loss.append(va_loss)
        history.train_acc.append(tr_acc)
        history.val_acc.append(va_acc)
        history.epochs_run = epoch

        if va_loss < best_loss:
            best_loss, history.best_epoch, since_best = va_loss, epoch, 0
            if cfg.patience is not None:
                best_weights = model.snapshot()
        else:
            since_best += 1
            if cfg.patience is not None and since_best >= cfg.patience:
                break

    history.final_epoch = history.epochs_run
    if best_weights is not None:
        model.restore(best_weights)
        history.final_epoch = history.best_epoch
    return model, history
