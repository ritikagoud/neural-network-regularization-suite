"""A small MLP classifier in NumPy: ReLU, softmax cross-entropy, inverted dropout, Adam with L2."""
from __future__ import annotations

from typing import Optional

import numpy as np


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy and class probabilities (numerically stable)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(len(y)), y].mean()
    return float(loss), np.exp(log_probs)


class MLP:
    """Fully connected network. Dropout is active only when an `rng` is passed to `forward`."""

    def __init__(self, n_in: int, hidden: tuple[int, ...], n_out: int, dropout: float, rng: np.random.Generator):
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        sizes = [n_in, *hidden, n_out]
        self.dropout = dropout
        # He initialisation suits ReLU layers.
        self.weights = [rng.normal(0.0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]

    # ---- parameters (weights first, biases second per layer) ----
    def parameters(self) -> list[np.ndarray]:
        return [p for pair in zip(self.weights, self.biases) for p in pair]

    @staticmethod
    def decay_flags(n_layers: int) -> list[bool]:
        """L2 applies to weights only, never to biases."""
        return [flag for _ in range(n_layers) for flag in (True, False)]

    def snapshot(self) -> list[np.ndarray]:
        return [p.copy() for p in self.parameters()]

    def restore(self, snapshot: list[np.ndarray]) -> None:
        for param, saved in zip(self.parameters(), snapshot):
            param[...] = saved

    # ---- forward / backward ----
    def forward(self, X: np.ndarray, rng: Optional[np.random.Generator] = None):
        """Return (logits, cache). Training mode (dropout on) iff `rng` is given."""
        cache, activation = [], X
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = activation @ W + b
            if i == last:
                cache.append((activation, None, None))
                return z, cache
            h, mask = np.maximum(z, 0.0), None
            if rng is not None and self.dropout > 0.0:
                keep = 1.0 - self.dropout
                mask = (rng.random(h.shape) < keep) / keep          # inverted dropout
                h = h * mask
            cache.append((activation, z, mask))
            activation = h
        raise AssertionError("unreachable")

    def backward(self, cache, dlogits: np.ndarray) -> list[np.ndarray]:
        """Gradients in the same order as `parameters()`."""
        grads: list[np.ndarray] = []
        d = dlogits                                   # gradient w.r.t. the current layer's pre-activation
        for i in reversed(range(len(self.weights))):
            a_in = cache[i][0]
            grads.extend([d.sum(axis=0), a_in.T @ d])  # reversed order; flipped below
            if i > 0:
                da = d @ self.weights[i].T
                _, z_prev, mask_prev = cache[i - 1]
                if mask_prev is not None:
                    da = da * mask_prev
                d = da * (z_prev > 0.0)
        grads.reverse()
        return grads

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(X)
        return softmax_cross_entropy(logits, np.zeros(len(X), dtype=int))[1]

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator):
        logits, cache = self.forward(X, rng)
        loss, probs = softmax_cross_entropy(logits, y)
        dlogits = probs
        dlogits[np.arange(len(y)), y] -= 1.0
        return loss, self.backward(cache, dlogits / len(y))


class Adam:
    """Adam with coupled L2 regularisation (`weight_decay` * w added to the gradient of weights)."""

    def __init__(self, params: list[np.ndarray], decay_flags: list[bool], lr: float, weight_decay: float,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        self.params, self.decay_flags = params, decay_flags
        self.lr, self.weight_decay, self.betas, self.eps = lr, weight_decay, betas, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.betas
        for p, g, m, v, decay in zip(self.params, grads, self.m, self.v, self.decay_flags):
            if decay and self.weight_decay:
                g = g + self.weight_decay * p
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= self.lr * (m / (1 - b1 ** self.t)) / (np.sqrt(v / (1 - b2 ** self.t)) + self.eps)
