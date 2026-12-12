"""A multilayer perceptron for pair classification, from scratch.

Only NumPy is used: He initialisation, ReLU hidden layers, a single
logit output, binary cross-entropy loss, manual backpropagation and
the Adam optimiser.

Class imbalance is severe (contacts are a few percent of candidate
pairs), so training uses *balanced pair sampling*: every epoch sees
all positive pairs plus an equal number of randomly drawn negatives.
Evaluation always uses all pairs.  Balanced sampling shifts the
predicted probabilities upward relative to the true base rate, so the
outputs should be read as ranking scores rather than calibrated
probabilities -- all headline metrics here are ranking metrics.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


class MLPClassifier:
    """MLP with ReLU hidden layers and a single logit output."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (128, 64),
                 seed: int = 0, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-4) -> None:
        rng = np.random.default_rng(seed)
        dims = (input_dim, *hidden_dims, 1)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            # He initialisation suits ReLU activations.
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self._adam_m = [np.zeros_like(w) for w in self.weights] + \
                       [np.zeros_like(b) for b in self.biases]
        self._adam_v = [np.zeros_like(w) for w in self.weights] + \
                       [np.zeros_like(b) for b in self.biases]
        self._step = 0
        self.history: list[dict[str, float]] = []

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------

    def _forward(self, X: np.ndarray):
        """Return (logits, activations, pre_activations) for backprop."""
        activations = [X]
        pre_activations = []
        hidden = X
        for layer in range(len(self.weights) - 1):
            z = hidden @ self.weights[layer] + self.biases[layer]
            pre_activations.append(z)
            hidden = np.maximum(z, 0.0)
            activations.append(hidden)
        logits = (hidden @ self.weights[-1] + self.biases[-1]).ravel()
        return logits, activations, pre_activations

    def loss_and_gradients(self, X: np.ndarray, y: np.ndarray):
        """Mean BCE loss (plus L2) and gradients w.r.t. all parameters.

        Returns ``(loss, grad_weights, grad_biases)``.  Exposed for the
        numerical gradient check in the test suite.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)
        logits, activations, pre_activations = self._forward(X)
        # Stable BCE from logits: log(1 + exp(z)) - y*z.
        bce = np.mean(np.logaddexp(0.0, logits) - y * logits)
        l2 = 0.5 * self.weight_decay * sum(
            float((w ** 2).sum()) for w in self.weights)
        loss = float(bce + l2)

        delta = (sigmoid(logits) - y) / n          # d loss / d logits
        grad_weights: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        grad_biases: list[np.ndarray] = [np.empty(0)] * len(self.biases)
        for layer in reversed(range(len(self.weights))):
            if layer == len(self.weights) - 1:
                grad_weights[layer] = (activations[layer].T @ delta[:, None]
                                       + self.weight_decay
                                       * self.weights[layer])
                grad_biases[layer] = np.array([delta.sum()])
                delta = (delta[:, None] @ self.weights[layer].T).ravel() \
                    if len(self.weights) > 1 else delta
                # delta now has shape (n, hidden_last); handled below.
                delta_matrix = delta.reshape(n, -1) \
                    if len(self.weights) > 1 else None
            else:
                delta_matrix = delta_matrix * (pre_activations[layer] > 0)
                grad_weights[layer] = (activations[layer].T @ delta_matrix
                                       + self.weight_decay
                                       * self.weights[layer])
                grad_biases[layer] = delta_matrix.sum(axis=0)
                if layer > 0:
                    delta_matrix = delta_matrix @ self.weights[layer].T
        return loss, grad_weights, grad_biases

    def _adam_update(self, grad_weights, grad_biases) -> None:
        self._step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        params = self.weights + self.biases
        grads = grad_weights + grad_biases
        for idx, (param, grad) in enumerate(zip(params, grads)):
            self._adam_m[idx] = beta1 * self._adam_m[idx] + (1 - beta1) * grad
            self._adam_v[idx] = beta2 * self._adam_v[idx] \
                + (1 - beta2) * grad ** 2
            m_hat = self._adam_m[idx] / (1 - beta1 ** self._step)
            v_hat = self._adam_v[idx] / (1 - beta2 ** self._step)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    # ------------------------------------------------------------------
    # Training / inference
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30,
            batch_size: int = 512, seed: int = 0,
            validation_metric: Callable[["MLPClassifier"], float] | None = None,
            patience: int = 6) -> "MLPClassifier":
        """Train with balanced pair sampling and optional early stopping.

        ``validation_metric`` maps the model to a score where higher is
        better (the demo passes validation precision@L/5).  The best
        parameters seen are restored at the end.
        """
        rng = np.random.default_rng(seed)
        y = np.asarray(y)
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            raise ValueError("training data needs both classes")
        best_score = -np.inf
        best_params = None
        epochs_without_improvement = 0

        for epoch in range(epochs):
            sampled_neg = rng.choice(neg_idx, size=len(pos_idx),
                                     replace=len(neg_idx) < len(pos_idx))
            epoch_idx = np.concatenate([pos_idx, sampled_neg])
            rng.shuffle(epoch_idx)
            epoch_loss, seen = 0.0, 0
            for start in range(0, len(epoch_idx), batch_size):
                batch = epoch_idx[start:start + batch_size]
                loss, grad_w, grad_b = self.loss_and_gradients(
                    X[batch].astype(float), y[batch])
                self._adam_update(grad_w, grad_b)
                epoch_loss += loss * len(batch)
                seen += len(batch)
            record = {"epoch": float(epoch + 1),
                      "train_loss": epoch_loss / max(seen, 1)}
            if validation_metric is not None:
                score = float(validation_metric(self))
                record["validation_metric"] = score
                if score > best_score:
                    best_score = score
                    best_params = ([w.copy() for w in self.weights],
                                   [b.copy() for b in self.biases])
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
            self.history.append(record)
            if (validation_metric is not None
                    and epochs_without_improvement >= patience):
                break

        if best_params is not None:
            self.weights, self.biases = best_params
        return self

    def predict_scores(self, X: np.ndarray, chunk_size: int = 65536
                       ) -> np.ndarray:
        """Predicted contact scores in (0, 1) for rows of ``X``."""
        scores = np.empty(len(X), dtype=float)
        for start in range(0, len(X), chunk_size):
            logits, _, _ = self._forward(X[start:start + chunk_size]
                                         .astype(float))
            scores[start:start + chunk_size] = sigmoid(logits)
        return scores
