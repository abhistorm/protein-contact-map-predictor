"""Baselines the MLP has to beat.

Three deliberately simple scorers, each using one signal source only:

* ``hydrophobicity_product_scores`` -- the product of the two
  residues' hydrophobicity.  This is the classic zero-training
  baseline: buried hydrophobic residues contact each other, so pairs
  of hydrophobic residues are enriched for contacts.
* ``mutual_information_scores`` -- co-evolution only (APC-corrected
  mutual information between MSA columns).
* ``SeparationLogisticRegression`` -- logistic regression on sequence
  separation features only.  Short-separation pairs are much more
  likely to be in contact, so even this content-free model ranks
  surprisingly well; a useful model must beat it using the sequence.

All baselines return scores where higher means "more likely contact",
so they plug into the same metrics as the MLP.
"""

from __future__ import annotations

import numpy as np

from .amino_acids import HYDROPHOBICITY
from .features import FEATURE_NAMES, mutual_information, pair_indices
from .generator import Protein
from .model import sigmoid


def hydrophobicity_product_scores(protein: Protein) -> np.ndarray:
    """Hydrophobicity product for every candidate pair."""
    i_idx, j_idx = pair_indices(protein.length,
                                protein.config.min_separation)
    hydro = HYDROPHOBICITY[protein.indices]
    return hydro[i_idx] * hydro[j_idx]


def mutual_information_scores(protein: Protein) -> np.ndarray:
    """APC-corrected mutual information for every candidate pair."""
    i_idx, j_idx = pair_indices(protein.length,
                                protein.config.min_separation)
    _, mi_apc = mutual_information(protein.msa)
    return mi_apc[i_idx, j_idx]


class SeparationLogisticRegression:
    """Logistic regression on sequence-separation features only.

    Trained by full-batch gradient descent with class weighting, from
    scratch.  Features are taken from the shared pair-feature matrix by
    name so the baseline sees exactly the separation columns the MLP
    sees -- nothing else.
    """

    FEATURES = ("log_separation", "separation_fraction",
                "inverse_separation", "medium_range", "long_range")

    def __init__(self, learning_rate: float = 0.5, iterations: int = 300,
                 l2: float = 1e-4) -> None:
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2
        self.columns = [FEATURE_NAMES.index(name) for name in self.FEATURES]
        self.weights: np.ndarray | None = None
        self.bias = 0.0
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.columns].astype(float)

    def fit(self, X: np.ndarray, y: np.ndarray
            ) -> "SeparationLogisticRegression":
        design = self._design(X)
        self.mean_ = design.mean(axis=0)
        scale = design.std(axis=0)
        scale[scale < 1e-8] = 1.0
        self.scale_ = scale
        design = (design - self.mean_) / self.scale_
        y = np.asarray(y, dtype=float)
        # Class weights balance the few-percent positive rate.
        weight = np.where(y == 1, len(y) / (2.0 * max(y.sum(), 1)),
                          len(y) / (2.0 * max(len(y) - y.sum(), 1)))
        self.weights = np.zeros(design.shape[1])
        self.bias = 0.0
        for _ in range(self.iterations):
            logits = design @ self.weights + self.bias
            error = (sigmoid(logits) - y) * weight
            grad_w = design.T @ error / len(y) + self.l2 * self.weights
            grad_b = error.mean()
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("baseline must be fitted before predicting")
        design = (self._design(X) - self.mean_) / self.scale_
        return sigmoid(design @ self.weights + self.bias)
