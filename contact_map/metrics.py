"""Contact-prediction metrics, implemented from scratch.

The standard evaluation in the contact-prediction literature (CASP and
follow-up work) ranks candidate pairs by predicted score and reports
precision among the top L/5, L/2 and L predictions for a protein of
length L, averaged over proteins.  ROC-AUC and PR-AUC (average
precision) summarise the full ranking; PR-AUC is the more informative
of the two here because contacts are only a few percent of all pairs.

Definitions used in this project:

* candidate pairs are those with sequence separation >= 6;
* precision@L/5 uses k = max(1, L // 5), precision@L/2 uses
  k = max(1, L // 2), precision@L uses k = L;
* per-protein metrics are averaged over proteins (macro average);
  pooled ROC-AUC / PR-AUC over all test pairs are reported as well.
"""

from __future__ import annotations

import numpy as np


def _check(scores: np.ndarray, labels: np.ndarray) -> None:
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    if scores.size == 0:
        raise ValueError("scores and labels must be non-empty")


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney rank statistic.

    Ties receive average ranks, so a constant score gives exactly 0.5.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    _check(scores, labels)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both positive and negative labels")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    # Average ranks for tied scores (ranks are 1-based).
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    rank_sum_pos = ranks[labels == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def precision_recall_curve(scores: np.ndarray, labels: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall at every distinct score threshold.

    Returns arrays ordered by decreasing threshold, starting with the
    conventional (recall=0, precision=1) point.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    _check(scores, labels)
    n_pos = int(labels.sum())
    if n_pos == 0:
        raise ValueError("precision-recall needs positive labels")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    return (np.concatenate([[1.0], precision]),
            np.concatenate([[0.0], recall]))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """PR-AUC as average precision: sum of precision gains at each TP.

    This is the step-wise area under the precision-recall curve and
    equals the expected precision at a randomly chosen true contact.
    A random ranking scores approximately the positive rate.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    _check(scores, labels)
    n_pos = int(labels.sum())
    if n_pos == 0:
        raise ValueError("average precision needs positive labels")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    precision_at_rank = tp / np.arange(1, len(labels) + 1)
    return float((precision_at_rank * sorted_labels).sum() / n_pos)


def precision_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Fraction of the top-k scored pairs that are true contacts."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    _check(scores, labels)
    if k <= 0:
        raise ValueError("k must be positive")
    k = min(k, len(labels))
    top = np.argsort(-scores, kind="mergesort")[:k]
    return float(labels[top].mean())


def evaluate_protein(scores: np.ndarray, labels: np.ndarray,
                     length: int) -> dict[str, float]:
    """All headline metrics for a single protein's candidate pairs."""
    return {
        "roc_auc": roc_auc(scores, labels),
        "pr_auc": average_precision(scores, labels),
        "precision_at_l5": precision_at_k(scores, labels,
                                          max(1, length // 5)),
        "precision_at_l2": precision_at_k(scores, labels,
                                          max(1, length // 2)),
        "precision_at_l": precision_at_k(scores, labels, length),
    }


def evaluate_dataset(per_protein: list[tuple[np.ndarray, np.ndarray, int]]
                     ) -> dict[str, float]:
    """Macro-averaged per-protein metrics plus pooled AUCs.

    ``per_protein`` is a list of ``(scores, labels, length)`` tuples,
    one per protein, so proteins are weighted equally regardless of
    how many candidate pairs they contribute.
    """
    if not per_protein:
        raise ValueError("per_protein must be non-empty")
    rows = [evaluate_protein(s, y, length) for s, y, length in per_protein]
    result = {key: float(np.mean([row[key] for row in rows]))
              for key in rows[0]}
    all_scores = np.concatenate([s for s, _, _ in per_protein])
    all_labels = np.concatenate([y for _, y, _ in per_protein])
    result["pooled_roc_auc"] = roc_auc(all_scores, all_labels)
    result["pooled_pr_auc"] = average_precision(all_scores, all_labels)
    result["n_proteins"] = len(per_protein)
    result["n_pairs"] = int(len(all_labels))
    result["n_contacts"] = int(all_labels.sum())
    result["contact_rate"] = float(all_labels.mean())
    return result
