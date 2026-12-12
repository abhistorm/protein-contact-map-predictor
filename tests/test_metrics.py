"""Tests for metrics, checked against hand-computed values."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contact_map.metrics import (  # noqa: E402
    average_precision,
    evaluate_dataset,
    evaluate_protein,
    precision_at_k,
    precision_recall_curve,
    roc_auc,
)


class TestMetrics(unittest.TestCase):
    def test_roc_auc_perfect_and_reversed(self):
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(roc_auc(np.array([0.1, 0.2, 0.8, 0.9]),
                                       labels), 1.0)
        self.assertAlmostEqual(roc_auc(np.array([0.9, 0.8, 0.2, 0.1]),
                                       labels), 0.0)

    def test_roc_auc_hand_computed(self):
        # Positives score 0.35 and 0.8; negatives 0.1 and 0.4.
        # Pairs: 0.35>0.1 yes, 0.35>0.4 no, 0.8>0.1 yes, 0.8>0.4 yes
        # => AUC = 3/4.
        scores = np.array([0.1, 0.4, 0.35, 0.8])
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(roc_auc(scores, labels), 0.75)

    def test_roc_auc_constant_scores_is_half(self):
        labels = np.array([0, 1, 0, 1, 1])
        self.assertAlmostEqual(roc_auc(np.ones(5), labels), 0.5)

    def test_roc_auc_ties_get_half_credit(self):
        # One positive tied with one negative, above the other negative:
        # pairs give 0.5 + 1.0 = 1.5 of 2 => 0.75.
        scores = np.array([0.5, 0.5, 0.1])
        labels = np.array([1, 0, 0])
        self.assertAlmostEqual(roc_auc(scores, labels), 0.75)

    def test_average_precision_hand_computed(self):
        # Ranking by score: labels 1, 0, 1, 0.
        # Precision at the two positives: 1/1 and 2/3.
        # AP = (1 + 2/3) / 2 = 5/6.
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        labels = np.array([1, 0, 1, 0])
        self.assertAlmostEqual(average_precision(scores, labels), 5.0 / 6.0)

    def test_average_precision_perfect(self):
        scores = np.array([0.9, 0.8, 0.2, 0.1])
        labels = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(average_precision(scores, labels), 1.0)

    def test_precision_at_k_hand_computed(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        labels = np.array([1, 0, 1, 1, 0])
        self.assertAlmostEqual(precision_at_k(scores, labels, 1), 1.0)
        self.assertAlmostEqual(precision_at_k(scores, labels, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(scores, labels, 4), 0.75)
        # k larger than the number of pairs is clipped.
        self.assertAlmostEqual(precision_at_k(scores, labels, 100), 0.6)

    def test_precision_recall_curve_endpoints(self):
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        labels = np.array([1, 0, 1, 0])
        precision, recall = precision_recall_curve(scores, labels)
        self.assertEqual(precision[0], 1.0)
        self.assertEqual(recall[0], 0.0)
        self.assertAlmostEqual(recall[-1], 1.0)
        self.assertAlmostEqual(precision[-1], 0.5)

    def test_evaluate_protein_keys_and_k_values(self):
        rng = np.random.default_rng(0)
        length = 50
        n_pairs = 400
        labels = (rng.random(n_pairs) < 0.05).astype(int)
        scores = labels + rng.normal(scale=0.1, size=n_pairs)
        result = evaluate_protein(scores, labels, length)
        self.assertEqual(set(result), {"roc_auc", "pr_auc",
                                       "precision_at_l5",
                                       "precision_at_l2",
                                       "precision_at_l"})
        # Perfect-ish ranking: top L/5 = 10 predictions all contacts
        # only if there are at least 10 contacts; check consistency
        # with a direct precision_at_k call instead.
        self.assertAlmostEqual(result["precision_at_l5"],
                               precision_at_k(scores, labels, 10))
        self.assertAlmostEqual(result["precision_at_l"],
                               precision_at_k(scores, labels, 50))

    def test_evaluate_dataset_macro_average(self):
        perfect = (np.array([0.9, 0.1]), np.array([1, 0]), 10)
        reversed_ = (np.array([0.1, 0.9]), np.array([1, 0]), 10)
        result = evaluate_dataset([perfect, reversed_])
        self.assertAlmostEqual(result["roc_auc"], 0.5)
        self.assertEqual(result["n_proteins"], 2)
        self.assertEqual(result["n_pairs"], 4)
        self.assertEqual(result["n_contacts"], 2)
        self.assertAlmostEqual(result["contact_rate"], 0.5)

    def test_metrics_reject_single_class(self):
        with self.assertRaises(ValueError):
            roc_auc(np.array([0.1, 0.2]), np.array([1, 1]))
        with self.assertRaises(ValueError):
            average_precision(np.array([0.1, 0.2]), np.array([0, 0]))


if __name__ == "__main__":
    unittest.main()
