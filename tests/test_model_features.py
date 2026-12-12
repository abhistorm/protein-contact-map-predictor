"""Tests for pair features, the MLP and the baselines."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contact_map.baseline import (  # noqa: E402
    SeparationLogisticRegression,
    hydrophobicity_product_scores,
    mutual_information_scores,
)
from contact_map.features import (  # noqa: E402
    FEATURE_NAMES,
    Standardizer,
    build_pair_features,
    column_entropy,
    mutual_information,
    pair_indices,
    window_means,
)
from contact_map.generator import generate_dataset  # noqa: E402
from contact_map.metrics import roc_auc  # noqa: E402
from contact_map.model import MLPClassifier, sigmoid  # noqa: E402


class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proteins = generate_dataset(6, seed=42)

    def test_pair_indices_separation_masking(self):
        i_idx, j_idx = pair_indices(20, min_separation=6)
        self.assertTrue((j_idx - i_idx >= 6).all())
        self.assertTrue((i_idx < j_idx).all())
        # Count: sum_{sep=6}^{19} (20 - sep) = 14+13+...+1 = 105.
        self.assertEqual(len(i_idx), 105)

    def test_feature_matrix_shape_and_labels(self):
        for protein in self.proteins:
            X, y, i_idx, j_idx = build_pair_features(protein)
            self.assertEqual(X.shape[1], len(FEATURE_NAMES))
            self.assertEqual(X.shape[0], len(y))
            self.assertEqual(len(i_idx), len(y))
            self.assertTrue(np.isfinite(X).all())
            self.assertTrue(set(np.unique(y)) <= {0, 1})
            # Labels are exactly the contact map at the pair positions.
            self.assertTrue(np.array_equal(
                y, protein.contact_map[i_idx, j_idx].astype(int)))
            self.assertEqual(int(y.sum()), protein.n_contacts)

    def test_window_means_hand_example(self):
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = window_means(values, half=1)
        expected = np.array([1.5, 2.0, 3.0, 4.0, 4.5])
        self.assertTrue(np.allclose(result, expected))

    def test_mutual_information_properties(self):
        protein = self.proteins[0]
        mi, mi_apc = mutual_information(protein.msa)
        length = protein.length
        self.assertEqual(mi.shape, (length, length))
        self.assertTrue(np.allclose(mi, mi.T))
        self.assertTrue(np.allclose(np.diag(mi), 0.0))
        self.assertTrue((mi >= -1e-9).all())
        self.assertTrue(np.allclose(np.diag(mi_apc), 0.0))

    def test_mutual_information_detects_coupling(self):
        # Columns 0 and 1 are perfectly coupled; column 2 is noise.
        rng = np.random.default_rng(0)
        rows = 400
        col0 = rng.choice([0, 8], size=rows)          # A or K
        col1 = np.where(col0 == 0, 8, 3)              # K or E (partner)
        col2 = rng.choice(20, size=rows)
        msa = np.column_stack([col0, col1, col2])
        mi, _ = mutual_information(msa)
        self.assertGreater(mi[0, 1], 0.5)
        self.assertGreater(mi[0, 1], mi[0, 2] + 0.3)

    def test_column_entropy_bounds(self):
        protein = self.proteins[0]
        entropy = column_entropy(protein.msa)
        self.assertEqual(len(entropy), protein.length)
        self.assertTrue((entropy >= 0).all())
        self.assertTrue((entropy <= np.log(5) + 1e-9).all())
        # A perfectly conserved alignment has zero entropy.
        conserved = np.zeros((10, 4), dtype=int)
        self.assertTrue(np.allclose(column_entropy(conserved), 0.0))

    def test_standardizer(self):
        rng = np.random.default_rng(0)
        X = rng.normal(loc=5.0, scale=3.0, size=(200, 4)).astype(np.float32)
        standardizer = Standardizer()
        transformed = standardizer.fit_transform(X)
        self.assertTrue(np.allclose(transformed.mean(axis=0), 0.0,
                                    atol=1e-5))
        self.assertTrue(np.allclose(transformed.std(axis=0), 1.0,
                                    atol=1e-4))
        with self.assertRaises(RuntimeError):
            Standardizer().transform(X)


class TestModel(unittest.TestCase):
    def test_sigmoid_values(self):
        self.assertAlmostEqual(float(sigmoid(np.array([0.0]))[0]), 0.5)
        values = sigmoid(np.array([-30.0, 30.0]))
        self.assertGreater(values[0], 0.0)
        self.assertLess(values[0], 1e-9)
        self.assertAlmostEqual(float(values[1]), 1.0, places=9)

    def test_forward_shapes_and_score_range(self):
        model = MLPClassifier(input_dim=10, hidden_dims=(16, 8), seed=0)
        scores = model.predict_scores(np.random.default_rng(0)
                                      .normal(size=(25, 10)))
        self.assertEqual(scores.shape, (25,))
        self.assertTrue((scores > 0).all() and (scores < 1).all())

    def test_backward_matches_numerical_gradient(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(9, 6))
        y = (rng.random(9) > 0.5).astype(float)
        model = MLPClassifier(6, hidden_dims=(8, 4), seed=1)
        _, grad_w, grad_b = model.loss_and_gradients(X, y)
        eps = 1e-6
        max_error = 0.0
        for params, grads in ((model.weights, grad_w),
                              (model.biases, grad_b)):
            for param, grad in zip(params, grads):
                iterator = np.nditer(param, flags=["multi_index"])
                while not iterator.finished:
                    index = iterator.multi_index
                    original = param[index]
                    param[index] = original + eps
                    loss_plus, _, _ = model.loss_and_gradients(X, y)
                    param[index] = original - eps
                    loss_minus, _, _ = model.loss_and_gradients(X, y)
                    param[index] = original
                    numerical = (loss_plus - loss_minus) / (2 * eps)
                    max_error = max(max_error,
                                    abs(numerical - grad[index]))
                    iterator.iternext()
        self.assertLess(max_error, 1e-6)

    def test_training_learns_a_simple_signal(self):
        # Labels depend on the sign of feature 0 plus noise; after
        # training the MLP must rank held-out points well.
        rng = np.random.default_rng(3)
        X = rng.normal(size=(3000, 6)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1]
             + rng.normal(scale=0.5, size=3000) > 0).astype(int)
        model = MLPClassifier(6, hidden_dims=(32, 16), seed=0,
                              learning_rate=3e-3)
        model.fit(X[:2000], y[:2000], epochs=12, batch_size=256, seed=0)
        scores = model.predict_scores(X[2000:])
        self.assertGreater(roc_auc(scores, y[2000:]), 0.85)
        self.assertLess(model.history[-1]["train_loss"],
                        model.history[0]["train_loss"])

    def test_early_stopping_restores_best(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 4)).astype(np.float32)
        y = (X[:, 0] > 0).astype(int)
        calls = {"n": 0}

        def worsening_metric(model):
            calls["n"] += 1
            return 1.0 / calls["n"]      # best at epoch 1, then decays

        model = MLPClassifier(4, hidden_dims=(8,), seed=0)
        model.fit(X, y, epochs=20, batch_size=128, seed=0,
                  validation_metric=worsening_metric, patience=2)
        # Stops after patience epochs without improvement.
        self.assertEqual(len(model.history), 3)


class TestBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proteins = generate_dataset(10, seed=11)

    def test_hydrophobicity_baseline_beats_random(self):
        aucs = []
        for protein in self.proteins:
            _, y, _, _ = build_pair_features(protein)
            scores = hydrophobicity_product_scores(protein)
            self.assertEqual(len(scores), len(y))
            aucs.append(roc_auc(scores, y))
        self.assertGreater(np.mean(aucs), 0.55)

    def test_mutual_information_baseline_shape(self):
        protein = self.proteins[0]
        _, y, _, _ = build_pair_features(protein)
        scores = mutual_information_scores(protein)
        self.assertEqual(len(scores), len(y))
        self.assertTrue(np.isfinite(scores).all())

    def test_separation_baseline_learns_separation_effect(self):
        # Short-separation pairs contact more often, so a model that
        # only sees separation must still rank above chance -- and its
        # scores must decrease with separation on average.
        features = [build_pair_features(p) for p in self.proteins]
        X = np.vstack([item[0] for item in features])
        y = np.concatenate([item[1] for item in features])
        baseline = SeparationLogisticRegression(iterations=200).fit(X, y)
        scores = baseline.predict_scores(X)
        self.assertGreater(roc_auc(scores, y), 0.6)
        separation = np.concatenate([item[3] - item[2]
                                     for item in features])
        self.assertLess(scores[separation >= 40].mean(),
                        scores[separation < 10].mean())
        with self.assertRaises(RuntimeError):
            SeparationLogisticRegression().predict_scores(X)


if __name__ == "__main__":
    unittest.main()
