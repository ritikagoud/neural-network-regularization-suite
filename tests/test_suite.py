import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from regsuite.data import load_raw, make_split
from regsuite.experiments import BASELINE, Settings, run_dataset
from regsuite.nn import MLP, Adam, softmax_cross_entropy
from regsuite.report import collapsed_variants, paired_vs_baseline, validation_winner
from regsuite.train import TrainConfig, evaluate, train


def small_split(seed=0):
    X, y = load_raw("breast_cancer")
    return make_split(X, y, seed)


class DataTests(unittest.TestCase):
    def test_split_is_60_20_20_stratified_and_disjoint(self):
        X, y = load_raw("breast_cancer")
        s = make_split(X, y, 0)
        n = len(y)
        self.assertAlmostEqual(len(s.y_train) / n, 0.6, delta=0.01)
        self.assertAlmostEqual(len(s.y_val) / n, 0.2, delta=0.01)
        self.assertAlmostEqual(len(s.y_test) / n, 0.2, delta=0.01)
        for part in (s.y_train, s.y_val, s.y_test):
            self.assertAlmostEqual(part.mean(), y.mean(), delta=0.03)

    def test_scaler_fitted_on_train_only(self):
        s = small_split()
        np.testing.assert_allclose(s.X_train.mean(axis=0), 0, atol=1e-8)
        np.testing.assert_allclose(s.X_train.std(axis=0), 1, atol=1e-8)
        self.assertGreater(np.abs(s.X_val.mean(axis=0)).max(), 1e-3)

    def test_different_seeds_give_different_splits(self):
        self.assertFalse(np.array_equal(small_split(0).X_test, small_split(1).X_test))

    def test_unknown_dataset_and_missing_csv_args(self):
        with self.assertRaises(ValueError):
            load_raw("nope")
        with self.assertRaises(ValueError):
            load_raw("csv")


class NetworkTests(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        model = MLP(5, (7, 6), 3, 0.0, rng)
        X, y = rng.normal(size=(9, 5)), rng.integers(0, 3, 9)
        logits, cache = model.forward(X)
        _, probs = softmax_cross_entropy(logits, y)
        probs[np.arange(9), y] -= 1
        grads = model.backward(cache, probs / 9)
        for param, grad in zip(model.parameters(), grads):
            for idx in np.ndindex(*param.shape):
                original = param[idx]
                param[idx] = original + 1e-6
                plus = softmax_cross_entropy(model.forward(X)[0], y)[0]
                param[idx] = original - 1e-6
                minus = softmax_cross_entropy(model.forward(X)[0], y)[0]
                param[idx] = original
                self.assertAlmostEqual((plus - minus) / 2e-6, grad[idx], places=6)

    def test_dropout_only_active_in_training_mode(self):
        rng = np.random.default_rng(0)
        model = MLP(4, (50,), 2, 0.5, rng)
        X = rng.normal(size=(8, 4))
        np.testing.assert_array_equal(model.forward(X)[0], model.forward(X)[0])
        self.assertFalse(np.allclose(model.forward(X, rng)[0], model.forward(X, rng)[0]))

    def test_inverted_dropout_preserves_expected_activation(self):
        rng = np.random.default_rng(1)
        model = MLP(4, (2000,), 2, 0.5, rng)
        X = rng.normal(size=(1, 4))
        _, cache = model.forward(X, rng)
        _, z, mask = cache[0]
        self.assertAlmostEqual(mask.mean(), 1.0, delta=0.1)
        self.assertAlmostEqual((mask == 0).mean(), 0.5, delta=0.05)

    def test_l2_shrinks_weights_but_not_biases(self):
        w, b = np.ones((2, 2)), np.ones(2)
        zero = [np.zeros_like(w), np.zeros_like(b)]
        Adam([w, b], [True, False], lr=0.1, weight_decay=1.0).step(zero)
        self.assertTrue((w < 1).all())
        np.testing.assert_array_equal(b, np.ones(2))

    def test_invalid_dropout_rejected(self):
        with self.assertRaises(ValueError):
            MLP(2, (3,), 2, 1.0, np.random.default_rng(0))


class TrainingTests(unittest.TestCase):
    def test_training_is_reproducible(self):
        split, cfg = small_split(), TrainConfig(hidden=(16,), epochs=5)
        _, a = train(split, cfg, seed=3)
        _, b = train(split, cfg, seed=3)
        self.assertEqual(a.val_loss, b.val_loss)

    def test_baseline_overfits_and_learns(self):
        split = small_split()
        _, h = train(split, TrainConfig(epochs=60), seed=0)
        self.assertLess(h.train_loss[-1], 0.01)
        self.assertGreater(h.val_loss[-1], 1.2 * min(h.val_loss))
        self.assertGreater(h.val_acc[-1], 0.9)

    def test_early_stopping_stops_early_and_restores_best_weights(self):
        split = small_split()
        model, h = train(split, TrainConfig(epochs=200, patience=5), seed=0)
        self.assertLess(h.epochs_run, 200)
        self.assertEqual(h.final_epoch, h.best_epoch)
        self.assertAlmostEqual(evaluate(model, split.X_val, split.y_val)[0], min(h.val_loss), places=9)

    def test_no_early_stopping_uses_final_epoch(self):
        _, h = train(small_split(), TrainConfig(hidden=(8,), epochs=5), seed=0)
        self.assertEqual((h.epochs_run, h.final_epoch), (5, 5))

    def test_weight_decay_reduces_weight_norm(self):
        split = small_split()
        plain, _ = train(split, TrainConfig(hidden=(32,), epochs=30), seed=0)
        decayed, _ = train(split, TrainConfig(hidden=(32,), epochs=30, weight_decay=0.1), seed=0)
        norm = lambda m: sum((w ** 2).sum() for w in m.weights)
        self.assertLess(norm(decayed), norm(plain))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = Settings(hidden=(16,), epochs=8, patience=3, n_seeds=3, dropout_grid=(0.2, 0.5), l2_grid=(1e-2, 1.0))
        cls.res = run_dataset("breast_cancer", cfg, log=lambda _: None)

    def test_every_variant_run_on_every_seed(self):
        counts = self.res.table.groupby("variant").size()
        self.assertTrue((counts == 3).all())
        self.assertIn("dropout + L2 + early stopping", counts.index)

    def test_selected_hyperparameters_come_from_validation_loss(self):
        mean_val = self.res.table.groupby("variant")["val_loss"].mean()
        dropouts = ["dropout p=0.2", "dropout p=0.5"]
        self.assertEqual(self.res.selected["dropout"], min(dropouts, key=mean_val.get))

    def test_report_helpers(self):
        self.assertIn(validation_winner(self.res.table), self.res.table.variant.unique())
        d = paired_vs_baseline(self.res.table, "dropout p=0.5", "test_loss")
        self.assertLessEqual(d["lo"], d["mean"])
        self.assertLessEqual(d["mean"], d["hi"])
        self.assertEqual(paired_vs_baseline(self.res.table, BASELINE, "test_loss")["mean"], 0.0)

    def test_collapsed_models_are_detected(self):
        fake = replace(self.res, table=pd.DataFrame({
            "variant": ["ok", "ok", "dead", "dead"], "train_loss": [0.05, 0.07, 0.69, 0.70]}))
        self.assertEqual(collapsed_variants(fake), ["dead"])


if __name__ == "__main__":
    unittest.main()
