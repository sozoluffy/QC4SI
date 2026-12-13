"""Checks of the boosting code against scikit-learn and against what the weak circuit should do.

Run with:  python benchmarks/tests/test_boosting.py
"""
import pathlib
import sys
import unittest

import numpy as np
import torch
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
import methods as M  # noqa: E402


class Angles:
    """The feature interface the methods expect, on inputs that are already angles."""

    def spectra(self, x):
        return x

    def angles(self, x):
        return x


def toy(n=600, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 12))
    y = (x[:, :3] @ [1.0, -2.0, 0.5] > 0).astype(int) + (x[:, 3] > 0.7) * (classes > 2)
    return x, y


class BoostingTests(unittest.TestCase):
    def test_samme_matches_scikit_learn(self):
        x, y = toy()
        learners, alphas = M.samme(M.weak_learner("tree"), x, y, 40, 0)
        votes = np.zeros((len(x), 3))
        for learner, alpha in zip(learners, alphas):
            votes[np.arange(len(x)), learner.predict(x)] += alpha
        reference = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=40, random_state=0).fit(x, y)
        np.testing.assert_allclose(alphas, reference.estimator_weights_[:len(alphas)], rtol=1e-9)
        np.testing.assert_array_equal(votes.argmax(1), reference.predict(x))

    def test_samme_stops_at_a_perfect_learner(self):
        x = np.linspace(-1, 1, 40)[:, None]
        y = (x[:, 0] > 0).astype(int)
        learners, alphas = M.samme(M.weak_learner("stump"), x, y, 10, 0)
        self.assertEqual(len(learners), 1)
        np.testing.assert_array_equal(learners[0].predict(x), y)

    def test_bagging_gives_equal_votes(self):
        x, y = toy(200)
        learners, alphas = M.bagging(M.weak_learner("stump"), x, y, 7, 0)
        self.assertEqual(len(learners), 7)
        np.testing.assert_array_equal(alphas, np.ones(7))

    def test_staged_prediction_ends_at_the_prediction(self):
        x, y = toy(300)
        for method in (M.Boosted("tree", "all", rounds=12), M.GradientBoosted("all", rounds=12)):
            method.fit(Angles(), x, y + 1, 0)
            staged = method.staged_predict(Angles(), x, (1, 4, 12))
            self.assertEqual(sorted(staged), [1, 4, 12])
            np.testing.assert_array_equal(staged[12], method.predict(Angles(), x))

    def test_weighted_loss_follows_the_weights(self):
        # Two contradictory copies of the same inputs: the network must side with the heavier copy.
        x = torch.linspace(-1, 1, 64)[:, None].repeat(2, 1)
        y = torch.cat([(x[:64, 0] > 0).long(), (x[:64, 0] <= 0).long()])
        weight = np.concatenate([np.full(64, 1.9), np.full(64, 0.1)])
        model = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
        M.train_network(model, x, y, epochs=60, lr=0.05, batch=128, seed=0, sample_weight=weight)
        prediction = M.predict_network(model, x[:64]) - 1
        self.assertGreater(float((prediction == y[:64].numpy()).mean()), 0.9)

    def test_weak_circuit_is_normalized_and_uses_its_entangling_layer(self):
        torch.manual_seed(0)
        circuit = M._WeakCircuit(8, 3)
        x = torch.rand(5, 8) * torch.pi
        with torch.no_grad():
            before = circuit(x)
            readout = (before - circuit.head.bias) @ torch.linalg.pinv(circuit.head.weight).T  # the four <Z> values
            self.assertTrue(bool((readout.abs() <= 1 + 1e-4).all()))
            # The phases of the first layer act before the second encoding, so they change the output ...
            circuit.theta[0, :, 1] += 0.7
            self.assertGreater(float((circuit(x) - before).abs().max()), 1e-3)
            circuit.theta[0, :, 1] -= 0.7
            # ... while the phases of the last layer are followed only by CNOTs and a Z measurement, and do not.
            circuit.theta[-1, :, 1] += 0.7
            self.assertLess(float((circuit(x) - before).abs().max()), 1e-5)

    def test_mlp_controls_match_the_circuit_in_size_and_in_width(self):
        for classes in (2, 3, 9):
            circuit, mlp = M.count_parameters(M._WeakCircuit(8, classes)), M.count_parameters(M._weak_mlp(8, classes))
            self.assertLessEqual(abs(circuit - mlp), (8 + 1 + classes) / 2 + 1)
            wide = M._weak_mlp_wide(8, classes)
            self.assertEqual(wide[0].out_features, M._WeakCircuit.qubits)  # as many hidden units as the circuit has <Z> values
            self.assertGreaterEqual(M.count_parameters(wide), circuit)

    def test_every_boosting_method_has_a_distinct_key(self):
        keys = [m.key for m in M.boosting_methods()]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertIn("adaboost_mlp4_angles", keys)
        self.assertIn("bagged_mlp_angles", keys)

    def test_boosted_circuits_learn_a_separable_problem(self):
        rng = np.random.default_rng(1)
        x = (rng.random((240, 8)) * np.pi).astype(np.float32)
        y = (x[:, 0] > np.pi / 2).astype(int) + 1
        method = M.Boosted("circuit", rounds=3)
        method.learning_rates = (0.1,)
        method.fit(Angles(), x, y, 0)
        self.assertGreater(float((method.predict(Angles(), x) == y).mean()), 0.9)
        self.assertEqual(method.extra["learning_rate"], 0.1)


if __name__ == "__main__":
    unittest.main()
