"""Tests for pseudo-label selection; run directly with Python."""
import pathlib
import sys
import unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'hyperspectral'))
from self_training import choose_pseudolabels, fit_predict


class FakeModel:
    classes_ = np.array([1, 2, 3])
    def predict(self, x):
        return np.array([1, 1, 2, 2, 3, 3])[:len(x)]
    def decision_function(self, x):
        return np.array([[3, 0, 0], [2, 0, 0], [0, 3, 0], [3, 2, 0],
                         [0, 0, 2], [0, 0, 2.01]])[:len(x)]


class Tests(unittest.TestCase):
    def test_class_cap_and_agreement(self):
        selected, labels = choose_pseudolabels(FakeModel(), np.zeros((6, 1)),
                                                 np.arange(10, 16), 1)
        np.testing.assert_array_equal(selected, [10, 12, 15])
        np.testing.assert_array_equal(labels, [1, 2, 3])

    def test_target_labels_are_not_used_to_fit(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(60, 4))
        train = np.arange(20); target = np.arange(20, 60)
        y = np.tile([1, 2], 30)
        altered = y.copy(); altered[target] = 88
        args = (train, target, {'svc__C': 10, 'svc__gamma': 'scale'}, 3, 5)
        first = fit_predict(x, y, *args)
        second = fit_predict(x, altered, *args)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        self.assertFalse(np.intersect1d(first[1], train).size)


if __name__ == '__main__':
    unittest.main()
