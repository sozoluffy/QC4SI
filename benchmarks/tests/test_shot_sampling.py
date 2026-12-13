"""Statistical checks of the finite-shot measurement simulator."""
import pathlib
import sys
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'hyperspectral'))
from projected_study import noisy_measurements


class ShotSamplingTests(unittest.TestCase):
    def test_binomial_estimators_have_expected_mean_and_variance(self):
        exact = np.broadcast_to(np.array([-1., -.5, 0., .5, 1.]), (40000, 5))
        shots = 100
        sampled = noisy_measurements(exact, shots, np.random.default_rng(71))
        np.testing.assert_allclose(sampled.mean(axis=0), exact[0], atol=.004)
        np.testing.assert_allclose(sampled.var(axis=0), (1 - exact[0] ** 2) / shots, atol=.0004)
        self.assertTrue(np.all((sampled >= -1) & (sampled <= 1)))

    def test_seed_reproducibility(self):
        exact = np.full((20, 10), .4)
        a = noisy_measurements(exact, 1000, np.random.default_rng(4))
        b = noisy_measurements(exact, 1000, np.random.default_rng(4))
        np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
