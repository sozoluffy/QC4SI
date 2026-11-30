"""Numerical invariants for the new kernel and learned-dynamics follow-ups."""
import pathlib
import sys
import unittest
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'hyperspectral'))
sys.path.insert(0, str(ROOT/'climate'))
from block_kernel import states, kernel
from polynomial_lorenz import features, step


class FollowupTests(unittest.TestCase):
    def test_additive_kernel_is_normalized_symmetric_psd(self):
        x = np.random.default_rng(4).normal(size=(12, 32)).astype(np.float32)
        s = states(x, .25)
        K = kernel(s, s, 4)
        np.testing.assert_allclose(K, K.T, atol=1e-6)
        np.testing.assert_allclose(K.diagonal(), 1, atol=1e-5)
        self.assertGreater(np.linalg.eigvalsh(K).min(), -1e-6)
        np.testing.assert_allclose(K, sum(kernel([q], [q], 1) for q in s)/4, atol=1e-7)

    def test_rk4_against_independent_linear_solution(self):
        x = np.array([[1., -2., .3], [-1., .5, 2.]])
        rates = np.array([.2, -.3, .7])
        weights = np.zeros((10, 3))
        weights[1:4] = np.diag(rates)
        np.testing.assert_allclose(step(x, weights), x*np.exp(.02*rates), rtol=1e-12)

    def test_quadratic_feature_order(self):
        np.testing.assert_array_equal(features(np.array([[2., 3., 4.]])), [[1,2,3,4,4,6,8,9,12,16]])


if __name__ == '__main__':
    unittest.main()
