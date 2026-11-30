"""Check that edge-aware voting cannot exchange predictions across blocks."""
import pathlib
import sys
import types
import unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'hyperspectral'))
from bilateral_vote import votes


class BilateralVoteTests(unittest.TestCase):
    def test_block_isolation_and_no_filter(self):
        scene = types.SimpleNamespace(height=6, width=6, num_classes=2)
        block = np.tile([0, 0, 0, 1, 1, 1], (6, 1)).ravel()
        pred = np.where(block == 0, 1, 2)
        guide = np.zeros((36, 2))
        np.testing.assert_array_equal(votes(scene, pred, guide, block, 0, 0., 0.), pred)
        np.testing.assert_array_equal(votes(scene, pred, guide, block, 3, np.inf, 1.), pred)
        altered = pred.copy()
        altered[block == 1] = 1
        first = votes(scene, pred, guide, block, 3, np.inf, 1.)
        second = votes(scene, altered, guide, block, 3, np.inf, 1.)
        np.testing.assert_array_equal(first[block == 0], second[block == 0])

    def test_range_weight_preserves_strong_spectral_edge(self):
        scene = types.SimpleNamespace(height=3, width=5, num_classes=2)
        region = np.zeros(15, dtype=int)
        pred = np.tile([1, 1, 2, 2, 2], 3)
        guide = (pred[:, None] - 1) * 100.0
        result = votes(scene, pred, guide, region, 2, .5, 1.)
        np.testing.assert_array_equal(result, pred)


if __name__ == '__main__':
    unittest.main()
