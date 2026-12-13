"""Regression checks for sparse and block-isolated bilateral evaluation."""
import pathlib
import sys
import types
import unittest
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'hyperspectral'))
from bilateral_vote import votes
from pavia_bilateral_transfer import sparse_votes, nearby, block_means


class PaviaTransferTests(unittest.TestCase):
    def test_sparse_votes_equal_dense_at_edges_and_block_boundaries(self):
        scene = types.SimpleNamespace(height=7, width=9, num_classes=3,
            block_id=np.tile([0, 0, 0, 0, 1, 1, 1, 1, 1], 7))
        rng = np.random.default_rng(4)
        predictions = rng.integers(1, 4, 63)
        guide = rng.normal(size=(63, 8)).astype(np.float32)
        centers = np.array([0, 3, 4, 10, 33, 62])
        for radius in (0, 1, 3):
            for sigma in (.5, 2., np.inf):
                with self.subTest(radius=radius, sigma=sigma):
                    expected = votes(scene, predictions, guide, scene.block_id, radius, sigma, 1.)[centers]
                    np.testing.assert_array_equal(sparse_votes(scene, centers, predictions, guide, radius, sigma), expected)
                    neighbors = nearby(scene, centers, radius)
                    available = np.zeros(63, dtype=int)
                    available[neighbors] = predictions[neighbors]
                    np.testing.assert_array_equal(sparse_votes(scene, centers, available, guide, radius, sigma), expected)

    def test_mean_does_not_mix_blocks(self):
        scene=types.SimpleNamespace(height=4, width=4, bands=1,
            block_id=np.tile([0,0,1,1],4))
        scene.cube=np.where(scene.block_id == 0, 1., 9.).astype(np.float32).reshape(-1,1)
        np.testing.assert_allclose(block_means(scene),scene.cube)


if __name__ == '__main__':
    unittest.main()
