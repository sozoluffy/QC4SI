"""The shared voting function against the original hyperspectral implementation, and against cases known by hand.

Run with:  python benchmarks/tests/test_voting.py
"""
import pathlib
import sys
import types
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
from bilateral_vote import votes  # noqa: E402
from qc4eo.voting import bilateral_votes, bilateral_votes_many, whitened_guide  # noqa: E402


class VotingTests(unittest.TestCase):
    def test_matches_the_hyperspectral_implementation(self):
        rng = np.random.default_rng(0)
        height, width, classes = 17, 23, 5
        scene = types.SimpleNamespace(height=height, width=width, num_classes=classes)
        predictions = rng.integers(1, classes + 1, height * width)
        guide = rng.normal(size=(height * width, 8)).astype(np.float32)
        regions = rng.integers(-1, 3, height * width)
        for radius, sigma in ((1, 0.5), (3, 1.0), (4, float("inf"))):
            expected = votes(scene, predictions, guide, regions, radius, sigma, 1.0)
            np.testing.assert_array_equal(bilateral_votes(predictions, guide, (height, width), classes, radius, sigma, regions), expected)

    def test_several_maps_at_once_match_one_at_a_time(self):
        rng = np.random.default_rng(2)
        height, width, classes = 19, 14, 6
        maps = rng.integers(1, classes + 1, (4, height * width))
        guide = rng.normal(size=(height * width, 8)).astype(np.float32)
        regions = rng.integers(-1, 3, height * width)
        for radius, sigma in ((2, 0.5), (3, 1.0), (5, float("inf"))):
            together = bilateral_votes_many(maps, guide, (height, width), classes, radius, sigma, regions)
            for one, voted in zip(maps, together):
                np.testing.assert_array_equal(voted, bilateral_votes(one, guide, (height, width), classes, radius, sigma, regions))

    def test_a_missing_prediction_casts_no_vote(self):
        labels = np.array([[1, 0, 2, 2, 2]])            # the cell without a prediction must not be counted as a class
        voted = bilateral_votes_many(labels.reshape(1, -1), np.zeros((5, 1)), (1, 5), 2, 4, float("inf"))
        np.testing.assert_array_equal(voted[0], [2, 2, 2, 2, 2])

    def test_radius_zero_changes_nothing(self):
        predictions = np.array([1, 2, 3, 1])
        np.testing.assert_array_equal(bilateral_votes(predictions, np.zeros((4, 2)), (2, 2), 3, 0, 1.0), predictions)

    def test_an_isolated_error_is_outvoted_and_an_edge_in_the_guide_is_kept(self):
        labels = np.ones((7, 7), dtype=int)
        labels[3, 3] = 2                                 # one wrong cell in a uniform field
        flat = np.zeros((49, 1), dtype=np.float32)
        self.assertEqual(bilateral_votes(labels.ravel(), flat, (7, 7), 2, 1, float("inf")).reshape(7, 7)[3, 3], 1)
        guide = flat.copy()
        guide[24] = 10.0                                 # the same cell looks nothing like its neighbours
        self.assertEqual(bilateral_votes(labels.ravel(), guide, (7, 7), 2, 1, 0.5).reshape(7, 7)[3, 3], 2)

    def test_votes_stay_inside_a_region(self):
        labels = np.array([[1, 1, 2, 2]] * 3)
        regions = np.array([[0, 0, 1, 1]] * 3)
        voted = bilateral_votes(labels.ravel(), np.zeros((12, 1)), (3, 4), 2, 3, float("inf"), regions.ravel())
        np.testing.assert_array_equal(voted.reshape(3, 4), labels)   # without regions the large radius would mix the halves

    def test_guide_is_whitened_on_the_source(self):
        rng = np.random.default_rng(1)
        source = rng.normal(size=(200, 12)) * np.arange(1, 13)
        guide = whitened_guide(source, source, components=4)
        np.testing.assert_allclose(guide.std(0, ddof=1), np.ones(4), rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
