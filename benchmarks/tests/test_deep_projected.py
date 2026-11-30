"""The diagnostics and the feature switch of the deeper-circuit study.

Run with:  python benchmarks/tests/test_deep_projected.py
"""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
from deep_projected import COUPLING, DEEP_SCALES, SHOTS, diagnose, features, scales_of  # noqa: E402
from projected_study import SCALES, gamma_base  # noqa: E402
from qc4eo.mps import chain_expectations  # noqa: E402
from qc4eo.projected_kernel import projected_features  # noqa: E402


class DeepProjectedTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(11).normal(size=(60, 12))

    def test_an_rbf_kernel_is_next_to_itself(self):
        report = diagnose(self.x, self.x, gamma_base(self.x))
        self.assertLess(report["gap_percent_of_spread"], 0.01)   # the bandwidth search is refined, so the grid leaves no floor

    def test_a_kernel_of_another_shape_is_far_from_every_rbf_kernel(self):
        phi = np.cos(3.0 * self.x)   # periodic features: distant inputs can coincide
        report = diagnose(self.x, phi, gamma_base(phi))
        self.assertGreater(report["gap_percent_of_spread"], 20.0)

    def test_a_constant_kernel_has_no_spread_to_compare_with(self):
        report = diagnose(self.x, np.ones_like(self.x), 1.0)
        self.assertIsNone(report["gap_percent_of_spread"])
        self.assertEqual(report["variation_between_pixels"], 0.0)

    def test_variation_is_counted_in_shot_noise(self):
        phi = np.random.default_rng(12).normal(size=(600, 5)) * 0.03
        report = diagnose(np.zeros((600, 2)) + np.arange(600)[:, None], phi, 1.0)
        self.assertAlmostEqual(report["variation_in_units_of_shot_noise"], 0.03 * np.sqrt(SHOTS), delta=0.15)

    def test_features_of_each_model(self):
        np.testing.assert_array_equal(features(self.x, "raw_rbf", 0.0), self.x)
        np.testing.assert_array_equal(features(self.x, "depth_1", 0.2), projected_features(self.x, 0.2, COUPLING))
        np.testing.assert_array_equal(features(self.x, "depth_3", 0.2), chain_expectations(self.x, 0.2, COUPLING, 3))
        self.assertEqual(features(self.x, "depth_2", 0.2).shape, (60, 36))   # <X>, <Y>, <Z> of 12 qubits
        self.assertEqual(scales_of("raw_rbf"), (0.0,))
        self.assertEqual(scales_of("depth_2"), DEEP_SCALES)
        self.assertTrue(set(SCALES) < set(DEEP_SCALES))   # the grid of the earlier study, with values added between its steps


if __name__ == "__main__":
    unittest.main()
