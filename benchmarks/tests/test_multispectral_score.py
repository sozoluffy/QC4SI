"""The scores of the transfer study to other cities: a class with a handful of reference patches must not carry the average.

Run with:  python benchmarks/tests/test_multispectral_score.py
"""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(ROOT / "eo"), str(ROOT)]
import multispectral_transfer as T  # noqa: E402


class ScoreTests(unittest.TestCase):
    def setUp(self):
        # 100 patches of class 0 (90 right), 50 of class 3 (40 right), and one patch of class 1; -1 has no reference
        self.truth = np.concatenate([np.zeros(100), np.full(50, 3), [1], np.full(7, -1)]).astype(int)
        self.right = np.concatenate([np.zeros(90), np.full(10, 3), np.full(40, 3), np.zeros(10), [1], np.zeros(7)]).astype(int)
        self.wrong = self.right.copy()
        self.wrong[150] = 0  # the single patch of class 1, now missed

    def test_one_patch_moves_the_average_over_all_classes_by_a_third(self):
        a, b = T.score(self.truth, self.right), T.score(self.truth, self.wrong)
        self.assertAlmostEqual(a["balanced_accuracy"], 100 * (0.9 + 0.8 + 1.0) / 3)
        self.assertAlmostEqual(a["balanced_accuracy"] - b["balanced_accuracy"], 100 / 3)
        self.assertAlmostEqual(a["accuracy"] - b["accuracy"], 100 / 151)

    def test_with_a_minimum_support_that_class_is_listed_and_not_averaged(self):
        a, b = T.score(self.truth, self.right, T.MIN_SUPPORT), T.score(self.truth, self.wrong, T.MIN_SUPPORT)
        self.assertAlmostEqual(a["balanced_accuracy"], 100 * (0.9 + 0.8) / 2)
        self.assertAlmostEqual(a["balanced_accuracy"], b["balanced_accuracy"])
        self.assertEqual(a["scored_classes"], [True, False, False, True, False])
        self.assertEqual(a["support"], [100, 1, 0, 50, 0])
        self.assertEqual((a["recall"][1], b["recall"][1], a["recall"][2]), (100.0, 0.0, None))
        self.assertAlmostEqual(a["balanced_accuracy_all_classes"], T.score(self.truth, self.right)["balanced_accuracy"])

    def test_f1_of_a_class(self):
        scores = T.score(self.truth, self.right, T.MIN_SUPPORT)
        self.assertAlmostEqual(scores["f1"][0], 100 * 2 * 90 / (100 + 100))  # 90 right of 100 reference patches and of 100 predicted
        self.assertAlmostEqual(scores["macro_f1"], (scores["f1"][0] + scores["f1"][3]) / 2)


if __name__ == "__main__":
    unittest.main()
