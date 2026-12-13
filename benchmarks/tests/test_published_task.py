"""Checks of the helpers of ``hyperspectral/published_task.py``, each on a case with a known answer.

Run with:  python benchmarks/tests/test_published_task.py
"""
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
import published_task as T  # noqa: E402


def grid(blocks=6, side=4):
    """A scene of ``blocks`` x ``blocks`` square blocks of ``side`` x ``side`` pixels; the class alternates from pixel to pixel."""
    rows, cols = np.indices((blocks * side, blocks * side))
    block_id = (rows // side) * blocks + cols // side
    labels = 1 + (rows + cols) % 2
    return labels.ravel(), block_id.ravel()


class RankingTests(unittest.TestCase):
    def test_the_bands_with_the_largest_variance_come_first(self):
        matrix = np.array([[0.0, 0.0, 5.0, 1.0], [0.0, 10.0, 5.0, 2.0], [0.0, 20.0, 5.0, 3.0]])
        self.assertEqual(T.largest_variance(matrix, 2).tolist(), [1, 3])

    def test_bands_of_equal_variance_keep_their_order(self):
        matrix = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        self.assertEqual(T.largest_variance(matrix, 3).tolist(), [0, 1, 2])


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.labels, self.block_id = grid()
        self.per_class = {"train": 5, "validation": 5, "test": 20}
        self.blocks = {"train": 6, "validation": 6}

    def test_no_block_holds_pixels_of_two_sets(self):
        pixels, blocks = T.separated_split(self.labels, self.block_id, (1, 2), self.per_class, np.random.default_rng(0), self.blocks)
        used = {name: set(self.block_id[index].tolist()) for name, index in pixels.items()}
        self.assertFalse(used["train"] & used["validation"] or used["train"] & used["test"] or used["validation"] & used["test"])
        for name in pixels:
            self.assertTrue(used[name] <= set(blocks[name].tolist()))
        self.assertEqual(sorted(len(blocks[name]) for name in blocks), [6, 6, 24])

    def test_the_sets_have_the_declared_sizes_and_are_balanced(self):
        pixels, _ = T.separated_split(self.labels, self.block_id, (1, 2), self.per_class, np.random.default_rng(1), self.blocks)
        for name, index in pixels.items():
            self.assertEqual(len(index), 2 * self.per_class[name])
            self.assertEqual(len(set(index.tolist())), len(index))
            self.assertEqual(np.bincount(self.labels[index], minlength=3).tolist(), [0, self.per_class[name], self.per_class[name]])

    def test_the_same_seed_gives_the_same_split(self):
        a, _ = T.separated_split(self.labels, self.block_id, (1, 2), self.per_class, np.random.default_rng(5), self.blocks)
        b, _ = T.separated_split(self.labels, self.block_id, (1, 2), self.per_class, np.random.default_rng(5), self.blocks)
        self.assertTrue(all(np.array_equal(a[name], b[name]) for name in a))

    def test_a_class_with_too_few_pixels_stops_the_study(self):
        labels = self.labels.copy()
        labels[self.block_id > 0] = 1  # class 2 is left in one block only
        with self.assertRaises(SystemExit):
            T.separated_split(labels, self.block_id, (1, 2), self.per_class, np.random.default_rng(0), self.blocks, attempts=50)


class SelectionTests(unittest.TestCase):
    def test_the_first_of_the_best_candidates_is_taken(self):
        self.assertEqual(T.first_best([70.0, 90.0, 90.0, 80.0]), 1)
        self.assertEqual(T.first_best([50.0]), 0)

    def test_the_centre_of_a_plateau_of_best_candidates_is_taken(self):
        self.assertEqual(T.centre_best([90.0, 90.0, 90.0, 80.0, 70.0], [0, 1, 2, 3, 4]), 1)
        self.assertEqual(T.centre_best([70.0, 90.0, 80.0], [0, 1, 2]), 1)
        # a 3 x 3 grid in which every candidate is best: the middle one, not a corner
        positions = [(i, j) for i in range(3) for j in range(3)]
        self.assertEqual(positions[T.centre_best([50.0] * 9, positions)], (1, 1))
        # two best candidates at equal distance from their centre: the first of them
        self.assertEqual(T.centre_best([90.0, 80.0, 90.0], [0, 1, 2]), 0)

    def test_the_rule_of_a_search_decides_between_first_and_centre(self):
        scores, positions = [90.0, 90.0, 90.0], [0, 1, 2]
        self.assertEqual(T.choose(scores, positions, "first"), 0)
        self.assertEqual(T.choose(scores, positions, "centre"), 1)

    def test_the_accuracy_is_in_percent(self):
        self.assertEqual(T.accuracy(np.array([1, 2, 2, 1]), np.array([1, 2, 1, 1])), 75.0)

    def test_the_paired_difference_of_equal_draws_is_zero_and_of_a_shift_is_the_shift(self):
        a = np.array([70.0, 72.0, 71.0, 69.0])
        self.assertEqual(T.paired(a, a)["mean"], 0.0)
        shifted = T.paired(a + 2.0, a)
        self.assertAlmostEqual(shifted["mean"], 2.0)
        self.assertAlmostEqual(shifted["ci95"], 0.0)


class KernelTests(unittest.TestCase):
    def test_a_kernel_of_a_point_with_itself_is_one(self):
        x = np.random.default_rng(0).normal(size=(4, 6))
        for model in T.KERNELS:
            self.assertTrue(np.allclose(np.diag(T.make_kernel(x, x, 0.1, model)), 1.0), model)

    def test_the_product_kernel_is_the_product_of_squared_cosines(self):
        x, y = np.array([[0.3, -0.2]]), np.array([[0.1, 0.5]])
        expected = np.cos(np.sqrt(0.4) * 0.2) ** 2 * np.cos(np.sqrt(0.4) * 0.7) ** 2
        self.assertAlmostEqual(float(T.make_kernel(x, y, 0.4, "product")[0, 0]), expected)


if __name__ == "__main__":
    unittest.main()
