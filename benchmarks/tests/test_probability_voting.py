"""Voting on class probabilities, its scores, and the calibration in front of it, on cases with a known answer.

Run with:  python benchmarks/tests/test_probability_voting.py
"""
import pathlib
import sys
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(ROOT / "hyperspectral"), str(ROOT)]
from qc4eo.probability_voting import VotingGrid, class_boundaries, map_metrics  # noqa: E402
from context_voting import Temperature  # noqa: E402


class VotingGridTests(unittest.TestCase):
    """A 5 x 5 grid: the left three columns are one block of class 0 with one wrong pixel, the right two columns a block of class 1."""

    def setUp(self):
        self.shape, self.setting = (5, 5), (1, 1.0)
        columns = np.tile(np.arange(5), 5)
        self.regions = (columns >= 3).astype(int)
        self.prediction = self.regions.copy()
        self.outlier = 2 * 5 + 1
        self.prediction[self.outlier] = 1
        self.grid = VotingGrid(np.arange(25), self.shape, self.regions, settings=(self.setting,))
        self.weights = self.grid.weights(np.zeros((25, 2)), settings=(self.setting,))  # the same guide everywhere: only distance counts
        self.probability = np.eye(2)[self.prediction].astype(float)

    def test_no_vote_returns_the_prediction(self):
        np.testing.assert_array_equal(self.grid.predict(self.prediction, self.probability, ("raw", 0, 0.0, 0.0), self.weights), self.prediction)

    def test_weights_of_a_pixel_sum_to_one(self):
        np.testing.assert_allclose(np.asarray(self.weights[self.setting].sum(1)).ravel(), 1.0, atol=1e-12)

    def test_hard_vote_removes_a_lone_wrong_pixel(self):
        voted = self.grid.predict(self.prediction, self.probability, ("hard", *self.setting, 1.0), self.weights)
        self.assertEqual(voted[self.outlier], 0)

    def test_pixels_of_another_block_do_not_vote(self):
        # column 2 borders the block of class 1; with votes across the border its pixels would not all stay in class 0
        voted = self.grid.predict(self.regions, np.eye(2)[self.regions].astype(float), ("hard", *self.setting, 1.0), self.weights)
        np.testing.assert_array_equal(voted, self.regions)
        row, column = self.weights[self.setting].nonzero()
        self.assertTrue(np.all(self.regions[row] == self.regions[column]))

    def test_soft_vote_without_neighbours_is_the_most_probable_class(self):
        probability = np.random.default_rng(0).dirichlet(np.ones(3), size=25)
        voted = self.grid.predict(probability.argmax(1), probability, ("soft", 0, 0.0, 0.0), self.weights)
        np.testing.assert_array_equal(voted, probability.argmax(1))

    def test_soft_vote_overrides_an_unsure_pixel_and_keeps_a_sure_one(self):
        setting = ("soft", *self.setting, 1.0)
        for own, expected in ((0.55, 0), (0.95, 1)):  # the lone pixel says class 1 with this probability; its neighbours say class 0
            probability = self.probability.copy()
            probability[self.outlier] = (1.0 - own, own)
            voted = self.grid.predict(self.prediction, probability, setting, self.weights, preserve=0.9)
            self.assertEqual(voted[self.outlier], expected, own)


class ScoreTests(unittest.TestCase):
    def test_scores_of_a_known_confusion(self):
        truth = np.array([0, 0, 0, 0, 1, 1])
        prediction = np.array([0, 0, 0, 1, 1, 0])
        scores = map_metrics(truth, prediction, 3, boundary=np.array([True, False, False, True, False, False]))
        self.assertAlmostEqual(scores["overall_accuracy"], 100 * 4 / 6)
        self.assertAlmostEqual(scores["average_accuracy"], 100 * (0.75 + 0.5) / 2)  # the class without a reference pixel is left out
        self.assertEqual(scores["per_class_recall"], [75.0, 50.0, None])
        self.assertEqual(scores["boundary_pixels"], 2)
        self.assertAlmostEqual(scores["boundary_accuracy"], 50.0)

    def test_boundaries_are_between_two_labelled_cells_of_different_classes(self):
        truth = np.array([[1, 1, 2], [1, 0, 2], [3, 0, 0]])  # 0: no reference
        expected = np.array([[False, True, True], [True, False, False], [True, False, False]])
        np.testing.assert_array_equal(class_boundaries(truth, unknown=0), expected)


class CalibrationTests(unittest.TestCase):
    """A calibration may change how sure a prediction is, never which class is predicted."""

    def test_temperature_keeps_the_predicted_class(self):
        rng = np.random.default_rng(1)
        scores = rng.normal(size=(300, 5))
        labels = rng.integers(0, 5, 300)
        predicted = scores.argmax(1)
        predicted[:20] = (predicted[:20] + 1) % 5  # an SVM's vote can differ from the largest score; the vote is what must be kept
        probability = Temperature(scores, labels).predict_proba(scores, predicted)
        np.testing.assert_array_equal(probability.argmax(1), predicted)
        np.testing.assert_allclose(probability.sum(1), 1.0, atol=1e-9)

    def test_temperature_is_small_for_scores_that_are_right_and_large_for_scores_that_say_nothing(self):
        rng = np.random.default_rng(2)
        labels = rng.integers(0, 4, 400)
        right = np.eye(4)[labels] + 0.05 * rng.normal(size=(400, 4))
        noise = rng.normal(size=(400, 4))
        self.assertLess(Temperature(right, labels).temperature, 0.2)
        self.assertGreater(Temperature(noise, labels).temperature, 5.0)

    def test_a_logistic_regression_on_fold_scores_with_a_filler_changes_the_class(self):
        """The failure of the first version. Folds grouped by block leave a class out of a fold model; its score is a filler,
        and every held row of that class has the filler in its own column. A regression fitted on such rows learns to read a
        low score as that class, and then contradicts a model that has seen every class."""
        rng = np.random.default_rng(3)
        classes, rows, filler = 3, 600, -2.0
        labels = rng.integers(0, classes, rows)
        fold_scores = np.eye(classes)[labels] * 2.0 + 0.3 * rng.normal(size=(rows, classes))
        unseen = labels == 2  # the fold models of these rows never saw class 2
        fold_scores[unseen] = 0.3 * rng.normal(size=(unseen.sum(), classes))
        fold_scores[unseen, 2] = filler
        final_scores = np.eye(classes)[labels] * 2.0 + 0.3 * rng.normal(size=(rows, classes))  # the final model has seen every class
        predicted = final_scores.argmax(1)
        logistic = LogisticRegression(C=1, max_iter=500).fit(fold_scores, labels).predict(final_scores)
        temperature = Temperature(fold_scores, labels).predict_proba(final_scores, predicted).argmax(1)
        self.assertGreater(np.mean(logistic != predicted), 0.25)  # nearly every row of the class that was left out
        self.assertEqual(np.mean(temperature != predicted), 0.0)


if __name__ == "__main__":
    unittest.main()
