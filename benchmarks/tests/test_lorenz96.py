"""The two-scale Lorenz-96 model and the scores of a closure, on cases with a known answer.

Run with:  python benchmarks/tests/test_lorenz96.py
"""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import lorenz96 as L  # noqa: E402


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.p = L.TwoScale()
        rng = np.random.default_rng(0)
        self.x = rng.standard_normal((3, self.p.K))
        self.y = rng.standard_normal((3, self.p.K * self.p.J))

    def test_advection_and_coupling_conserve_the_energy(self):
        dx, dy = L.tendencies(self.x, self.y, 0.0, self.p)
        without_damping = (self.x * (dx + self.x)).sum(1) + (self.y * (dy + self.p.c * self.y)).sum(1)
        np.testing.assert_allclose(without_damping, 0.0, atol=1e-10)
        np.testing.assert_allclose((self.x * L.slow_advection(self.x)).sum(1), 0.0, atol=1e-12)
        np.testing.assert_allclose((self.y * L.fast_advection(self.y, self.p)).sum(1), 0.0, atol=1e-9)

    def test_subgrid_term_sums_the_fast_variables_of_a_sector(self):
        y = np.arange(self.p.K * self.p.J, dtype=float)[None]
        expected = self.p.coupling * np.array([y[0, k * self.p.J:(k + 1) * self.p.J].sum() for k in range(self.p.K)])
        np.testing.assert_allclose(L.subgrid(y, self.p)[0], expected)

    def test_uniform_state_without_coupling_is_a_fixed_point(self):
        p = L.TwoScale(h=0.0)
        dx, dy = L.tendencies(np.full((1, p.K), 7.5), np.zeros((1, p.K * p.J)), 7.5, p)
        np.testing.assert_allclose(dx, 0.0, atol=1e-13)
        np.testing.assert_allclose(dy, 0.0, atol=1e-13)

    def test_without_coupling_the_slow_variables_follow_the_reduced_model(self):
        p = L.TwoScale(h=0.0)
        x, y, reduced = self.x.copy(), self.y.copy(), self.x.copy()
        for _ in range(50):
            x, y = L.step(x, y, 8.0, 0.002, p)
            reduced = L.reduced_step(reduced, 0.0, 8.0, 0.002)
        np.testing.assert_allclose(x, reduced, atol=1e-12)

    def test_time_step_is_fourth_order(self):
        def end(dt):
            x, y = self.x.copy(), 0.1 * self.y
            for _ in range(int(round(0.05 / dt))):
                x, y = L.step(x, y, 10.0, dt, self.p)
            return x

        reference = end(0.0000625)
        ratio = np.abs(end(0.001) - reference).max() / np.abs(end(0.0005) - reference).max()
        self.assertTrue(12.0 < ratio < 20.0, ratio)

    def test_tendency_over_a_step_returns_the_closure_of_an_euler_step(self):
        forcing, interval = 9.0, 0.005
        u = np.random.default_rng(1).standard_normal(self.x.shape)
        after = self.x + interval * L.reduced_tendency(self.x, u, forcing)  # one Euler step of the reduced model with the closure u
        np.testing.assert_allclose(L.tendency_over_step(np.stack([self.x, after]), forcing, interval)[0], u, atol=1e-11)

    def test_the_model_returns_the_cubic_closure_that_was_published_for_it(self):
        """Arnold, Moroz, Palmer (2013), Figure 2b: U = 0.341 + 1.30 X - 0.0136 X^2 - 0.00235 X^3 for c = 10 at F = 20,
        fitted to the tendency over a forecast step of 0.005. A model that differed from theirs would not return it."""
        published = np.array([-0.00235, -0.0136, 1.30, 0.341])
        x, y = L.spin_up(24, 20.0, 5.0, 0.001, self.p, seed=7)
        X, U, _, _ = L.truth_run(x, y, 20.0, 8_000, 0.001, 5, self.p)
        over_step = np.polyfit(X[:-1].ravel(), L.tendency_over_step(X, 20.0, 0.005).ravel(), 3)
        at_an_instant = np.polyfit(X[:-1].ravel(), U[:-1].ravel(), 3)
        distance = lambda fit: float(np.sqrt(np.mean((np.polyval(fit, X) - np.polyval(published, X)) ** 2)))  # over the states the model visits
        self.assertLess(distance(over_step), 0.15)
        self.assertGreater(distance(at_an_instant), 0.5)  # the subgrid term at one instant is another target

    def test_truth_run_saves_the_start_and_every_nth_step(self):
        xs, us, x_end, y_end = L.truth_run(self.x, self.y, 10.0, 20, 0.001, 5, self.p)
        self.assertEqual(xs.shape, (5, 3, self.p.K))
        np.testing.assert_array_equal(xs[0], self.x)
        np.testing.assert_allclose(us[0], L.subgrid(self.y, self.p))
        np.testing.assert_array_equal(xs[-1], x_end)
        np.testing.assert_allclose(us[-1], L.subgrid(y_end, self.p))

    def test_stencil_takes_the_neighbours_on_the_ring(self):
        x = np.arange(8.0)[None]
        s = L.stencil(x, (-1, 0, 2))
        self.assertEqual(s.shape, (1, 8, 3))
        np.testing.assert_array_equal(s[0, 0], [7.0, 0.0, 2.0])
        np.testing.assert_array_equal(s[0, 7], [6.0, 7.0, 1.0])


class ReducedRunTests(unittest.TestCase):
    def test_constant_closure_matches_the_step_by_step_loop(self):
        x = np.random.default_rng(1).standard_normal((4, 8)) + 3.0
        run, blown = L.reduced_run(x, lambda s: np.full_like(s, 1.5), 9.0, 30, 0.005, 10)
        expected = x.copy()
        for _ in range(30):
            expected = L.reduced_step(expected, 1.5, 9.0, 0.005)
        self.assertEqual(run.shape, (4, 4, 8))
        np.testing.assert_allclose(run[-1], expected, atol=1e-13)
        self.assertFalse(blown.any())

    def test_closure_is_called_once_per_step(self):
        calls = []

        def closure(state):
            calls.append(1)
            return np.zeros_like(state)

        L.reduced_run(np.ones((2, 8)), closure, 8.0, 17, 0.005, 1)
        self.assertEqual(len(calls), 17)

    def test_a_trajectory_that_blows_up_is_frozen_and_the_others_are_untouched(self):
        x = np.random.default_rng(2).standard_normal((3, 8)) + 3.0

        def closure(state):  # the first trajectory gets a closure that feeds its own growth
            out = np.zeros_like(state)
            out[0] = -60.0 * state[0]
            return out

        run, blown = L.reduced_run(x, closure, 8.0, 400, 0.005, 50)
        np.testing.assert_array_equal(blown, [True, False, False])
        self.assertTrue(np.all(np.isnan(run[-1, 0])))
        alone, _ = L.reduced_run(x[1:], lambda s: np.zeros_like(s), 8.0, 400, 0.005, 50)
        np.testing.assert_allclose(run[:, 1:], alone, atol=1e-12)


class ScoreTests(unittest.TestCase):
    def test_valid_time_is_the_first_time_past_the_threshold(self):
        truth = np.zeros((11, 3, 8))
        forecast = truth.copy()
        forecast[4:, 0] = 1.0      # rms error 1.0 from the fifth saved time on
        forecast[7:, 1, 0] = 8.0   # rms error 8 / sqrt(8) = 2.83 from the eighth on
        valid = L.valid_time(forecast, truth, scale=2.0, threshold=0.4, interval=0.5)
        np.testing.assert_allclose(valid, [2.0, 3.5, 5.0])  # the third never departs: the whole horizon

    def test_a_forecast_that_is_not_finite_is_not_valid(self):
        truth = np.zeros((6, 1, 8))
        forecast = truth.copy()
        forecast[3:] = np.nan
        np.testing.assert_allclose(L.valid_time(forecast, truth, 1.0, 0.4, 0.1), [0.3])

    def test_hellinger_distance_of_known_distributions(self):
        rng = np.random.default_rng(3)
        a = rng.standard_normal(400_000)
        self.assertEqual(L.hellinger(a, a), 0.0)
        self.assertAlmostEqual(L.hellinger(np.zeros(10), np.ones(10)), 1.0)
        shifted = rng.standard_normal(400_000) + 1.0
        analytic = np.sqrt(1.0 - np.exp(-1.0 / 8.0))  # two unit-variance Gaussians one unit apart
        self.assertAlmostEqual(L.hellinger(a, shifted, bins=80), analytic, delta=0.01)
        self.assertEqual(L.hellinger(np.full(5, np.nan), a), 1.0)

    def test_autocorrelation_of_an_autoregressive_series(self):
        rng = np.random.default_rng(4)
        series = np.zeros((20_000, 6, 2))
        for t in range(1, len(series)):
            series[t] = 0.8 * series[t - 1] + rng.standard_normal((6, 2))
        np.testing.assert_allclose(L.autocorrelation(series, [0, 1, 2]), [1.0, 0.8, 0.64], atol=0.02)


if __name__ == "__main__":
    unittest.main()
