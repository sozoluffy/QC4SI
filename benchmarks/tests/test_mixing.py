"""The mixture and shape/brightness features on cases with a known answer.

Run with:  python benchmarks/tests/test_mixing.py
"""
import pathlib
import sys
import unittest

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo.mixing import (extreme_pixels, free_coefficients, nonnegative_coefficients, reconstruction_error,  # noqa: E402
                          shape_and_brightness, simplex_coefficients)


def mixtures(rng, pixels=300, count=5, bands=40):
    components = rng.uniform(0.2, 1.0, size=(count, bands)) * np.linspace(1.0, 2.0, bands)
    shares = rng.dirichlet(np.full(count, 0.4), size=pixels)
    shares[:count] = np.eye(count)  # every component occurs pure once
    return components, shares, shares @ components


class MixingTests(unittest.TestCase):
    def test_successive_projection_finds_the_pure_pixels(self):
        components, _, spectra = mixtures(np.random.default_rng(0))
        self.assertEqual(sorted(extreme_pixels(spectra, 5)), [0, 1, 2, 3, 4])

    def test_exact_mixtures_are_recovered(self):
        components, shares, spectra = mixtures(np.random.default_rng(1))
        found = simplex_coefficients(spectra, components)
        np.testing.assert_allclose(found, shares, atol=1e-6)
        np.testing.assert_allclose(reconstruction_error(spectra, components, found), 0, atol=1e-6)

    def test_constraints_hold_for_spectra_outside_the_simplex(self):
        rng = np.random.default_rng(2)
        components, _, spectra = mixtures(rng)
        outside = spectra * rng.uniform(0.3, 1.8, size=(len(spectra), 1)) + rng.normal(scale=0.05, size=spectra.shape)
        found = simplex_coefficients(outside, components)
        self.assertGreaterEqual(found.min(), 0.0)
        np.testing.assert_allclose(found.sum(1), 1.0, atol=1e-6)
        self.assertGreater(reconstruction_error(outside, components, found).mean(), 0.01)

    def test_agrees_with_a_general_constrained_solver(self):
        rng = np.random.default_rng(3)
        components, _, spectra = mixtures(rng, pixels=12)
        outside = spectra * rng.uniform(0.5, 1.5, size=(12, 1)) + rng.normal(scale=0.05, size=spectra.shape)
        found = simplex_coefficients(outside, components)
        for x, a in zip(outside, found):
            loss = lambda v: float(((x - v @ components) ** 2).sum())
            best = minimize(loss, np.full(5, 0.2), method="SLSQP", bounds=[(0, 1)] * 5,
                            constraints={"type": "eq", "fun": lambda v: v.sum() - 1}, options={"ftol": 1e-12, "maxiter": 500})
            self.assertLessEqual(loss(a), best.fun + 1e-7)   # never worse than the general solver
            np.testing.assert_allclose(a, best.x, atol=2e-4)

    def test_free_coefficients_are_linear_and_can_leave_the_simplex(self):
        rng = np.random.default_rng(4)
        components, shares, spectra = mixtures(rng)
        np.testing.assert_allclose(free_coefficients(spectra, components), shares, atol=1e-8)   # equal on exact mixtures
        doubled = free_coefficients(2.0 * spectra, components)
        np.testing.assert_allclose(doubled, 2.0 * shares, atol=1e-8)
        np.testing.assert_allclose(simplex_coefficients(2.0 * spectra, components).sum(1), 1.0, atol=1e-6)

    def test_the_three_fits_differ_only_in_their_constraints(self):
        rng = np.random.default_rng(6)
        components, shares, spectra = mixtures(rng)
        # On exact mixtures no constraint is active, so all three give the true shares.
        for solver in (free_coefficients, nonnegative_coefficients, simplex_coefficients):
            np.testing.assert_allclose(solver(spectra, components), shares, atol=1e-6)
        # A brighter pixel: the non-negative fit scales with it, the sum-to-one fit cannot.
        bright = 1.5 * spectra
        np.testing.assert_allclose(nonnegative_coefficients(bright, components), 1.5 * shares, atol=1e-6)
        np.testing.assert_allclose(simplex_coefficients(bright, components).sum(1), 1.0, atol=1e-6)
        # Outside the cone of the components the free fit goes negative and the other two do not.
        outside = spectra - 0.6 * components[0]
        self.assertLess(free_coefficients(outside, components).min(), -0.1)
        self.assertGreaterEqual(nonnegative_coefficients(outside, components).min(), 0.0)
        # Each added constraint can only make the reconstruction worse, never better.
        error = lambda solver: reconstruction_error(outside, components, solver(outside, components)).mean()
        self.assertLessEqual(error(free_coefficients), error(nonnegative_coefficients) + 1e-12)
        self.assertLessEqual(error(nonnegative_coefficients), error(simplex_coefficients) + 1e-12)

    def test_shape_ignores_a_change_of_illumination(self):
        rng = np.random.default_rng(5)
        spectra = rng.uniform(0.1, 1.0, size=(20, 30))
        factor = rng.uniform(0.2, 3.0, size=(20, 1))
        shape, brightness = shape_and_brightness(spectra)
        dimmed_shape, dimmed_brightness = shape_and_brightness(factor * spectra)
        np.testing.assert_allclose(dimmed_shape, shape, atol=1e-12)
        np.testing.assert_allclose(dimmed_brightness - brightness, np.log(factor), atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(shape, axis=1), 1.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
