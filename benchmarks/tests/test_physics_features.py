"""The input representations of the physics-guided feature study.

Run with:  python benchmarks/tests/test_physics_features.py
"""
import pathlib
import sys
import unittest

import numpy as np
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
from physics_features import BRIGHTNESS, COMPONENTS, FAMILIES, Representation, fit_predict, grid_counts  # noqa: E402
from projected_study import CS, WIDTHS, gamma_base  # noqa: E402


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        components = rng.uniform(0.2, 1.0, size=(6, 30)) * np.linspace(1.0, 2.0, 30)
        self.labels = rng.integers(1, 4, size=240)
        shares = rng.dirichlet(np.full(6, 0.5), size=240)
        self.spectra = (shares @ components) * rng.uniform(0.6, 1.4, size=(240, 1)) + rng.normal(scale=0.01, size=(240, 30))
        self.other = (rng.dirichlet(np.full(6, 0.5), size=50) @ components) * rng.uniform(0.6, 1.4, size=(50, 1))

    def test_every_family_gives_finite_inputs_of_the_expected_width(self):
        widths = {"spectra": 30, "pca": 8, "free": 8, "mixture": 8, "rebuilt": 30, "class_mixture": 3, "spectra_mixture": 38, "shape": 30, "shape_brightness": 31}
        for family, (_, variants) in FAMILIES.items():
            rep = Representation(family, variants[0], self.spectra, self.labels)
            for block in (rep(self.spectra), rep(self.other)):
                self.assertEqual(block.shape[1], widths[family], family)
                self.assertTrue(np.isfinite(block).all(), family)
        self.assertEqual([v["components"] for v in FAMILIES["mixture"][1]], list(COMPONENTS))
        self.assertEqual([v["brightness"] for v in FAMILIES["shape_brightness"][1]], list(BRIGHTNESS))

    def test_shape_does_not_see_a_change_of_illumination(self):
        rep = Representation("shape", {}, self.spectra, self.labels)
        np.testing.assert_allclose(rep(0.4 * self.other), rep(self.other), atol=1e-10)
        baseline = Representation("spectra", {}, self.spectra, self.labels)
        self.assertGreater(np.abs(baseline(0.4 * self.other) - baseline(self.other)).max(), 0.5)

    def test_brightness_has_the_stated_share_of_the_weight(self):
        for share in BRIGHTNESS:
            features = Representation("shape_brightness", {"brightness": share}, self.spectra, self.labels)(self.spectra)
            bands, brightness = features[:, :30], features[:, 30]
            self.assertAlmostEqual(brightness.var() / bands.var(0).sum(), share, places=6)

    def test_spectra_and_mixture_blocks_weigh_the_same(self):
        features = Representation("spectra_mixture", {"components": 8}, self.spectra, self.labels)(self.spectra)
        self.assertAlmostEqual(features[:, :30].var(0).sum(), features[:, 30:].var(0).sum(), places=6)

    def test_mixture_coefficients_are_constrained_and_the_control_is_not(self):
        mixture = Representation("mixture", {"components": 8}, self.spectra, self.labels)
        shares = mixture.blocks(self.other)[0]
        self.assertGreaterEqual(shares.min(), 0.0)
        np.testing.assert_allclose(shares.sum(1), 1.0, atol=1e-6)
        free = Representation("free", {"components": 8}, self.spectra, self.labels)
        np.testing.assert_array_equal(free.components, mixture.components)   # the same components, without the constraints
        self.assertLess(free.blocks(self.other)[0].min(), 0.0)
        self.assertEqual(mixture.error(self.other).shape, (50,))

    def test_representations_of_the_paired_constraint_study(self):
        variant = {"components": 8}
        fits = {family: Representation(family, variant, self.spectra, self.labels) for family in ("free", "nonneg", "mixture", "residual", "mixture_residual")}
        for family in ("nonneg", "mixture", "residual", "mixture_residual"):
            np.testing.assert_array_equal(fits[family].components, fits["free"].components)   # the same extreme pixels in every row
        self.assertGreaterEqual(fits["nonneg"].blocks(self.other)[0].min(), 0.0)
        shares, residual = fits["mixture"].blocks(self.other)[0], fits["residual"].blocks(self.other)[0]
        np.testing.assert_allclose(shares @ fits["mixture"].components + residual, self.other, atol=1e-9)   # coefficients and residual give the spectrum back
        both = fits["mixture_residual"](self.spectra)
        self.assertEqual(both.shape[1], 38)
        self.assertAlmostEqual(both[:, :8].var(0).sum(), both[:, 8:].var(0).sum(), places=6)
        # The controls: the same construction as linear maps of the spectrum.
        free_both, pca_both = (Representation(f, variant, self.spectra, self.labels) for f in ("free_both", "pca_both"))
        np.testing.assert_array_equal(free_both.components, fits["free"].components)
        coefficients, rest = free_both.blocks(self.other)
        np.testing.assert_allclose(coefficients @ free_both.components + rest, self.other, atol=1e-9)
        np.testing.assert_allclose(rest @ free_both.components.T, 0, atol=1e-7)   # the unconstrained residual is orthogonal to the components
        scores, rest = pca_both.blocks(self.other)
        np.testing.assert_allclose(pca_both.pca.inverse_transform(scores) + rest, pca_both.scaler.transform(self.other), atol=1e-9)
        for rep in (free_both, pca_both):
            both = rep(self.spectra)
            self.assertAlmostEqual(both[:, :8].var(0).sum(), both[:, 8:].var(0).sum(), places=6)
        # The guide: a weight of zero is the spectrum itself, and a share is that share of the weight of all bands.
        baseline = Representation("spectra", {}, self.spectra, self.labels)(self.other)
        np.testing.assert_array_equal(Representation("guide", {"share": 0}, self.spectra, self.labels)(self.other), baseline)
        guided = Representation("guide", {"components": 8, "share": 0.3}, self.spectra, self.labels)(self.spectra)
        self.assertAlmostEqual(guided[:, 30:].var(0).sum() / guided[:, :30].var(0).sum(), 0.3, places=6)

    def test_class_means_are_the_components(self):
        rep = Representation("class_mixture", {}, self.spectra, self.labels)
        np.testing.assert_allclose(rep.components[1], self.spectra[self.labels == 2].mean(0))

    def test_the_precomputed_svm_is_the_ordinary_one(self):
        train, target = Representation("spectra", {}, self.spectra, self.labels)(self.spectra), self.spectra[:60] * 1.01
        target = Representation("spectra", {}, self.spectra, self.labels)(target)
        ordinary = SVC(C=10.0, gamma=gamma_base(train) * 0.5).fit(train, self.labels).predict(target)
        np.testing.assert_array_equal(fit_predict(train, self.labels, target, 0.5, 10.0, chunk=17), ordinary)
        counts = grid_counts(train[:180], train[180:], self.labels[:180], self.labels[180:])
        self.assertEqual(counts.shape, (len(WIDTHS), len(CS)))
        self.assertTrue(((counts >= 0) & (counts <= 60)).all())


if __name__ == "__main__":
    unittest.main()
