"""The bounded encoding of a circuit, in the closures of the climate track and in the circuit classifier of the hyperspectral track.

Run with:  python benchmarks/tests/test_encoding.py
"""
import pathlib
import sys
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[0:0] = [str(ROOT / "hyperspectral"), str(ROOT)]
from qc4eo import closures as C  # noqa: E402
import encoding_check as E  # noqa: E402
import methods as M  # noqa: E402


class SquashTests(unittest.TestCase):
    def test_squash_is_odd_rising_and_stays_inside_the_unit_interval(self):
        z = np.linspace(-1e6, 1e6, 2001)
        s = C.squash(z)
        self.assertTrue(np.all(np.abs(s) < 1.0))
        self.assertTrue(np.all(np.diff(s) > 0))
        np.testing.assert_allclose(s, -C.squash(-z), atol=1e-15)
        np.testing.assert_allclose(C.squash(np.array([0.0, 1.0])), [0.0, 0.5])


class BoundedClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.x = rng.normal(0.0, 4.0, size=(600, 2))
        cls.u = np.sin(0.4 * cls.x[:, 0]) + 0.3 * cls.x[:, 1]
        epochs = C.EPOCHS
        C.EPOCHS = 8  # enough to move the parameters; the tests are about the form of the model
        try:
            cls.free = C.Circuit(4, 2, True)
            cls.bounded = C.Circuit(4, 2, True, bounded=True)
            cls.network = C.Mlp((5,), "mlp", "MLP", bounded=True)
            for model in (cls.free, cls.bounded, cls.network):
                model._fit_once(cls.x, cls.u, 0.1, 0)
        finally:
            C.EPOCHS = epochs

    def test_keys_and_labels_tell_the_two_circuits_apart(self):
        self.assertEqual((self.free.key, self.bounded.key), ("circuit", "circuit_bounded"))
        self.assertIn("bounded", self.bounded.label)

    def test_input_scales_of_a_bounded_circuit_stay_within_the_limit(self):
        self.assertLessEqual(np.abs(self.bounded.scales).max(), C.PHASE_LIMIT)
        angles = self.bounded._angles(self.bounded._standardized(1e6 * np.ones((1, 2))))
        self.assertLess(np.abs(angles * self.bounded.scales.max()).max(), C.PHASE_LIMIT)

    def test_fast_evaluation_of_the_bounded_circuit_is_the_gate_by_gate_circuit(self):
        z = self.bounded._standardized(self.x[:64])
        angles = torch.as_tensor(self.bounded._angles(z), dtype=torch.float32)
        with torch.no_grad():
            reference = self.bounded.model.gate_by_gate(angles).numpy()
        np.testing.assert_allclose(self.bounded.features(self.x[:64]), reference, atol=2e-5)

    def test_a_bounded_model_levels_off_far_from_its_training_rows(self):
        far = np.array([[1e3, 1e3], [1e6, 1e6], [-1e3, -1e3], [-1e6, -1e6]])
        for model in (self.bounded, self.network):
            out = model.predict(far)
            self.assertLess(abs(out[0] - out[1]), 0.02 * self.u.std(), model.key)
            self.assertLess(abs(out[2] - out[3]), 0.02 * self.u.std(), model.key)

    def test_a_circuit_with_free_scales_is_periodic_in_an_input(self):
        """With one input and equal scales the free circuit repeats after 2 pi / scale; the bounded circuit cannot."""
        model = C.Circuit(2, 1, True)
        model.centre, model.spread, model.u_mean, model.u_std = np.zeros(1), np.ones(1), 0.0, 1.0
        torch.manual_seed(0)
        model.model = C._Circuit(2, 1, True)
        with torch.no_grad():
            model.model.scale.fill_(1.7)
        model._export()
        x = np.linspace(-3.0, 3.0, 25)[:, None]
        period = 2 * np.pi / float(model.scales[0, 0])  # the scale as the circuit stores it
        self.assertGreater(np.ptp(model.predict(x)), 0.05)  # it is not a constant
        np.testing.assert_allclose(model.predict(x), model.predict(x + period), atol=1e-9)
        np.testing.assert_allclose(model.predict(x), model.predict(x + 10 * period), atol=1e-8)


class PixelCircuitTests(unittest.TestCase):
    def test_the_circuit_of_the_check_is_the_circuit_of_the_benchmark(self):
        torch.manual_seed(5)
        theirs = M._PixelCircuit(8, 3, 4)
        torch.manual_seed(5)
        ours = E._Circuit(8, 3, 4, bounded=False)
        x = torch.rand(6, 8) * np.pi
        with torch.no_grad():
            np.testing.assert_allclose(ours(x).numpy(), theirs(x).numpy(), atol=1e-6)

    def test_bounded_scales_of_the_pixel_circuit(self):
        model = E._Circuit(8, 3, 4, bounded=True)
        with torch.no_grad():
            model.scale.fill_(50.0)
            self.assertLessEqual(float(model.scales().abs().max()), C.PHASE_LIMIT + 1e-6)

    def test_encoded_inputs(self):
        class Feats:  # the two fitted steps of common.Features that the encodings use
            class scaler:
                transform = staticmethod(lambda cube: cube)

            class pca:
                transform = staticmethod(lambda cube: cube[:, :8])

            low, high = np.full(8, -1.0), np.full(8, 1.0)

        rng = np.random.default_rng(1)
        cube = rng.normal(size=(50, 8))
        cube[0] = 1e4  # a pixel far outside the training range
        for encoding in ("squashed", "linear"):
            method = E.Encoded("mlp", encoding)
            method.centre, method.spread = cube[1:].mean(0), cube[1:].std(0)
            z = method.inputs(Feats, cube)
            self.assertEqual(z.shape, (50, 8))
            self.assertEqual(bool(np.all(np.abs(z) < 1.0)), encoding == "squashed")
        anywhere, count = E.out_of_range(Feats, cube)
        self.assertTrue(anywhere[0] and count[0] == 8)
        np.testing.assert_array_equal(count[1:], (np.abs(cube[1:]) > 1.0).sum(1))

    def test_paired_difference_of_known_draws(self):
        d = E.paired([3.0, 5.0, 7.0], [2.0, 3.0, 4.0])
        self.assertAlmostEqual(d["mean"], 2.0)
        self.assertAlmostEqual(d["ci95"], 4.302652729911275 * 1.0 / np.sqrt(3))  # t quantile for two degrees of freedom; the differences have a spread of 1
        self.assertEqual(d["count"], 3)


if __name__ == "__main__":
    unittest.main()
