"""The closures of the Lorenz-96 study: the circuit against the simulator, sampling, and the classical models.

Run with:  python benchmarks/tests/test_closures.py
"""
import pathlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import closures as C  # noqa: E402
from qc4eo import qsim  # noqa: E402

C.EPOCHS = 2  # the tests need trained shapes, not trained models


def toy(rows=240, inputs=5, seed=0):
    rng = np.random.default_rng(seed)
    x = 3.0 + 2.0 * rng.standard_normal((rows, inputs))
    u = 1.0 + np.tanh(x[:, 0] - 3.0) + 0.2 * x[:, -1] + 0.05 * rng.standard_normal(rows)
    return x, u, np.repeat(np.arange(8), rows // 8)


def circuit(entangling=True, inputs=5, layers=3, seed=0):
    """A circuit closure with random parameters instead of trained ones."""
    x, u, _ = toy(inputs=inputs)
    model = C.Circuit(5, layers, entangling)
    model._fit_once(x, u, 0.03, seed)
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        model.model.theta.copy_(torch.randn_like(model.model.theta))
        model.model.scale.copy_(1.0 + 0.5 * torch.randn_like(model.model.scale))
        model.model.head.weight.copy_(torch.randn_like(model.model.head.weight))
    model._export()
    return model, x


class CircuitTests(unittest.TestCase):
    def test_merged_gates_equal_the_gate_by_gate_circuit(self):
        for entangling in (True, False):
            model, _ = circuit(entangling)
            angles = torch.randn(40, 5)
            with torch.no_grad():
                np.testing.assert_allclose(model.model.expectations(angles), model.model.gate_by_gate(angles), atol=2e-6)

    def test_numpy_evaluation_equals_the_simulator(self):
        for entangling in (True, False):
            for inputs in (1, 5):
                model, x = circuit(entangling, inputs)
                angles = torch.as_tensor(model._angles(model._standardized(x)), dtype=torch.float32)
                with torch.no_grad():
                    reference = model.model.gate_by_gate(angles).numpy()
                    output = model.model(angles).squeeze(-1).numpy()
                np.testing.assert_allclose(model.features(x), reference, atol=5e-6)
                np.testing.assert_allclose(model.predict(x), model.u_mean + model.u_std * output, atol=5e-5)
                np.testing.assert_allclose(model.exact(x), model.predict(x))

    def test_ring_permutation_is_the_cnot_ring(self):
        for qubits in (2, 3, 5):
            state = torch.randn(4, 2**qubits, dtype=qsim.CDTYPE)
            source = C.ring_permutation(qubits)
            np.testing.assert_allclose(state[:, source].numpy(), qsim.entangle(state, "ring").numpy(), atol=1e-7)

    def test_one_layer_without_entanglement_has_the_closed_form(self):
        model, x = circuit(entangling=False, layers=1)
        z = model._standardized(x)
        np.testing.assert_allclose(model.features(x), np.cos(model.offsets[0] + model.scales[0] * z), atol=1e-12)

    def test_one_input_is_repeated_over_the_qubits(self):
        model, x = circuit(inputs=1)
        np.testing.assert_array_equal(model._angles(np.array([[0.3], [-1.2]])), [[0.3] * 5, [-1.2] * 5])

    def test_parameter_count(self):
        model, _ = circuit()
        self.assertEqual(C.count_parameters(model.model), C.Circuit.parameter_count(5, 3))
        self.assertEqual(model.extra["parameters"], 51)

    def test_output_is_bounded_by_the_read_out(self):
        model, _ = circuit()
        far = 1e3 * np.random.default_rng(1).standard_normal((500, 5))
        limit = model.u_std * (np.abs(model.weights).sum() + abs(model.bias))
        self.assertTrue(np.all(np.abs(model.predict(far) - model.u_mean) <= limit + 1e-9))

    def test_sampling_has_the_exact_mean_and_the_stated_variance(self):
        model, x = circuit()
        rng = np.random.default_rng(5)
        rows, shots, repeats = x[:30], 20, 6000
        draws = np.stack([model.sampled(rows, shots, rng) for _ in range(repeats)])
        spread = np.sqrt(model.shot_variance(rows) / shots)
        np.testing.assert_allclose(draws.mean(0), model.exact(rows), atol=5 * spread.max() / np.sqrt(repeats))
        np.testing.assert_allclose(draws.var(0), spread**2, rtol=0.12)

    def test_gaussian_control_has_the_mean_and_variance_of_the_shots(self):
        model, x = circuit()
        rng = np.random.default_rng(11)
        rows, shots, repeats = x[:30], 20, 6000
        draws = np.stack([model.gaussian(rows, shots, rng) for _ in range(repeats)])
        spread = np.sqrt(model.shot_variance(rows) / shots)
        np.testing.assert_allclose(draws.mean(0), model.exact(rows), atol=5 * spread.max() / np.sqrt(repeats))
        np.testing.assert_allclose(draws.var(0), spread**2, rtol=0.12)

    def test_circuit_seconds_are_counted_as_circuit_work(self):
        from qc4eo import advantage as A

        x, u, _ = toy(rows=2400)
        model = C.Circuit(5, 3, True)
        model._fit_once(x, u, 0.03, 0)             # once without the clock, so that start-up costs are not timed
        _, total, quantum = A.timed(model._fit_once, x, u, 0.03, 0)
        self.assertGreater(quantum, 0.5 * total)   # training a circuit is circuit work and its backward pass
        _, total, quantum = A.timed(model.predict, np.tile(x, (10, 1)))
        self.assertGreater(quantum, 0.5 * total)   # so is evaluating it
        network = C.Mlp((7,), "mlp_equal", "MLP")
        _, total, quantum = A.timed(network._fit_once, x, u, 0.03, 0)
        self.assertEqual(quantum, 0.0)             # and a network without a circuit has none

    def test_one_shot_reads_every_qubit_as_plus_or_minus_one(self):
        model, x = circuit()
        outcome = model.signs @ model.weights
        single = (model.sampled(x[:50], 1, np.random.default_rng(6)) - model.u_mean) / model.u_std - model.bias
        self.assertTrue(np.all(np.abs(single[:, None] - outcome[None, :]).min(1) < 1e-9))

    def test_many_shots_approach_the_exact_value(self):
        model, x = circuit()
        error = np.abs(model.sampled(x, 10**7, np.random.default_rng(7)) - model.exact(x)).max()
        self.assertLess(error, 6 * np.sqrt(model.shot_variance(x).max() / 10**7))


class ClassicalTests(unittest.TestCase):
    def test_cubic_closure_recovers_a_cubic(self):
        x = np.linspace(-8, 14, 400)[:, None]
        u = 0.3 + 1.2 * x[:, 0] - 0.01 * x[:, 0] ** 2 - 0.002 * x[:, 0] ** 3
        groups = np.repeat(np.arange(8), 50)
        model = C.Polynomial(3).fit(x, u, groups, 0)
        self.assertEqual(model.setting, C.RIDGES[0])
        np.testing.assert_allclose(model.predict(np.array([[-10.0], [0.0], [16.0]])), [0.3 - 12 - 1 + 2, 0.3, 0.3 + 19.2 - 2.56 - 8.192], atol=1e-4)
        self.assertEqual(model.extra["parameters"], 4)
        self.assertEqual(set(model.extra["validation_mse"]), {str(r) for r in C.RIDGES})

    def test_linear_closure_is_least_squares(self):
        x, u, groups = toy()
        model = C.Polynomial(1).fit(x, u, groups, 0)
        design = np.column_stack([x, np.ones(len(x))])
        expected = design @ np.linalg.lstsq(design, u, rcond=None)[0]
        np.testing.assert_allclose(model.predict(x), expected, atol=2e-3 * u.std())

    def test_mlp_in_numpy_equals_the_network(self):
        x, u, groups = toy()
        model = C.Mlp((7,), "mlp_equal", "MLP")
        model._fit_once(x, u, 0.03, 0)
        with torch.no_grad():
            reference = model.model(torch.as_tensor(model._standardized(x), dtype=torch.float32)).squeeze(-1).numpy()
        np.testing.assert_allclose(model.predict(x), model.u_mean + model.u_std * reference, atol=1e-4)
        self.assertEqual(model.features(x).shape, (len(x), 7))

    def test_equal_size_network_is_within_half_a_unit_of_the_circuit(self):
        target = C.Circuit.parameter_count(5, 3)
        for inputs in (1, 5):
            hidden = C.equal_size_hidden(inputs, target)
            count = hidden * (inputs + 2) + 1
            self.assertLessEqual(abs(count - target), (inputs + 2) / 2)

    def test_setting_is_chosen_from_the_grid_on_grouped_folds(self):
        x, u, groups = toy()
        model = C.Mlp((4,), "mlp", "MLP").fit(x, u, groups, 0)
        self.assertIn(model.setting, C.RATES)
        self.assertEqual(len(model.extra["validation_mse"]), len(C.RATES))
        self.assertEqual(model.extra["setting"], model.setting)


class NoiseTests(unittest.TestCase):
    def test_with_stencil_gives_every_variable_its_neighbours(self):
        state = np.arange(16.0).reshape(2, 8)
        np.testing.assert_array_equal(C.with_stencil(lambda rows: rows[:, 0], (0,))(state), state)
        np.testing.assert_array_equal(C.with_stencil(lambda rows: rows[:, 1], (-1, 1))(state), np.roll(state, -1, 1))

    def test_white_noise_has_the_stated_deviation(self):
        rng = np.random.default_rng(8)
        x = np.zeros((200_000, 1))
        self.assertAlmostEqual(C.with_white_noise(lambda rows: rows[:, 0], 0.7, rng)(x).std(), 0.7, delta=0.01)
        varying = C.with_white_noise(lambda rows: rows[:, 0], lambda rows: np.where(np.arange(len(rows)) % 2 == 0, 0.0, 2.0), rng)(x)
        self.assertEqual(np.abs(varying[::2]).max(), 0.0)
        self.assertAlmostEqual(varying[1::2].std(), 2.0, delta=0.03)

    def test_red_noise_is_stationary_with_the_stated_memory(self):
        noise = C.RedNoise(lambda rows: np.zeros(len(rows)), 1.5, 0.9, np.random.default_rng(9))
        x = np.zeros((4000, 1))
        series = np.stack([noise(x) for _ in range(400)])
        self.assertAlmostEqual(series[0].std(), 1.5, delta=0.06)
        self.assertAlmostEqual(series[-1].std(), 1.5, delta=0.06)
        lag_one = np.mean(series[1:] * series[:-1]) / np.mean(series**2)
        self.assertAlmostEqual(lag_one, 0.9, delta=0.01)


if __name__ == "__main__":
    unittest.main()
