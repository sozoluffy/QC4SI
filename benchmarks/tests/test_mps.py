"""The matrix-product-state simulator of the layered chain circuit against the state-vector simulator and the closed form.

Run with:  python benchmarks/tests/test_mps.py
"""
import pathlib
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import qsim  # noqa: E402
from qc4eo.mps import bond_dimension, chain_expectations, chain_state  # noqa: E402
from qc4eo.projected_kernel import projected_features  # noqa: E402


def state_vector(x, scale, coupling, layers):
    """The same circuit on a full state vector, in double precision."""
    n = x.shape[1]
    signs = qsim.z_signs(n).double().numpy()
    phase = scale * (x @ signs.T + coupling * (x[:, :-1] * x[:, 1:]) @ (signs[:, :-1] * signs[:, 1:]).T)
    diagonal = torch.exp(1j * torch.from_numpy(phase))
    hadamard = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / 2 ** 0.5  # qsim.H is single precision
    state = torch.zeros(len(x), 2 ** n, dtype=torch.complex128)
    state[:, 0] = 1
    for _ in range(layers):
        for wire in range(n):
            psi = state.reshape([len(x)] + [2] * n).movedim(wire + 1, 1).reshape(len(x), 2, -1)
            state = (hadamard @ psi).reshape([len(x), 2] + [2] * (n - 1)).movedim(1, wire + 1).reshape(len(x), -1)
        state = state * diagonal
    return state


def expectations(state, n):
    """<X>, <Y>, <Z> of every wire from a state vector."""
    out = {"x": [], "y": [], "z": []}
    psi = state.reshape([state.shape[0]] + [2] * n)
    for wire in range(n):
        two = psi.movedim(wire + 1, 1).reshape(state.shape[0], 2, -1)
        coherence = (two[:, 0].conj() * two[:, 1]).sum(1)
        out["x"].append(2 * coherence.real)
        out["y"].append(2 * coherence.imag)
        out["z"].append(((two[:, 0].abs() ** 2).sum(1) - (two[:, 1].abs() ** 2).sum(1)))
    return torch.cat([torch.stack(out[k], 1) for k in "xyz"], 1).numpy()


class MpsTests(unittest.TestCase):
    def test_matches_the_state_vector_for_one_to_three_layers(self):
        rng = np.random.default_rng(3)
        for n in (1, 2, 5, 8):
            x = rng.normal(size=(4, n))
            for layers in (1, 2, 3):
                for coupling in (0.0, 0.5, 1.2):
                    expected = expectations(state_vector(x, 0.43, coupling, layers), n)
                    np.testing.assert_allclose(chain_expectations(x, 0.43, coupling, layers), expected, atol=1e-12)

    def test_one_layer_is_the_closed_form(self):
        x = np.random.default_rng(5).normal(size=(6, 40))
        features = chain_expectations(x, 0.3, 0.5, 1)
        closed = projected_features(x, 0.3, 0.5)
        np.testing.assert_allclose(features[:, :40], closed[:, :40], atol=1e-12)        # <X>
        np.testing.assert_allclose(np.abs(features[:, 40:80]), np.abs(closed[:, 40:]), atol=1e-12)  # <Y>, up to the sign convention
        np.testing.assert_allclose(features[:, 80:], 0, atol=1e-12)                     # <Z> vanishes after one layer

    def test_one_layer_gives_the_kernel_of_the_closed_form(self):
        from sklearn.metrics.pairwise import euclidean_distances
        x = np.random.default_rng(9).normal(size=(7, 30))
        np.testing.assert_allclose(euclidean_distances(chain_expectations(x, 0.3, 0.5, 1), squared=True),
                                   euclidean_distances(projected_features(x, 0.3, 0.5), squared=True), atol=1e-10)

    def test_two_layers_are_not_the_closed_form(self):
        x = np.random.default_rng(6).normal(size=(6, 12))
        self.assertGreater(np.abs(chain_expectations(x, 0.3, 0.5, 2)[:, 24:]).max(), 0.05)   # <Z> is no longer zero

    def test_state_is_normalized_and_has_the_stated_bond_dimension(self):
        x = np.random.default_rng(7).normal(size=(3, 200))
        for layers in (1, 2, 3):
            sites = chain_state(x, 0.2, 0.5, layers)
            self.assertEqual(max(t.shape[1] for t in sites), bond_dimension(layers))
            features = chain_expectations(x, 0.2, 0.5, layers)
            radius = features[:, :200] ** 2 + features[:, 200:400] ** 2 + features[:, 400:] ** 2
            self.assertTrue(np.all(radius <= 1 + 1e-9))                                  # every one-qubit state lies in the Bloch ball

    def test_chunking_does_not_change_the_result(self):
        x = np.random.default_rng(8).normal(size=(9, 10))
        np.testing.assert_allclose(chain_expectations(x, 0.5, 0.5, 2, chunk=4), chain_expectations(x, 0.5, 0.5, 2, chunk=100), atol=1e-13)


if __name__ == "__main__":
    unittest.main()
