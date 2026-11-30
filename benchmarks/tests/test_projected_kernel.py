"""Validate reduced-state feature formula against full state-vector partial traces."""
import sys
import pathlib
import unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo.projected_kernel import projected_features


class ProjectedTests(unittest.TestCase):
    def test_against_explicit_quantum_states(self):
        rng = np.random.default_rng(41)
        for n in (1, 2, 5, 8):
            x = rng.normal(size=(5, n))
            signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
            for beta in (0., .5, 1.):
                scale = .37
                phase = x @ signs.T + beta * ((x[:, :-1] * x[:, 1:]) @ (signs[:, :-1] * signs[:, 1:]).T)
                state = np.exp(1j * scale * phase) / np.sqrt(2**n)
                expected = []
                for bit in range(n):
                    zero = np.flatnonzero(((np.arange(2**n) >> bit) & 1) == 0)
                    coherence = (state[:, zero].conj() * state[:, zero + (1 << bit)]).sum(axis=1) * 2
                    expected.append(coherence)
                expected = np.stack(expected, 1)
                actual = projected_features(x, scale, beta)
                np.testing.assert_allclose(actual[:, :n], expected.real, atol=1e-14)
                np.testing.assert_allclose(actual[:, n:], expected.imag, atol=1e-14)

    def test_projection_in_unit_disk(self):
        x = np.random.default_rng(9).normal(size=(20, 197))
        phi = projected_features(x, 1., .5)
        self.assertTrue(np.all(phi[:, :197]**2 + phi[:, 197:]**2 <= 1 + 1e-14))


if __name__ == '__main__': unittest.main()
