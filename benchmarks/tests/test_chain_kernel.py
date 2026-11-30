"""Compare the scalable contraction with explicit complex state vectors."""
import pathlib
import sys
import unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo.chain_kernel import fidelity_kernel


class ChainKernelTests(unittest.TestCase):
    def test_matches_explicit_state_vector(self):
        rng = np.random.default_rng(43)
        for d in (1,2,5,8):
            x, y = rng.normal(size=(7,d)), rng.normal(size=(4,d))
            signs = 1-2*((np.arange(2**d)[:,None] >> np.arange(d)) & 1)
            for beta in (0., .5, 1.):
                def state(a):
                    phase = a @ signs.T
                    if d > 1:
                        phase += beta * (a[:,:-1]*a[:,1:]) @ (signs[:,:-1]*signs[:,1:]).T
                    return np.exp(1j*np.sqrt(.17)*phase)/np.sqrt(2**d)
                expected = np.abs(state(x) @ state(y).conj().T)**2
                np.testing.assert_allclose(fidelity_kernel(x,y,.17,beta), expected, atol=2e-14)
                np.testing.assert_allclose(fidelity_kernel(x,y,.17,beta,backend='numpy'), expected, atol=2e-14)

    def test_numpy_backend_matches_default_at_high_dimension(self):
        rng = np.random.default_rng(11)
        x, y = rng.normal(size=(300,197)), rng.normal(size=(40,197))
        for beta in (0., .5):
            np.testing.assert_allclose(fidelity_kernel(x,y,1/197,beta,backend='numpy'), fidelity_kernel(x,y,1/197,beta), atol=1e-12)
        with self.assertRaises(ValueError): fidelity_kernel(x,y,1,backend='gpu')

    def test_high_dimension_psd_normalization(self):
        x = np.random.default_rng(9).normal(size=(20,197))
        for beta in (0., .5):
            k = fidelity_kernel(x,x,1/197,beta)
            np.testing.assert_allclose(k,k.T,atol=1e-14)
            np.testing.assert_allclose(k.diagonal(),1.,atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(k).min(), -1e-12)

    def test_zero_scale_and_input_checks(self):
        x = np.ones((3,10))
        np.testing.assert_array_equal(fidelity_kernel(x,x,0,.5),np.ones((3,3)))
        with self.assertRaises(ValueError): fidelity_kernel(x,x,-1)
        with self.assertRaises(ValueError): fidelity_kernel(x,np.ones((3,9)),1)


if __name__ == '__main__': unittest.main()
