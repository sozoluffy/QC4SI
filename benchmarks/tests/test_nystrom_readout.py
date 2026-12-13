"""Check Nyström reconstruction and ridge readout against direct linear algebra."""
import pathlib
import sys
import unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'eo'))
from full_input_kernel import nystrom, kernel, ridge_family, ALPHAS


class NystromReadoutTests(unittest.TestCase):
    def test_reconstructs_kernel_when_all_points_are_landmarks(self):
        x=np.random.default_rng(2).normal(size=(16,8))
        for kind in ('product','rbf'):
            phi,_=nystrom(x,x,.1,kind)
            np.testing.assert_allclose(phi@phi.T,kernel(x,x,.1,kind),rtol=1e-9,atol=1e-10)

    def test_ridge_matches_direct_normal_equations(self):
        x=np.random.default_rng(4).normal(size=(40,7));y=np.arange(40)%10
        mean=x.mean(0);prior=np.eye(10)[y].mean(0);z=x-mean
        for alpha,(w,b) in zip(ALPHAS,ridge_family(x,y)):
            expected=np.linalg.solve(z.T@z+alpha*len(x)*np.eye(7),z.T@(np.eye(10)[y]-prior))
            np.testing.assert_allclose(w,expected,rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(b,prior-mean@expected,atol=1e-12)

if __name__=='__main__':unittest.main()
