"""Check constrained mixture recovery and correction invariants."""
import pathlib
import sys
import unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'hyperspectral'))
from label_shift import estimate_prior, adjust


class LabelShiftTests(unittest.TestCase):
    def test_exact_prior_recovery(self):
        confusion=np.array([[.8,.15,.05],[.1,.7,.1],[.1,.15,.85]])
        truth=np.array([.1,.3,.6]);source=np.ones(3)/3
        estimated=estimate_prior(confusion,confusion@truth,source,0.)
        np.testing.assert_allclose(estimated,truth,atol=1e-4)
        self.assertTrue(np.all(estimated>=0));self.assertAlmostEqual(estimated.sum(),1.)

    def test_shrinkage_and_zero_strength(self):
        confusion=np.eye(3);source=np.ones(3)/3;target=np.array([.1,.3,.6])
        q=estimate_prior(confusion,target,source,100.)
        self.assertLess(np.linalg.norm(q-source),.01)
        probs=np.array([[.2,.3,.5],[.4,.4,.2]])
        np.testing.assert_allclose(adjust(probs,target,source,0),probs)
        np.testing.assert_allclose(adjust(probs,target,source,1).sum(axis=1),1.)

    def test_absent_class_never_gets_invented_prior(self):
        source=np.array([.5,.5,0.]); target=np.array([.1,.1,.8])
        estimate=estimate_prior(np.eye(3),target,source,.1)
        self.assertEqual(estimate[2],0.)
        self.assertAlmostEqual(estimate.sum(),1.)

if __name__=='__main__':unittest.main()
