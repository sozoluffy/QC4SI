"""Guard the separation of source, validation and outer-test spatial features."""
import pathlib
import sys
import types
import unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'hyperspectral'))
from features_study import build_features
from pavia_nested import alignment


class NestedFeatureTests(unittest.TestCase):
    def test_outer_region_does_not_change_inner_features(self):
        rng=np.random.default_rng(8)
        cube=rng.normal(size=(12*12,20)).astype(np.float32)
        columns=np.tile(np.arange(12),(12,1))
        masks=[columns<4,(columns>=4)&(columns<8),columns>=8]
        source=np.flatnonzero(masks[0].ravel())[:35]
        scene=types.SimpleNamespace(cube=cube,height=12,width=12,train_region=masks[0].ravel(),image=lambda x:x.reshape(12,12))
        before=build_features(scene,'morphology',source,True,region_masks=masks)
        scene.cube[masks[2].ravel()]=rng.normal(1000,100,size=(masks[2].sum(),20))
        after=build_features(scene,'morphology',source,True,region_masks=masks)
        np.testing.assert_allclose(before[~masks[2].ravel()],after[~masks[2].ravel()],rtol=1e-5,atol=1e-5)
        self.assertTrue(np.isfinite(after).all())

    def test_alignment_ignores_unselected_outer_pixels(self):
        x=np.random.default_rng(1).normal(size=(100,5))
        source=np.arange(100)<30;target=(np.arange(100)>=30)&(np.arange(100)<60)
        a,b=alignment(x,source,target)
        x[60:]=10000
        c,d=alignment(x,source,target)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)

if __name__=='__main__':unittest.main()
