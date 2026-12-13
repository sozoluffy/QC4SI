"""Check that local averaging cannot carry spectra across held-out block boundaries."""
import pathlib
import sys
import types
import unittest
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'hyperspectral'))
from local_context import matrices


class LocalContextTests(unittest.TestCase):
    def test_block_isolation_and_constant_preservation(self):
        block = np.tile(np.array([0, 0, 0, 1, 1, 1]), (6, 1))
        cube = np.repeat(np.where(block == 0, 2., 100.)[..., None], 4, axis=2).astype(np.float32)
        scene = types.SimpleNamespace(cube=cube.reshape(-1, 4), height=6, width=6,
                                      block_id=block.ravel(), image=lambda x: x.reshape(6, 6))
        first = matrices(scene, True)
        for kind in ('mean3', 'mean5'):
            np.testing.assert_allclose(first[kind], scene.cube, rtol=1e-5)
        scene.cube[block.ravel() == 1] = 10000
        second = matrices(scene, True)
        for kind in ('mean3', 'mean5'):
            np.testing.assert_array_equal(first[kind][block.ravel() == 0], second[kind][block.ravel() == 0])
        self.assertFalse(np.allclose(matrices(scene, False)['mean3'], scene.cube))


if __name__ == '__main__':
    unittest.main()
