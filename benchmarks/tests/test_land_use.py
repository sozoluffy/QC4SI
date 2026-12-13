"""Checks of the OpenStreetMap land-use reference: ring assembly, rasterization, and the class rule.

Run with:  python benchmarks/tests/test_land_use.py
"""
import pathlib
import sys
import unittest

import numpy as np
from affine import Affine

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eo"))
import common as C  # noqa: E402


def way(points, kind):
    return {"type": "way", "tags": {"landuse": kind}, "geometry": [{"lon": x, "lat": y} for x, y in points]}


def square(low, high):
    return [(low, low), (high, low), (high, high), (low, high), (low, low)]


class LandUseTests(unittest.TestCase):
    def test_rings_are_stitched_from_segments_in_any_order_and_direction(self):
        ring = square(0, 4)
        first, second, third = ring[:3], ring[2:4][::-1], ring[3:]
        rings = C.assemble_rings([second, third, first])
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0][0], rings[0][-1])
        self.assertEqual(set(rings[0]), set(ring))

    def test_an_open_chain_is_dropped_and_a_closed_way_is_kept(self):
        self.assertEqual(C.assemble_rings([[(0, 0), (1, 0), (1, 1)]]), [])
        self.assertEqual(C.assemble_rings([square(0, 1)]), [square(0, 1)])

    def test_rasterization_counts_cells_and_cuts_holes(self):
        # A 10 x 10 grid of one-degree cells with its upper-left corner at longitude 0, latitude 10.
        affine, shape = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0), (10, 10)
        hole = {"type": "relation", "tags": {"landuse": "residential"}, "members": [
            {"type": "way", "role": "outer", "geometry": [{"lon": x, "lat": y} for x, y in square(0, 10)]},
            {"type": "way", "role": "inner", "geometry": [{"lon": x, "lat": y} for x, y in square(4, 6)]}]}
        masks = C.rasterize_land_use([way(square(2, 6), "industrial"), hole], "EPSG:4326", affine, shape)
        self.assertEqual(int(masks["industrial"].sum()), 16)
        self.assertTrue(masks["industrial"][4:8, 2:6].all())  # latitude 2 to 6 is rows 4 to 7 from the top
        self.assertEqual(int(masks["residential"].sum()), 96)
        self.assertFalse(masks["residential"][4:6, 4:6].any())
        self.assertEqual(int(masks["commercial"].sum()) + int(masks["retail"].sum()), 0)

    def test_patch_fraction_is_the_share_of_the_patch_that_is_covered(self):
        mask = np.zeros((64, 128), dtype=bool)
        mask[:, :80] = True
        np.testing.assert_allclose(C.patch_fraction(mask), [1.0, 0.75, 0.25])  # patches start at columns 0, 32, 64

    def test_reference_rule(self):
        industrial = np.array([0.7, 0.0, 0.0, 0.7, 0.3, 0.0])
        residential = np.array([0.1, 0.65, 0.0, 0.0, 0.3, 0.2])
        built_up = np.array([0.8, 0.5, 0.05, 0.05, 0.6, 0.3])
        # industrial; residential; rest; land use and "not built-up" disagree; mixed; nothing clear
        np.testing.assert_array_equal(C.three_class_reference(industrial, residential, built_up), [0, 1, 2, -1, -1, -1])


if __name__ == "__main__":
    unittest.main()
