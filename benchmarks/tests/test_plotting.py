"""Checks of the two figure helpers that other code relies on: translucent overlays and the file format.

Run with:  python benchmarks/tests/test_plotting.py
"""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import plotting as P  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402


class PlottingTests(unittest.TestCase):
    def test_overlay_tints_by_index_and_leaves_none_clear(self):
        fig, ax = plt.subplots()
        ax.imshow(np.zeros((2, 3, 3)))
        limits = ax.get_xlim(), ax.get_ylim()
        shown = P.overlay(ax, np.array([[0, 1, 2], [2, 1, 0]]), [None, "#ff0000", ("#0000ff", 0.25)], alpha=0.5)
        layer = shown.get_array()
        np.testing.assert_allclose(layer[0, 0], [0, 0, 0, 0])            # index 0: clear
        np.testing.assert_allclose(layer[0, 1], [1, 0, 0, 0.5])          # index 1: the default opacity
        np.testing.assert_allclose(layer[0, 2], [0, 0, 1, 0.25])         # index 2: its own opacity
        self.assertEqual((ax.get_xlim(), ax.get_ylim()), limits)         # the view of the image underneath is kept
        plt.close(fig)

    def test_overlay_accepts_a_colour_given_as_numbers(self):
        fig, ax = plt.subplots()
        shown = P.overlay(ax, np.array([[0]]), [(0.2, 0.4, 0.6, 1.0)], alpha=0.7)
        np.testing.assert_allclose(shown.get_array()[0, 0], [0.2, 0.4, 0.6, 0.7])
        plt.close(fig)

    def test_save_writes_the_format_of_the_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, magic in (("figure.png", b"\x89PNG"), ("figure.jpg", b"\xff\xd8\xff")):
                fig, ax = plt.subplots(figsize=(2, 2))
                ax.plot([0, 1], [0, 1])
                path = P.save(fig, pathlib.Path(folder) / name)
                self.assertTrue(path.read_bytes().startswith(magic))


if __name__ == "__main__":
    unittest.main()
