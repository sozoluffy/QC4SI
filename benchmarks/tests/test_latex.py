"""Checks of the helpers that feed the paper: reading a table of RESULTS.md, reading a number from a
cell, finding the title drawn inside a figure, and the paper's opening and appendix (what counts as
level, each model against its counterpart, the captions and the wording of the tables). Each on a
case with a known answer.

Run with:  python benchmarks/tests/test_latex.py
"""
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import make_latex as L  # noqa: E402

REPORT = """# Report
## First section
### Part one
| Model | Accuracy | Control |
|---|---|---|
| A | 68.5 ± 2.0 | 67.4 ± 1.1 |
| B | 45.3× | |
### Part two
#### Capacity
| Model | Share |
|---|---|
| A | 0.80 ± 0.03 |
#### Other
| Model | Share |
|---|---|
| A | -4.5 ± 1.6 |
## Second section
| Model | Time |
|---|---|
| Learned | >= 14.50 |
| Large | 30,534 |
| Small | 2.1e-06 |
""".splitlines()


class TableTests(unittest.TestCase):
    def setUp(self):
        self.found = L.sections(L.parse(REPORT))

    def test_tables_are_found_by_section_part_and_subpart(self):
        self.assertEqual(len(L.tables(self.found, "First section")), 3)
        self.assertEqual(len(L.tables(self.found, "First section", "Part one")), 1)
        self.assertEqual(len(L.tables(self.found, "First section", "Part two")), 2)
        capacity = L.tables(self.found, "First section", "Part two", "Capacity")
        self.assertEqual(capacity, [(["Model", "Share"], [["A", "0.80 ± 0.03"]])])

    def test_a_missing_table_stops_the_build(self):
        with self.assertRaises(SystemExit):
            L.tables(self.found, "First section", "Part three")

    def test_a_cell_is_read_by_row_and_column(self):
        table = L.tables(self.found, "First section", "Part one")[0]
        self.assertEqual(L.cell(table, "A", "Control"), "67.4 ± 1.1")
        self.assertEqual(L.cell(table, "B", "Control"), "")
        with self.assertRaises(SystemExit):
            L.cell(table, "C", "Control")

    def test_number_reads_the_first_number_of_a_cell(self):
        for text, value in (("68.5 ± 2.0", 68.5), ("45.3×", 45.3), ("-4.5 ± 1.6", -4.5), (">= 14.50", 14.5), ("30,534", 30534.0), ("2.1e-06", 2.1e-06),
                            ("+0.4 ± 0.9", 0.4), ("54%", 54.0)):
            self.assertAlmostEqual(L.number(text), value)


class TitleTests(unittest.TestCase):
    def picture(self, lines, gap, dpi=200):
        """A white image with ``lines`` title lines 30 pixels high and 6 apart, a gap, and then content."""
        rows, top = np.full((1000, 400), 255, dtype=np.uint8), 20
        for _ in range(lines):
            rows[top:top + 30, 20:300] = 0
            top += 36
        end = top - 6
        rows[end + gap:900, 20:380] = 0
        folder = tempfile.mkdtemp()
        path = pathlib.Path(folder) / "figure.png"
        Image.fromarray(rows).save(path, dpi=(dpi, dpi))
        return path, end, gap

    def test_the_title_ends_in_the_middle_of_the_first_wide_gap(self):
        for lines in (1, 2, 3):
            path, end, gap = self.picture(lines, gap=28)
            self.assertAlmostEqual(L.title_share(path), (end - 1 + end + gap) / 2 / 1000)

    def test_the_gap_between_the_lines_of_a_title_is_not_its_end(self):
        path, end, gap = self.picture(2, gap=28)
        self.assertGreater(L.title_share(path) * 1000, 20 + 36 + 30)  # below the second line

    def test_an_image_without_a_gap_stops_the_build(self):
        path, _, _ = self.picture(1, gap=10)  # 10 pixels at 200 dpi is less than a tenth of an inch
        with self.assertRaises(SystemExit):
            L.title_share(path)


class PaperTests(unittest.TestCase):
    """The paper's opening and appendix: what counts as level, each model against its counterpart, and the tables."""

    def test_a_paired_difference_is_level_when_its_interval_holds_zero(self):
        self.assertEqual(L.paired_verdict(+2.3, 1.6), "ahead")
        self.assertEqual(L.paired_verdict(-4.5, 1.6), "behind")
        self.assertEqual(L.paired_verdict(+0.4, 0.9), "level")
        self.assertEqual(L.paired_verdict(-1.1, 1.5), "level")
        self.assertEqual(L.paired_verdict(+1.0, 1.0), "level")  # an interval that ends at zero does not exclude it

    def test_the_comparisons_with_a_counterpart_are_consistent(self):
        comparisons = L.counterpart_comparisons()
        if not comparisons:
            self.skipTest("the result files of the study with ten draws are not here")
        for c in comparisons:
            self.assertEqual(c["verdict"], L.paired_verdict(c["mean"], c["half"]))
            self.assertAlmostEqual(c["mean"], c["own"] - c["other"], places=3)  # a paired mean is the difference of the two means
            self.assertNotEqual(c["family"], "classical")
            self.assertGreater(c["half"], 0)
        keys = {(c["dataset"], c["key"]) for c in comparisons}
        self.assertEqual(len(keys), len(comparisons))  # one comparison per model and dataset
        header, rows = L.paper_counterpart_rows(comparisons, comparisons)
        self.assertEqual(len(rows), len({c["key"] for c in comparisons}))
        self.assertEqual(header[:2], ["Model", "Classical counterpart"])

    def test_a_claim_that_no_longer_holds_stops_the_build(self):
        L.claim(True, "a sentence that holds")
        with self.assertRaises(SystemExit):
            L.claim(False, "a sentence that the results no longer show")

    def test_a_caption_goes_on_the_first_page_of_a_table_and_the_head_on_every_page(self):
        lines, wide = L.table(["Model", "Accuracy"], [["A", "68.5 ± 2.0"], ["B", "67.4 ± 1.1"]])
        self.assertFalse(wide)
        out = L.captioned(lines, "The table lists two models.", "tab:two")
        self.assertEqual(sum(line.startswith(r"\caption{") for line in out), 1)
        self.assertEqual(out.count(r"\toprule"), 2)  # the first page and the pages after it
        self.assertLess(out.index(r"\endfirsthead"), out.index(r"\endhead"))

    def test_the_appendix_uses_the_wording_of_the_paper(self):
        self.assertEqual(L.appendix_name("random_10"), "Random split, 10%")
        self.assertEqual(L.appendix_name("SVM (RBF), 8 PCA features"), "RBF kernel SVM, 8 principal components")
        self.assertEqual(L.appendix_name("Reference: SVM (RBF), all bands"), "RBF kernel SVM, all bands")
        self.assertEqual(L.appendix_name("Bagging, 4-qubit circuits, 8 PCA features"), "Bagging, 4-qubit circuits, 8 principal components")


class NameTests(unittest.TestCase):
    def test_a_paper_name_spells_out_a_label_and_keeps_an_unknown_one(self):
        self.assertEqual(L.paper_name("SVM (RBF), 8 PCA features"), "RBF kernel SVM, 8 principal components")
        self.assertEqual(L.paper_name("Quantum extreme learning"), "Quantum extreme learning")

    def test_the_closures_and_encodings_get_the_wording_of_the_paper(self):
        self.assertEqual(L.appendix_name("Circuit"), "Circuit, linear encoding")
        self.assertEqual(L.appendix_name("Circuit, bounded angles"), "Circuit, bounded encoding")
        self.assertEqual(L.appendix_name("MLP of the circuit's size, squashed inputs"), "MLP with the parameter count of the circuit, bounded inputs")
        self.assertEqual(L.appendix_name("Circuit classifier, clipped angles (the benchmark's)"), "Circuit classifier, clipped encoding")


class _Saved(dict):
    """A stand-in for a loaded ``.npz`` file: a dictionary that lists its arrays."""

    files = property(lambda self: list(self))


class AheadTests(unittest.TestCase):
    """How often each model of a pair has the correct class on a reference patch, over all of its training runs."""

    def test_one_map_each_counts_a_patch_once(self):
        reference = np.array([0, 1, 2, 1])
        saved = _Saved(quantum=np.array([0, 1, 0, 0]), classical=np.array([0, 2, 2, 0]))
        of_quantum, of_classical = L.ahead_counts(saved, reference, "quantum", "classical")
        self.assertEqual(of_quantum.tolist(), [1, 1, 0, 0])
        self.assertEqual(of_classical.tolist(), [1, 0, 1, 0])

    def test_a_model_with_several_runs_counts_every_run_and_not_only_the_saved_map(self):
        reference = np.array([0, 1, 2])
        saved = _Saved(quantum=np.array([0, 0, 0]), quantum__runs=np.array([[0, 0, 0], [0, 1, 2], [1, 1, 2]]),
                       classical=np.array([0, 1, 2]), classical__runs=np.array([[0, 1, 2], [1, 1, 0], [1, 0, 0]]))
        of_quantum, of_classical = L.ahead_counts(saved, reference, "quantum", "classical")
        self.assertEqual(of_quantum.tolist(), [2, 2, 2])
        self.assertEqual(of_classical.tolist(), [1, 2, 1])


if __name__ == "__main__":
    unittest.main()
