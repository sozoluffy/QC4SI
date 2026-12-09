"""Checks of the two scripts that turn the paper into what others read: the arXiv source with every
number written out (``scripts/make_arxiv.py``) and the summary for language models
(``scripts/make_summary.py``). Each on a case with a known answer.

Run with:  python benchmarks/tests/test_arxiv.py
"""
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import make_arxiv as A  # noqa: E402
import make_summary as S  # noqa: E402

KNOWN = {"Draws": "ten", "Gap": "17", "GapWide": "20 to 44", "Table": "\\begin{tabular}{l}\nA \\\\\n\\end{tabular}\n", "Outer": "about \\Gap{} points"}


class ExpandTests(unittest.TestCase):
    """A macro is replaced by its body exactly as TeX prints it."""

    def test_an_empty_group_after_a_macro_goes_with_it(self):
        self.assertEqual(A.expand("over \\Draws{} training draws", KNOWN), "over ten training draws")

    def test_a_macro_before_a_sign_or_inside_mathematics(self):
        self.assertEqual(A.expand("\\Gap\\% and $F=\\Gap$, \\Gap.", KNOWN), "17\\% and $F=17$, 17.")

    def test_a_longer_name_is_not_taken_for_a_shorter_one(self):
        self.assertEqual(A.expand("\\GapWide{} and \\Gap{}", KNOWN), "20 to 44 and 17")

    def test_blanks_after_a_macro_are_dropped_as_tex_drops_them(self):
        self.assertEqual(A.expand("\\Gap points", KNOWN), "17points")
        self.assertEqual(A.expand("\\Gap\npoints", KNOWN), "17points")

    def test_a_paragraph_break_after_a_macro_stays(self):
        self.assertEqual(A.expand("is \\Gap\n\nNext paragraph", KNOWN), "is 17\n\nNext paragraph")

    def test_an_unknown_macro_and_a_line_break_are_left_alone(self):
        self.assertEqual(A.expand("\\textbf{x} \\\\Gap \\midrule", KNOWN), "\\textbf{x} \\\\Gap \\midrule")

    def test_a_table_is_put_in_whole_and_a_macro_inside_a_macro_is_expanded(self):
        self.assertEqual(A.expand("\\Table\n\\end{table}", KNOWN), "\\begin{tabular}{l}\nA \\\\\n\\end{tabular}\n\\end{table}")
        self.assertEqual(A.expand("\\Outer.", KNOWN), "about 17 points.")


class MacroFileTests(unittest.TestCase):
    def test_numbers_and_tables_are_read_from_the_generated_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = pathlib.Path(temporary)
            (folder / "numbers.tex").write_text("% a comment\n\\newcommand{\\Gap}{17}\n\\newcommand{\\Range}{55 to 96}\n", encoding="utf-8")
            (folder / "paper.tex").write_text("\\newcommand{\\Table}{%\n\\begin{tabular}{l}\nA \\\\\n\\end{tabular}\n}\n\\newcommand{\\Last}{0.058}\n", encoding="utf-8")
            found = A.macros(folder)
        self.assertEqual(found["Gap"], "17")
        self.assertEqual(found["Range"], "55 to 96")
        self.assertEqual(found["Last"], "0.058")
        self.assertEqual(found["Table"], "\\begin{tabular}{l}\nA \\\\\n\\end{tabular}\n")


class FigureNameTests(unittest.TestCase):
    def test_a_figure_gets_one_name_without_a_folder(self):
        self.assertEqual(A.flat_name("eo/eurosat_summary.png"), "eo_eurosat_summary.png")
        self.assertEqual(A.flat_name("ahead.jpg"), "ahead.jpg")
        self.assertNotIn("/", A.flat_name("a/b/c.png"))


class PlainTextTests(unittest.TestCase):
    def test_the_abstract_for_the_form_is_plain_text_on_one_line(self):
        text = "% a note for the editor\nThe models~lose 17\\% on\nunseen data -- ``as expected''.\n"
        self.assertEqual(A.plain(text), 'The models lose 17% on unseen data - "as expected".')

    def test_the_title_is_one_line_and_an_author_is_a_name_without_the_footnote(self):
        paper = "\\title{A Benchmark of Models:\\\\\nFrom One to Many}\n\\author{Ada Lovelace\\thanks{contact: ada@example.org} \\and Alan M.~Turing}\n\\date{2026}\n"
        self.assertEqual(A.title_and_authors(paper), ("A Benchmark of Models: From One to Many", ["Ada Lovelace", "Alan M. Turing"]))

    def test_an_affiliation_is_the_line_under_a_name(self):
        paper = ("\\title{A Benchmark}\n\\author{Ada Lovelace\\thanks{contact: ada@example.org}\\\\\n{\\normalsize Independent Researcher}"
                 " \\and Alan M.~Turing\\\\[2pt] {\\small Institute of Examples}\\\\ {\\small London, UK} \\and Grace Hopper}\n")
        self.assertEqual(A.authors_of(paper), [("Ada Lovelace", "Independent Researcher"), ("Alan M. Turing", "Institute of Examples, London, UK"),
                                               ("Grace Hopper", None)])
        self.assertEqual(A.title_and_authors(paper), ("A Benchmark", ["Ada Lovelace", "Alan M. Turing", "Grace Hopper"]))

    def test_a_finding_loses_its_references_and_keeps_its_emphasis_when_asked(self):
        item = " \\textbf{Entanglement lowers the accuracy.} The kernel is 2~points behind\n(Figure~\\ref{fig:x})."
        self.assertEqual(S.detex(item), "Entanglement lowers the accuracy. The kernel is 2 points behind.")
        self.assertEqual(S.detex(item, bold="**{}**"), "**Entanglement lowers the accuracy.** The kernel is 2 points behind.")

    def test_a_sentence_that_still_holds_latex_stops_the_build(self):
        with self.assertRaises(SystemExit):
            S.detex("The value is $x^2$ in \\emph{this} case.")

    def test_the_citation_is_built_from_title_authors_and_year(self):
        text, bibtex = S.citation("Benchmarking Models: a Study", ["Ada Lovelace", "Alan M. Turing"], 2026)
        self.assertEqual(text, f"Ada Lovelace, Alan M. Turing (2026). Benchmarking Models: a Study. arXiv:{S.ARXIV}. https://arxiv.org/abs/{S.ARXIV}")
        self.assertEqual(bibtex.splitlines()[0], "@misc{lovelace2026benchmarking,")
        self.assertIn("  author        = {Lovelace, Ada and Turing, Alan M.},", bibtex)
        self.assertIn("  title         = {Benchmarking Models: a Study},", bibtex)
        self.assertIn(f"  eprint        = {{{S.ARXIV}}},", bibtex)
        self.assertIn("  archivePrefix = {arXiv},", bibtex)
        self.assertIn(f"  url           = {{https://arxiv.org/abs/{S.ARXIV}}}", bibtex)
        self.assertTrue(bibtex.endswith("}"))


class SubmissionTests(unittest.TestCase):
    """The submission as it stands in the repository, when it has been built."""

    def setUp(self):
        self.source = ROOT / "report" / "arxiv" / "paper.tex"
        if not self.source.exists():
            self.skipTest("report/arxiv/paper.tex has not been built")

    def test_the_single_file_reads_nothing_outside_its_folder_and_holds_no_generated_macro(self):
        text = self.source.read_text(encoding="utf-8")
        self.assertNotIn("\\input{", text)
        self.assertNotIn("../", text)
        self.assertNotIn("\\bibliography{", text)
        self.assertIn("\\begin{thebibliography}", text)
        for name in A.macros():
            self.assertNotRegex(text, r"(?<!\\)\\%s(?![A-Za-z])" % name)

    def test_the_abstract_for_the_form_fits_and_is_ascii(self):
        lines = (ROOT / "report" / "arxiv" / "metadata.txt").read_text(encoding="utf-8").splitlines()
        abstract = lines[next(i for i, line in enumerate(lines) if line.startswith("Abstract")) + 1]
        self.assertLessEqual(len(abstract), A.ABSTRACT_LIMIT)
        self.assertTrue(abstract.isascii())
        self.assertNotIn("\\", abstract)


if __name__ == "__main__":
    unittest.main()
