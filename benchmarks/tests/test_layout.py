"""Checks of ``qc4eo/layout.py``: which folder a result file goes to, and that no result file lies outside its folder.

Run with:  python benchmarks/tests/test_layout.py
"""
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qc4eo.layout import FOLDERS, Results, kind, routed  # noqa: E402


class KindTests(unittest.TestCase):
    def test_numbers_and_arrays_go_by_their_file_type(self):
        self.assertEqual(kind("pavia_u.json"), "json")
        self.assertEqual(kind("pavia_u_maps.npz"), "arrays")
        self.assertEqual(kind("case.partial.npz"), "arrays")
        self.assertEqual(kind("report.partial.json"), "json")

    def test_a_chart_is_a_plot_and_a_map_is_a_visual(self):
        for name in ("pavia_u_summary.png", "eurosat_advantage_verdicts.png", "berlin_voting.png", "reservoir_lorenz_forecast.png",
                     "encoding_lorenz96_curves.png", "published_task.png"):
            self.assertEqual(kind(name), "plots", name)
        for name in ("pavia_u_maps.png", "pavia_u_errors.png", "encoding_lorenz96_maps_step.png", "salinas_context_voting_comparison.png",
                     "tensor_train_flow_fields.png", "unmixing.png", "parameterization_lorenz96_forecast.png", "berlin_maps.jpg",
                     "pavia_u_errors_overlay.jpg"):
            self.assertEqual(kind(name), "visuals", name)

    def test_another_file_stays_beside_the_folders(self):
        self.assertEqual(kind("run.log"), "")
        self.assertEqual(kind("notes"), "")


class RoutedTests(unittest.TestCase):
    def test_the_folder_of_the_kind_is_put_before_the_name(self):
        self.assertEqual(routed("eo/eurosat_summary.png"), "eo/plots/eurosat_summary.png")
        self.assertEqual(routed("hyperspectral/pavia_u.json"), "hyperspectral/json/pavia_u.json")
        self.assertEqual(routed("pavia_u_errors_overlay.jpg"), "visuals/pavia_u_errors_overlay.jpg")

    def test_a_path_that_names_its_folder_is_left_alone(self):
        self.assertEqual(routed("eo/plots/eurosat_summary.png"), "eo/plots/eurosat_summary.png")
        self.assertEqual(routed("eo/run.log"), "eo/run.log")


class ResultsTests(unittest.TestCase):
    def test_a_track_routes_a_file_name_to_its_folder(self):
        folder = Results(pathlib.Path("results") / "eo")
        self.assertEqual((folder / "eurosat.json").as_posix(), "results/eo/json/eurosat.json")
        self.assertEqual((folder / "berlin_maps.npz").as_posix(), "results/eo/arrays/berlin_maps.npz")
        self.assertEqual((folder / "berlin_maps.jpg").as_posix(), "results/eo/visuals/berlin_maps.jpg")
        self.assertEqual((folder / "run.log").as_posix(), "results/eo/run.log")

    def test_the_folder_of_all_tracks_steps_into_the_track(self):
        top = Results("results", tracks=True)
        self.assertEqual((top / "eo/eurosat.json").as_posix(), "results/eo/json/eurosat.json")
        self.assertEqual((top / "climate" / "hhl_poisson.png").as_posix(), "results/climate/plots/hhl_poisson.png")
        self.assertEqual((top / "summary.json").as_posix(), "results/summary.json")

    def test_a_pattern_is_looked_up_in_every_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Results(temporary)
            folder.mkdir(parents=True, exist_ok=True)
            self.assertEqual(sorted(p.name for p in pathlib.Path(temporary).iterdir()), sorted(FOLDERS))
            for name in ("a_context_voting.json", "b_context_voting.json", "a_context_voting.npz", "a_summary.png"):
                (folder / name).write_text("x")
            self.assertEqual([p.name for p in folder.glob("*_context_voting.json")], ["a_context_voting.json", "b_context_voting.json"])
            self.assertEqual([p.parent.name for p in folder.glob("a_*")], ["arrays", "json", "plots"])


class RepositoryTests(unittest.TestCase):
    """The result files of this repository lie where the rule puts them."""

    def test_every_result_file_is_in_the_folder_of_its_kind(self):
        results = ROOT / "results"
        misplaced = []
        for track in sorted(p for p in results.iterdir() if p.is_dir()):
            for path in track.rglob("*"):
                if path.is_file() and kind(path.name) and path.parent != track / kind(path.name):
                    misplaced.append(path.relative_to(results).as_posix())
        self.assertEqual(misplaced, [])


if __name__ == "__main__":
    unittest.main()
