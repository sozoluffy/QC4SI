"""The bridge to quantum-advantage-checker, on cases with a known answer.

Run with:  python benchmarks/tests/test_advantage.py

The package is not public and is not on PyPI. Without it the tests that need it are skipped
and the ones that do not (the clock, the feature matrix of a kernel, the Fisher matrix) still run.
"""
import importlib.util
import math
import pathlib
import sys
import time
import types
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
import advantage_check as AC  # noqa: E402
import methods as M  # noqa: E402
from common import Features  # noqa: E402
from qc4eo import advantage as A  # noqa: E402
from qc4eo import anneal, qsim  # noqa: E402

HAVE_CHECKER = importlib.util.find_spec("quantum_advantage_checker") is not None
needs_checker = unittest.skipUnless(HAVE_CHECKER, "quantum-advantage-checker is not installed")


def rbf(x, width=1.0):
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * width**2))


class RepresentationTests(unittest.TestCase):
    def test_kernel_features_reproduce_the_kernel(self):
        kernel = rbf(np.random.default_rng(0).normal(size=(40, 3)))
        features = A.kernel_features(kernel)
        self.assertEqual(features.shape, (40, 40))
        np.testing.assert_allclose(features @ features.T, kernel, atol=1e-10)

    def test_a_rank_deficient_kernel_gets_zero_columns_not_noise(self):
        x = np.random.default_rng(1).normal(size=(30, 2))
        features = A.kernel_features(x @ x.T)  # rank 2; its other eigenvalues are roundoff of either sign
        np.testing.assert_allclose(features @ features.T, x @ x.T, atol=1e-9)
        self.assertLess(np.abs(features[:, 2:]).max(), 1e-6)

    def test_trace_normalization(self):
        features = A.trace_normalized(np.random.default_rng(2).normal(size=(25, 7)) * 40.0)
        self.assertAlmostEqual(float((features**2).sum()), 25.0, places=9)

    def test_one_vs_rest_columns_have_squared_length_n(self):
        targets = A.one_vs_rest(np.array([1, 2, 2, 3, 1]), [1, 2, 3])
        np.testing.assert_array_equal(targets[:, 1], [-1, 1, 1, -1, -1])
        np.testing.assert_array_equal((targets**2).sum(0), [5, 5, 5])


class ClockTests(unittest.TestCase):
    def test_circuit_work_is_counted_and_classical_work_is_not(self):
        def work():
            time.sleep(0.05)  # classical
            state = qsim.zz_feature_map(torch.rand(64, 6), 2, True)
            return qsim.fidelity_kernel(state, state)

        _, total, quantum = A.timed(work)
        self.assertGreater(quantum, 0.0)
        self.assertLessEqual(quantum, total - 0.045)

    def test_nested_calls_are_counted_once(self):
        with A.quantum_clock() as clock:
            start = time.perf_counter()
            qsim.expval_x(qsim.hadamard_all(qsim.zero_state(8, 5)))  # expval_x calls hadamard_all, which calls apply
            elapsed = time.perf_counter() - start
        self.assertLessEqual(clock.seconds, elapsed)

    def test_the_patches_are_removed(self):
        before = (qsim.apply, qsim.fidelity_kernel, anneal.solve_qubo, torch.Tensor.backward)
        with A.quantum_clock():
            self.assertIsNot(qsim.apply, before[0])
        self.assertEqual((qsim.apply, qsim.fidelity_kernel, anneal.solve_qubo, torch.Tensor.backward), before)

    def test_a_backward_pass_counts_only_after_a_circuit(self):
        weight = torch.nn.Parameter(torch.rand(4))
        with A.quantum_clock() as clock:
            (weight**2).sum().backward()
            self.assertEqual(clock.seconds, 0.0)  # a classical network: nothing to count
            qsim.expval_z(qsim.apply_all(qsim.zero_state(1, 4), qsim.ry(weight))).sum().backward()
            forward_and_backward = clock.seconds
            self.assertFalse(clock.pending)
        self.assertGreater(forward_and_backward, 0.0)

    def test_the_qubo_solver_is_on_the_quantum_side(self):
        q = np.random.default_rng(3).normal(size=(12, 12))
        _, total, quantum = A.timed(lambda: anneal.solve_qubo(q + q.T, num_reads=4, num_sweeps=50, seed=0))
        self.assertGreater(quantum, 0.5 * total)


class ControlTests(unittest.TestCase):
    """The classical controls of the annealing formulations differ from them only in the solver."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = np.repeat([1, 2, 3], 40)
        self.cube = (rng.normal(size=(120, 20)) + self.y[:, None]).astype(np.float32)
        self.feats = Features(types.SimpleNamespace(cube=self.cube), np.arange(120))

    def test_the_exact_ensemble_is_the_control_the_qubo_ensemble_fits_beside_itself(self):
        quantum, exact = M.QuboSvmEnsemble(), AC.ExactSvmEnsemble()
        quantum.fit(self.feats, self.cube, self.y, 3)
        exact.fit(self.feats, self.cube, self.y, 3)
        np.testing.assert_array_equal(exact.predict(self.feats, self.cube), quantum.predict_control(self.feats, self.cube))

    def test_the_exact_coreset_svm_uses_the_coreset_of_the_qubo_one(self):
        quantum, exact = M.CoresetQuboSvm(), AC.ExactCoresetSvm()
        quantum.fit(self.feats, self.cube, self.y, 5)
        exact.fit(self.feats, self.cube, self.y, 5)
        np.testing.assert_array_equal(exact.support, quantum.support)
        self.assertEqual(exact.gamma, quantum.gamma)
        self.assertGreater((exact.predict(self.feats, self.cube) == self.y).mean(), 0.9)

    def test_greedy_band_selection_picks_twelve_distinct_bands(self):
        model = AC.GreedyBandSelection()
        model.fit(self.feats, self.cube, self.y, 0)
        self.assertEqual(len(set(model.bands.tolist())), 12)
        self.assertEqual(model.predict(self.feats, self.cube).shape, (120,))

    def test_every_comparator_is_a_classical_model_of_the_study(self):
        for key, spec in AC.MODELS.items():
            for comparator in spec["comparators"]:
                self.assertEqual(AC.MODELS[comparator]["kind"], "classical", (key, comparator))
        self.assertEqual(set(AC.ORDER), set(AC.MODELS))


class FisherTests(unittest.TestCase):
    def test_fisher_matrix_of_a_linear_softmax_model(self):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 4, bias=False)
        x = torch.rand(20, 3)
        matrices = A.fisher_matrices(model, x, draws=2, seed=5)
        generator = torch.Generator().manual_seed(5)
        for matrix in matrices:
            weight = -1.0 + 2.0 * torch.rand(4, 3, generator=generator)
            p = torch.softmax(x @ weight.T, -1).double()
            centre = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]  # covariance of the one-hot label
            expected = torch.einsum("nab,ni,nj->aibj", centre, x.double(), x.double()).reshape(12, 12) / len(x)
            np.testing.assert_allclose(matrix, expected.numpy(), atol=1e-6)

    @needs_checker
    def test_an_isotropic_fisher_matrix_has_the_known_effective_dimension(self):
        out = A.effective_dimensions(np.eye(6)[None], [10_000], bootstrap=3)
        kappa = 10_000 / (2 * math.pi * math.log(10_000))
        self.assertAlmostEqual(out["normalized"][0], math.log1p(kappa) / math.log(kappa), places=9)
        self.assertEqual(out["parameters"], 6)


@needs_checker
class CheckerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.labels = np.repeat([0, 1], 30)
        self.x = rng.normal(size=(60, 4)) + 2.5 * self.labels[:, None]
        self.targets = A.one_vs_rest(self.labels, [0, 1])

    def model(self, name, features, kind="classical"):
        features = A.trace_normalized(features)
        return {"features": features, "record": A.record(name, kind, features, self.x, self.targets)}

    def test_the_identity_kernel_only_memorizes(self):
        features = np.eye(60)
        values = A.scalars(A.record("identity", "classical", features, self.x, self.targets), features, self.targets)
        self.assertAlmostEqual(values["model_complexity_share"], 1.0 / (1.0 + A.REGULARIZATION) ** 2, places=6)  # s_K = N, up to the regularization
        self.assertEqual(values["rank"], 60)
        self.assertAlmostEqual(values["cumulative_power_all"], 1.0, places=9)  # it can fit any labels in sample

    def test_a_kernel_made_of_the_labels_is_fully_aligned(self):
        features = self.targets[:, :1]  # one feature: the label itself
        values = A.scalars(A.record("labels", "classical", features, self.x, self.targets), features, self.targets)
        self.assertAlmostEqual(values["kernel_target_alignment"], 1.0, places=9)
        self.assertAlmostEqual(values["cumulative_power_top"]["10"], 1.0, places=9)
        self.assertEqual(values["rank"], 1)

    def test_a_kernel_is_comparable_with_itself_and_not_with_one_it_cannot_reproduce(self):
        kernel = A.kernel_features(rbf(self.x, 2.0))
        models = {"rbf": self.model("rbf", kernel), "copy": self.model("copy", kernel, "qml"), "identity": self.model("identity", np.eye(60), "qml"),
                  "one_feature": self.model("one_feature", self.targets[:, :1])}
        rows = {(r["reference"], r["candidate"]): r for r in A.geometry(models, ["rbf", "one_feature"], ["copy", "identity"], share=0.5)}
        same = rows[("rbf", "copy")]
        self.assertEqual(same["status"], "CLASSICAL_GUARANTEED_COMPARABLE")
        self.assertLessEqual(same["g_reference_vs_candidate"], 1.0 + 1e-9)
        self.assertLessEqual(same["g_tra_reference_vs_candidate"], A.MAX_TRAINING_ERROR)
        self.assertAlmostEqual(same["g_threshold"], 0.5 * math.sqrt(60))
        # a rank-one kernel cannot reproduce the functions of the identity kernel: the training-error term says so
        far = rows[("one_feature", "identity")]
        self.assertEqual(far["status"], "LABEL_DEPENDENT")
        self.assertGreater(far["g_tra_reference_vs_candidate"], A.MAX_TRAINING_ERROR)
        self.assertIsNone(far["paper_rule_g_gen"])  # no regularization meets the paper's bound, so the paper's g is unbounded

    def test_the_paper_rule_is_computed_only_where_asked(self):
        kernel = A.kernel_features(rbf(self.x, 2.0))
        models = {"rbf": self.model("rbf", kernel), "other": self.model("other", self.x), "copy": self.model("copy", kernel, "qml")}
        rows = A.geometry(models, ["rbf", "other"], ["copy"], share=0.5, paper_rule=("rbf",))
        self.assertIn("paper_rule_g_gen", rows[0])
        self.assertNotIn("paper_rule_g_gen", rows[1])

    def runs(self, quality, fit=1.0, quantum=0.0):
        return {size: {"seeds": [0, 1, 2, 3], "held_out": [q + size / 100 for q in quality], "fit_s": [fit] * 4, "predict_s": [0.1] * 4,
                       "quantum_fit_s": [quantum] * 4, "quantum_predict_s": [0.0] * 4} for size in (10, 50)}

    def contract(self):
        return A.checker().l1.learning_service_contract(
            task="t", accuracy_metric="accuracy", accuracy_estimator={"estimator": "share correct"}, accuracy_epsilon=2.0,
            quality_direction="higher", data_protocol={"split": "s"}, size_axis="training pixels", tuning_budget={"search": "g"}, seeds=[0, 1, 2, 3])

    def test_the_cost_of_a_quantum_model_is_its_classical_part(self):
        record = A.evidence("q", self.runs([70, 71, 69, 70], fit=5.0, quantum=4.0), "held_out", {"qubits": 8})
        cost = record["sizes"][10]["cost"]
        self.assertAlmostEqual(cost["training_s"], 1.0)
        self.assertAlmostEqual(cost["quantum_resources"]["simulated_circuit_seconds"], 4.0)
        self.assertEqual(cost["quantum_resources"]["qubits"], 8)

    def test_an_equal_and_cheaper_comparator_excludes_an_advantage(self):
        reference = A.evidence("quantum", self.runs([70, 71, 69, 70], fit=5.0, quantum=3.0), "held_out", {"qubits": 8})
        equal = A.evidence("classical", self.runs([70.2, 70.9, 69.1, 70.1], fit=1.0), "held_out")
        verdict = A.quality_comparison(self.contract(), reference, [equal])
        self.assertEqual(verdict["status"], "NO_ADVANTAGE_AT_MATCHED_QUALITY")
        # the same accuracy at a higher classical cost is not an exclusion: the quantum run time decides
        slow = A.evidence("classical", self.runs([70.2, 70.9, 69.1, 70.1], fit=9.0), "held_out")
        verdict = A.quality_comparison(self.contract(), reference, [slow])
        self.assertEqual(verdict["status"], "INCONCLUSIVE")
        self.assertEqual({row["status"] for row in verdict["per_model"]["classical"]}, {"MATCHED_QUALITY_HIGHER_CLASSICAL_COST"})

    def test_a_gap_beyond_the_tolerance_against_every_comparator_is_a_crossover(self):
        reference = A.evidence("quantum", self.runs([80, 81, 79, 80]), "held_out", {"qubits": 8})
        worse = [A.evidence(name, self.runs([70 + shift, 71, 69, 70 - shift]), "held_out") for name, shift in (("a", 0.2), ("b", 0.4))]
        verdict = A.quality_comparison(self.contract(), reference, worse)
        self.assertEqual(verdict["status"], "CONDITIONAL_CROSSOVER")
        self.assertEqual(verdict["crossover_sizes"], [10, 50])

    def test_the_label_frontier(self):
        scaling = A.checker().scaling
        resource = {"name": "training_pixels", "unit": "labelled pixels", "scope": "all classes"}
        scale = {"held_out_pixels": 100}
        declared = scaling.learning_scaling_contract(
            task="t", quality_metric="accuracy", quality_target=75.0, quality_direction="higher", size_axes=["held_out_pixels"], scales=[scale],
            seeds=[0, 1, 2, 3], data_protocol={"split": "s"}, tuning_budget={"search": "g"}, resource=resource)

        def model(name, kind, evidence, quality):
            return {"name": name, "kind": kind, "evidence_type": evidence,
                    "cells": [{"configuration": f"{size} per class", "scale": scale, "seeds": [0, 1, 2, 3], "quality": values,
                               "resource": dict(resource, value=size)} for size, values in quality.items()]}

        classical = model("classical", "classical", "classical_measured", {10: [70, 71, 72, 70], 20: [76, 77, 78, 76], 50: [80, 81, 82, 80]})
        quantum = model("quantum", "qml", "ideal_statevector", {10: [60, 61, 62, 60], 20: [70, 71, 72, 70], 50: [78, 79, 80, 78]})
        out = A.frontier(declared, [classical, quantum])
        self.assertEqual(out["observed"]["status"], "CLASSICAL_MATCHES_OR_BETTERS")
        self.assertEqual(out["models"]["classical"]["best_observed"], 20)
        self.assertEqual(out["models"]["quantum"]["best_observed"], 50)
        self.assertEqual(out["observed"]["qml"]["configuration"], "50 per class")
        self.assertAlmostEqual(out["observed"]["resource_ratio"], 20 / 50)
        self.assertIsNone(out["models"]["classical"]["certified"])  # four draws cannot certify anything
        self.assertEqual(out["resources"], [10, 20, 50])
        self.assertEqual(out["practical_quantum_advantage"], "NOT_EVALUATED")

    def test_rounding_keeps_structure_and_drops_digits(self):
        out = A.rounded({"a": [1.23456789, np.float64(2.0), np.int64(3)], "b": float("nan"), "c": "text"})
        self.assertEqual(out, {"a": [1.23457, 2.0, 3], "b": None, "c": "text"})

    def test_rank_correlation(self):
        self.assertAlmostEqual(A.rank_correlation([1, 2, 3, 4], [10, 20, 30, 50]), 1.0)
        self.assertIsNone(A.rank_correlation([1, 1, 1], [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
