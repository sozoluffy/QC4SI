"""The helpers of ``qc4eo/runs.py``, on cases with a known answer: the clock that separates circuit
seconds from classical seconds, the rounding of a result, and the rank correlation.

Run with:  python benchmarks/tests/test_runs.py
"""
import pathlib
import sys
import time
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qc4eo import anneal, qsim  # noqa: E402
from qc4eo import runs  # noqa: E402


class ClockTests(unittest.TestCase):
    def test_circuit_work_is_counted_and_classical_work_is_not(self):
        def work():
            time.sleep(0.05)  # classical
            state = qsim.zz_feature_map(torch.rand(64, 6), 2, True)
            return qsim.fidelity_kernel(state, state)

        _, total, quantum = runs.timed(work)
        self.assertGreater(quantum, 0.0)
        self.assertLessEqual(quantum, total - 0.045)

    def test_nested_calls_are_counted_once(self):
        with runs.quantum_clock() as clock:
            start = time.perf_counter()
            qsim.expval_x(qsim.hadamard_all(qsim.zero_state(8, 5)))  # expval_x calls hadamard_all, which calls apply
            elapsed = time.perf_counter() - start
        self.assertLessEqual(clock.seconds, elapsed)

    def test_the_patches_are_removed(self):
        before = (qsim.apply, qsim.fidelity_kernel, anneal.solve_qubo, torch.Tensor.backward)
        with runs.quantum_clock():
            self.assertIsNot(qsim.apply, before[0])
        self.assertEqual((qsim.apply, qsim.fidelity_kernel, anneal.solve_qubo, torch.Tensor.backward), before)

    def test_a_backward_pass_counts_only_after_a_circuit(self):
        weight = torch.nn.Parameter(torch.rand(4))
        with runs.quantum_clock() as clock:
            (weight**2).sum().backward()
            self.assertEqual(clock.seconds, 0.0)  # a classical network: nothing to count
            qsim.expval_z(qsim.apply_all(qsim.zero_state(1, 4), qsim.ry(weight))).sum().backward()
            forward_and_backward = clock.seconds
            self.assertFalse(clock.pending)
        self.assertGreater(forward_and_backward, 0.0)

    def test_the_qubo_solver_is_on_the_quantum_side(self):
        q = np.random.default_rng(3).normal(size=(12, 12))
        _, total, quantum = runs.timed(lambda: anneal.solve_qubo(q + q.T, num_reads=4, num_sweeps=50, seed=0))
        self.assertGreater(quantum, 0.5 * total)


class ResultTests(unittest.TestCase):
    def test_rounding_keeps_structure_and_drops_digits(self):
        out = runs.rounded({"a": [1.23456789, np.float64(2.0), np.int64(3)], "b": float("nan"), "c": "text"})
        self.assertEqual(out, {"a": [1.23457, 2.0, 3], "b": None, "c": "text"})

    def test_rank_correlation(self):
        self.assertAlmostEqual(runs.rank_correlation([1, 2, 3, 4], [10, 20, 30, 50]), 1.0)
        self.assertIsNone(runs.rank_correlation([1, 1, 1], [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
