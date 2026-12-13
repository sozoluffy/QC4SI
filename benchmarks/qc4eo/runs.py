"""What the study scripts share when they run a model and save what it produced.

* ``timed`` and ``quantum_clock`` separate the seconds a model spends on circuit work from its
  classical seconds. A classical comparator's seconds are compared with the classical component of
  a quantum model, not with the cost of simulating it.
* ``rounded`` cuts the floats of a result before it is saved.
* ``rank_correlation`` is Spearman's rank correlation of two sequences.

Circuits are simulated exactly and QUBOs are solved by simulated annealing, so none of these
seconds measures hardware.
"""
from __future__ import annotations

import contextlib
import math
import time

import numpy as np
import torch

# ----------------------------------------------------------------------------
# Circuit seconds and classical seconds
# ----------------------------------------------------------------------------
_QSIM = ("zero_state", "basis_state", "product_state", "angle_state", "rx", "ry", "rz", "rzz", "rxx", "apply", "apply_all",
         "hadamard_all", "entangle", "probabilities", "expval_z", "expval_zz", "expval_x", "expval_y", "fidelity_kernel", "zz_feature_map")


class QuantumClock:
    """Seconds spent on work that a quantum device would do: circuit simulation and QUBO sampling."""

    def __init__(self):
        self.seconds, self.depth, self.pending = 0.0, 0, False

    def timed(self, function):
        def wrapper(*args, **kwargs):
            if self.depth:  # a call made from inside a timed call is already counted
                return function(*args, **kwargs)
            self.depth += 1
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - start
                self.depth -= 1
                self.pending = self.pending or torch.is_grad_enabled()

        return wrapper


@contextlib.contextmanager
def quantum_clock():
    """Time the simulator, the closed-form circuit, and the QUBO solver while the block runs.

    A backward pass that follows a circuit evaluation is counted too: on a device the gradient of
    a circuit is more circuit runs. For a hybrid model this puts the whole backward pass on the
    quantum side, so its classical component is understated, never overstated.
    """
    from qc4eo import anneal, circuits, closures, qsim

    clock, undo = QuantumClock(), []
    for owner, names in ((qsim, _QSIM), (anneal, ("solve_qubo",)), (circuits, ("readout_closed_form",)),
                         (closures, ("circuit_expectations",)), (closures.Circuit, ("probabilities",))):
        for name in names:
            undo.append((owner, name, getattr(owner, name)))
            setattr(owner, name, clock.timed(getattr(owner, name)))
    backward = torch.Tensor.backward

    def timed_backward(self, *args, **kwargs):
        if not clock.pending:
            return backward(self, *args, **kwargs)
        start = time.perf_counter()
        try:
            return backward(self, *args, **kwargs)
        finally:
            clock.seconds += time.perf_counter() - start
            clock.pending = False

    torch.Tensor.backward = timed_backward
    try:
        yield clock
    finally:
        torch.Tensor.backward = backward
        for owner, name, original in undo:
            setattr(owner, name, original)


def timed(function, *args):
    """``function(*args)``, its wall-clock seconds, and the part of them that was circuit work."""
    with quantum_clock() as clock:
        start = time.perf_counter()
        out = function(*args)
        total = time.perf_counter() - start
    return out, total, min(clock.seconds, total)


# ----------------------------------------------------------------------------
# A result before it is saved
# ----------------------------------------------------------------------------
def rounded(value, digits=6):
    """A result with every float cut to ``digits`` significant digits, so that the saved file stays small."""
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{digits}g}") if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def rank_correlation(a, b):
    """Spearman's rank correlation of two equally long sequences, or ``None`` when one of them is constant."""
    from scipy.stats import spearmanr

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)
