"""QUBO solvers standing in for a quantum annealer.

A QUBO asks for the binary vector x that minimizes ``x^T Q x``. The papers
reproduced here sent such problems to a D-Wave machine. This module solves
them with classical simulated annealing, so every result labelled "annealing"
in this repository is a numerical stand-in: it tests the problem formulation,
not the hardware.

To run on a real annealer, replace ``solve_qubo`` with a call to a D-Wave
sampler (``dimod.BinaryQuadraticModel.from_qubo`` accepts the same matrix).
"""
from __future__ import annotations

import itertools

import numpy as np


def energy(Q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``x^T Q x`` for one vector or a batch of vectors."""
    x = np.asarray(x, dtype=float)
    return np.einsum("...i,ij,...j->...", x, Q, x)


def _split(Q: np.ndarray):
    sym = (Q + Q.T) / 2.0
    linear = np.diag(sym).copy()
    coupling = sym - np.diag(linear)
    return linear, coupling


def solve_qubo(
    Q: np.ndarray,
    num_reads: int = 32,
    num_sweeps: int = 400,
    seed: int = 0,
    polish: bool = True,
    cooling: float = 2000.0,
):
    """Simulated annealing with single-bit flips, vectorized over ``num_reads`` runs.

    Returns ``(best_x, best_energy, samples, energies)`` with samples sorted by
    energy. With ``polish=True`` each read ends with greedy descent to a local
    minimum, the usual post-processing applied to annealer output.
    """
    Q = np.asarray(Q, dtype=float)
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    linear, coupling = _split(Q)
    x = rng.integers(0, 2, size=(num_reads, n)).astype(float)
    # field[r, i] is the energy change of setting bit i from 0 to 1 in read r.
    field = linear[None, :] + 2.0 * x @ coupling

    # Geometric schedule. It starts where the largest uphill move is accepted half
    # the time and ends ``cooling`` times colder, where a move costing 0.5% of that
    # is accepted about once in a thousand tries.
    largest = np.abs(linear) + 2.0 * np.abs(coupling).sum(1)
    hot = np.log(2.0) / max(largest.max(), 1e-12)
    betas = np.geomspace(hot, hot * cooling, num_sweeps)

    rows = np.arange(num_reads)
    current = energy(Q, x)
    best_x, best_e = x.copy(), current.copy()
    for beta in betas:
        for i in rng.permutation(n):
            delta = (1.0 - 2.0 * x[:, i]) * field[:, i]
            accept = (delta <= 0) | (rng.random(num_reads) < np.exp(-beta * np.clip(delta, 0, None)))
            if not accept.any():
                continue
            change = np.where(accept, 1.0 - 2.0 * x[:, i], 0.0)
            x[rows, i] += change
            current += np.where(accept, delta, 0.0)
            field += 2.0 * change[:, None] * coupling[i][None, :]
        improved = current < best_e
        best_x[improved], best_e[improved] = x[improved], current[improved]

    # Continue from the best state each read visited, not from where it happened to stop.
    x = best_x
    field = linear[None, :] + 2.0 * x @ coupling
    if polish:
        for _ in range(4 * n):
            delta = (1.0 - 2.0 * x) * field
            best = delta.argmin(1)
            gain = delta[rows, best]
            improve = gain < -1e-12
            if not improve.any():
                break
            change = np.where(improve, 1.0 - 2.0 * x[rows, best], 0.0)
            x[rows, best] += change
            field += 2.0 * change[:, None] * coupling[best]

    energies = energy(Q, x)
    order = np.argsort(energies)
    samples = x[order].astype(int)
    return samples[0], float(energies[order[0]]), samples, energies[order]


def brute_force(Q: np.ndarray):
    """Exact minimum by enumeration. For tests and for problems of up to ~20 bits."""
    n = Q.shape[0]
    if n > 22:
        raise ValueError("brute force is limited to 22 variables")
    states = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
    energies = energy(Q, states)
    best = energies.argmin()
    return states[best].astype(int), float(energies[best])
