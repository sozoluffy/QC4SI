"""Exact matrix-product-state simulation of a layered nearest-neighbour phase circuit on any number of qubits.

Each layer applies a Hadamard to every qubit and then the diagonal unitary

    exp(i s [sum_j x_j Z_j + beta sum_j x_j x_(j+1) Z_j Z_(j+1)]),

starting from |0...0>. One layer is the circuit of ``qc4eo/projected_kernel.py``, whose one-qubit
expectation values have a closed form. With two or more layers the Hadamards sit between the
diagonal blocks and no such formula is known.

The state is still a matrix product state. A layer of nearest-neighbour phase gates is a matrix
product operator of bond dimension 2 (exp(i t ZZ) = cos t + i sin t ZZ), so every layer doubles
the bond dimension and after L layers it is 2**L, exactly: nothing is truncated. The simulation is
therefore exact for hundreds of qubits, and its cost grows as 8**L per qubit. "No closed form" is
not "hard to simulate": a circuit of fixed depth on a chain is always cheap in this sense.

Wire j carries input x_j. Everything is batched over the rows of ``x`` and runs on the CPU.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

C128 = torch.complex128


def chain_state(x, scale, coupling, layers):
    """Site tensors of the state for every row of ``x``: a list of n tensors ``(batch, left, 2, right)``."""
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    batch, n = x.shape
    sigma = torch.tensor([1.0, -1.0], dtype=torch.float64)  # eigenvalue of Z on |0> and |1>
    hadamard = torch.tensor([[1, 1], [1, -1]], dtype=C128) / math.sqrt(2)
    phase = torch.exp(1j * scale * x[:, :, None] * sigma)  # (batch, n, 2): exp(i s x_j Z_j)
    angle = scale * coupling * x[:, :-1] * x[:, 1:]
    bond = torch.stack([torch.cos(angle).to(C128), 1j * torch.sin(angle)], -1)  # (batch, n - 1, 2): the cos and the i sin term
    power = torch.stack([torch.ones(2, dtype=torch.float64), sigma]).to(C128)  # Z**0 and Z**1 on the diagonal
    one = torch.ones(1, 2, dtype=C128)

    start = torch.zeros(batch, 1, 2, 1, dtype=C128)
    start[:, 0, 0, 0] = 1.0
    sites = [start.clone() for _ in range(n)]
    for _ in range(layers):
        updated = []
        for j, tensor in enumerate(sites):
            tensor = torch.einsum("ts,nasb->natb", hadamard, tensor)
            left = power if j > 0 else one  # the Z this qubit takes from the gate on its left
            right = power[None] * bond[:, j, :, None] if j < n - 1 else one[None].expand(batch, -1, -1)  # and from the gate on its right
            operator = left[None, :, None, :] * right[:, None, :, :] * phase[:, j, None, None, :]  # (batch, left bond, right bond, 2)
            tensor = torch.einsum("npqt,natb->naptbq", operator, tensor)
            updated.append(tensor.reshape(batch, tensor.shape[1] * tensor.shape[2], 2, tensor.shape[4] * tensor.shape[5]))
        sites = updated
    return sites


def _expectations(x, scale, coupling, layers):
    """<X>, <Y>, <Z> of every qubit for one batch, as a ``(batch, 3 n)`` tensor."""
    sites = chain_state(x, scale, coupling, layers)
    batch, n = sites[0].shape[0], len(sites)
    edge = torch.ones(batch, 1, 1, dtype=C128)
    lefts, rights = [], [None] * n
    environment = edge
    for tensor in sites:  # contract <psi|psi> from the left, keeping what lies to the left of each qubit
        lefts.append(environment)
        environment = torch.einsum("nasb,nac,ncsd->nbd", tensor.conj(), environment, tensor)
    environment = edge
    for j in range(n - 1, -1, -1):  # and from the right
        rights[j] = environment
        environment = torch.einsum("nasb,nbd,ncsd->nac", sites[j].conj(), environment, sites[j])
    ex, ey, ez = (torch.empty(batch, n, dtype=torch.float64) for _ in range(3))
    for j, tensor in enumerate(sites):
        # m[s, t] = <psi| (|s><t| on qubit j) |psi>
        m = torch.einsum("nasb,nac,nctd,nbd->nst", tensor.conj(), lefts[j], tensor, rights[j])
        ex[:, j], ey[:, j], ez[:, j] = 2 * m[:, 0, 1].real, 2 * m[:, 0, 1].imag, (m[:, 0, 0] - m[:, 1, 1]).real
    return torch.cat([ex, ey, ez], 1)


def chain_expectations(x, scale, coupling, layers, chunk=256, workers=1):
    """<X>, <Y>, and <Z> of every qubit, as ``(batch, 3 n)`` in that order, for the layered chain circuit.

    The rows are processed ``chunk`` at a time; with ``workers`` above 1 the chunks run in that many
    threads, which changes the speed and nothing else.
    """
    x = np.asarray(x, dtype=np.float64)
    pieces = [x[begin:begin + chunk] for begin in range(0, len(x), chunk)]
    run = lambda piece: _expectations(piece, scale, coupling, layers)
    if workers > 1 and len(pieces) > 1:
        with ThreadPoolExecutor(workers) as pool:
            out = list(pool.map(run, pieces))
    else:
        out = [run(piece) for piece in pieces]
    return torch.cat(out).numpy()


def bond_dimension(layers):
    """Bond dimension of the exact state after ``layers`` layers."""
    return 2 ** layers
