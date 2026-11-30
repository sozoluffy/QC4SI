"""Batched state-vector simulator in PyTorch.

A state is a complex tensor of shape ``(batch, 2**n)``. Wire 0 is the most
significant bit of the basis-state index. Every operation is differentiable,
so circuits are trained with ordinary autograd; no parameter-shift rule is
needed in simulation.

The simulator runs on the CPU: complex tensors are not fully supported on
Apple's MPS backend.
"""
from __future__ import annotations

import math

import torch

CDTYPE = torch.complex64


def num_qubits(state: torch.Tensor) -> int:
    return state.shape[-1].bit_length() - 1


# ----------------------------------------------------------------------------
# States
# ----------------------------------------------------------------------------
def zero_state(batch: int, n: int) -> torch.Tensor:
    state = torch.zeros(batch, 2**n, dtype=CDTYPE)
    state[:, 0] = 1
    return state


def basis_state(bits: torch.Tensor) -> torch.Tensor:
    """Computational basis states from a ``(batch, n)`` tensor of 0/1."""
    batch, n = bits.shape
    weights = 2 ** torch.arange(n - 1, -1, -1)
    index = (bits.long() * weights).sum(1)
    state = torch.zeros(batch, 2**n, dtype=CDTYPE)
    state[torch.arange(batch), index] = 1
    return state


def product_state(qubits: torch.Tensor) -> torch.Tensor:
    """Tensor product of single-qubit states given as ``(batch, n, 2)``."""
    state = qubits[:, 0]
    for i in range(1, qubits.shape[1]):
        state = (state[:, :, None] * qubits[:, i][:, None, :]).reshape(state.shape[0], -1)
    return state.to(CDTYPE)


def angle_state(x: torch.Tensor) -> torch.Tensor:
    """RY(x_i)|0> on every qubit: the standard angle encoding."""
    return product_state(torch.stack([torch.cos(x / 2), torch.sin(x / 2)], -1))


# ----------------------------------------------------------------------------
# Gates. Angles may be scalars or ``(batch,)`` tensors; a batched angle gives a
# ``(batch, d, d)`` gate that is applied sample by sample.
# ----------------------------------------------------------------------------
def _stack(rows):
    return torch.stack([torch.stack(row, -1) for row in rows], -2)


def rx(theta):
    theta = torch.as_tensor(theta)
    c, s = torch.cos(theta / 2).to(CDTYPE), torch.sin(theta / 2).to(CDTYPE)
    return _stack([[c, -1j * s], [-1j * s, c]])


def ry(theta):
    theta = torch.as_tensor(theta)
    c, s = torch.cos(theta / 2).to(CDTYPE), torch.sin(theta / 2).to(CDTYPE)
    return _stack([[c, -s], [s, c]])


def rz(theta):
    theta = torch.as_tensor(theta).to(CDTYPE)
    zero = torch.zeros_like(theta)
    return _stack([[torch.exp(-0.5j * theta), zero], [zero, torch.exp(0.5j * theta)]])


def rzz(theta):
    """exp(-i theta/2 Z⊗Z)."""
    theta = torch.as_tensor(theta).to(CDTYPE)
    a, b = torch.exp(-0.5j * theta), torch.exp(0.5j * theta)
    return torch.diag_embed(torch.stack([a, b, b, a], -1))


def rxx(theta):
    """exp(-i theta/2 X⊗X)."""
    theta = torch.as_tensor(theta)
    c, s = torch.cos(theta / 2).to(CDTYPE), -1j * torch.sin(theta / 2).to(CDTYPE)
    o = torch.zeros_like(c)
    return _stack([[c, o, o, s], [o, c, s, o], [o, s, c, o], [s, o, o, c]])


H = torch.tensor([[1, 1], [1, -1]], dtype=CDTYPE) / math.sqrt(2)
X = torch.tensor([[0, 1], [1, 0]], dtype=CDTYPE)
Z = torch.tensor([[1, 0], [0, -1]], dtype=CDTYPE)
SDG = torch.tensor([[1, 0], [0, -1j]], dtype=CDTYPE)
CNOT = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=CDTYPE)
CZ = torch.diag(torch.tensor([1, 1, 1, -1], dtype=CDTYPE))


def apply(state: torch.Tensor, gate: torch.Tensor, wires) -> torch.Tensor:
    """Apply a ``2**k``-dimensional gate to the listed wires.

    ``wires[0]`` is the most significant qubit of the gate's index.
    """
    wires = [wires] if isinstance(wires, int) else list(wires)
    batch, dim = state.shape
    n, k = num_qubits(state), len(wires)
    src, dst = [w + 1 for w in wires], list(range(1, k + 1))
    psi = state.reshape([batch] + [2] * n).movedim(src, dst)
    shape = psi.shape
    psi = psi.reshape(batch, 2**k, -1)
    gate = gate.to(psi.dtype)
    psi = gate @ psi if gate.dim() == 2 else torch.bmm(gate, psi)
    return psi.reshape(shape).movedim(dst, src).reshape(batch, dim)


def apply_all(state: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Apply one single-qubit gate per wire. ``gates`` is ``(n, 2, 2)`` or ``(batch, n, 2, 2)``."""
    for wire in range(num_qubits(state)):
        state = apply(state, gates[..., wire, :, :], wire)
    return state


def hadamard_all(state: torch.Tensor) -> torch.Tensor:
    for wire in range(num_qubits(state)):
        state = apply(state, H, wire)
    return state


def entangle(state: torch.Tensor, pattern: str = "ring", gate: torch.Tensor = CNOT) -> torch.Tensor:
    """A layer of two-qubit gates on neighbouring wires ('chain') plus the wrap-around ('ring')."""
    n = num_qubits(state)
    for wire in range(n - 1):
        state = apply(state, gate, [wire, wire + 1])
    if pattern == "ring" and n > 2:
        state = apply(state, gate, [n - 1, 0])
    return state


# ----------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------
def probabilities(state: torch.Tensor) -> torch.Tensor:
    return state.real**2 + state.imag**2


def z_signs(n: int) -> torch.Tensor:
    """``(2**n, n)`` table of Z eigenvalues: +1 where the bit is 0, -1 where it is 1."""
    index = torch.arange(2**n)[:, None]
    shifts = torch.arange(n - 1, -1, -1)[None, :]
    return 1.0 - 2.0 * ((index >> shifts) & 1).float()


def expval_z(state: torch.Tensor) -> torch.Tensor:
    """<Z> on every wire, shape ``(batch, n)``."""
    p = probabilities(state)
    return p @ z_signs(num_qubits(state)).to(p.dtype)


def expval_zz(state: torch.Tensor, pairs) -> torch.Tensor:
    """<Z_i Z_j> for each listed pair, shape ``(batch, len(pairs))``."""
    signs = z_signs(num_qubits(state))
    table = torch.stack([signs[:, i] * signs[:, j] for i, j in pairs], 1)
    p = probabilities(state)
    return p @ table.to(p.dtype)


def expval_x(state: torch.Tensor) -> torch.Tensor:
    return expval_z(hadamard_all(state))


def expval_y(state: torch.Tensor) -> torch.Tensor:
    for wire in range(num_qubits(state)):
        state = apply(state, SDG, wire)
    return expval_z(hadamard_all(state))


def fidelity_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """|<a_i|b_j>|^2 for every pair of states."""
    overlap = a @ b.conj().T
    return overlap.real**2 + overlap.imag**2


# ----------------------------------------------------------------------------
# Data-encoding circuits
# ----------------------------------------------------------------------------
def zz_feature_map(x: torch.Tensor, reps: int = 2, entangling: bool = True) -> torch.Tensor:
    """The feature map of Havlíček et al. (2019).

    Each repetition applies H on every qubit followed by the diagonal unitary
    exp(i [sum_i x_i Z_i + sum_{i<j} (pi - x_i)(pi - x_j) Z_i Z_j]). With
    ``entangling=False`` the two-qubit term is dropped, which leaves a product
    state: the entanglement-free control used by Miroszewski et al. (2023).
    """
    batch, n = x.shape
    signs = z_signs(n)
    phase = x @ signs.T
    if entangling:
        for i in range(n):
            for j in range(i + 1, n):
                coupling = (math.pi - x[:, i]) * (math.pi - x[:, j])
                phase = phase + coupling[:, None] * (signs[:, i] * signs[:, j])[None, :]
    diagonal = torch.exp(1j * phase.to(CDTYPE))
    state = zero_state(batch, n)
    for _ in range(reps):
        state = hadamard_all(state) * diagonal
    return state
