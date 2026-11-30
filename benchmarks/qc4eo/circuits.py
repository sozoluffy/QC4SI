"""The readout-qubit classifier of Farhi & Neven (2018), used on satellite images by
Otgonbaatar & Datcu (2022), in two equivalent forms.

The circuit has one data qubit per input bit and one readout qubit. Data qubits
are prepared in the bit string; the readout qubit in |->. A layer of XX
rotations and a layer of ZZ rotations couple every data qubit to the readout
qubit, and the prediction is <X> of the readout qubit.

``readout_statevector`` simulates the circuit gate by gate. ``readout_closed_form``
evaluates the same expectation value as a product over data qubits:

    <X_readout> = -Re prod_i [cos(beta_i) + i (1 - 2 x_i) sin(beta_i) cos(alpha_i)]

It follows because the readout qubit starts in an eigenstate of X, so the XX layer
only rotates each data qubit on its own, and the ZZ layer then imprints a phase
that depends on a sum over data qubits. The two functions agree to rounding
(see ``tests/test_core.py``); the closed form makes 17-qubit training instant and
also shows that this one-layer circuit is easy to simulate classically.
"""
from __future__ import annotations

import torch

from . import qsim


def readout_statevector(bits: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """<X> of the readout qubit by full simulation. ``bits`` is ``(batch, n)``; angles are ``(n,)``."""
    batch, n = bits.shape
    start = torch.cat([bits.long(), torch.ones(batch, 1, dtype=torch.long)], 1)  # X on the readout qubit
    state = qsim.apply(qsim.basis_state(start), qsim.H, n)
    for i in range(n):
        state = qsim.apply(state, qsim.rxx(alpha[i]), [i, n])
    for i in range(n):
        state = qsim.apply(state, qsim.rzz(beta[i]), [i, n])
    return qsim.expval_z(qsim.apply(state, qsim.H, n))[:, n]


def readout_closed_form(bits: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """The same expectation value in closed form. Angles may carry leading dimensions, e.g. ``(classes, n)``."""
    z = (1.0 - 2.0 * bits.float()).reshape(bits.shape[0], *([1] * (alpha.dim() - 1)), bits.shape[1]) * torch.cos(alpha)
    factor = torch.complex(torch.cos(beta).expand_as(z), torch.sin(beta) * z)
    return -torch.prod(factor, dim=-1).real
