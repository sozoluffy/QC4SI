"""Checks of the simulator and the QUBO solver against results known in closed form.

Run with:  python benchmarks/tests/test_core.py
"""
import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import anneal, circuits, qsim  # noqa: E402


def test_bell_state():
    state = qsim.apply(qsim.apply(qsim.zero_state(1, 2), qsim.H, 0), qsim.CNOT, [0, 1])
    expected = torch.tensor([[1, 0, 0, 1]], dtype=qsim.CDTYPE) / math.sqrt(2)
    assert torch.allclose(state, expected, atol=1e-6)
    assert torch.allclose(qsim.expval_zz(state, [(0, 1)]), torch.ones(1, 1), atol=1e-6)
    assert torch.allclose(qsim.expval_z(state), torch.zeros(1, 2), atol=1e-6)


def test_rotations_match_closed_form():
    theta = torch.tensor([0.3, 1.1, 2.5])
    state = qsim.apply(qsim.zero_state(3, 1), qsim.ry(theta), 0)
    assert torch.allclose(qsim.expval_z(state)[:, 0], torch.cos(theta), atol=1e-6)
    assert torch.allclose(qsim.expval_x(state)[:, 0], torch.sin(theta), atol=1e-6)
    state = qsim.apply(qsim.zero_state(3, 1), qsim.rx(theta), 0)
    assert torch.allclose(qsim.expval_y(state)[:, 0], -torch.sin(theta), atol=1e-6)
    assert torch.allclose(qsim.angle_state(theta[:, None]), qsim.apply(qsim.zero_state(3, 1), qsim.ry(theta), 0), atol=1e-6)


def test_wire_order_and_basis_states():
    bits = torch.tensor([[1, 0, 0], [0, 1, 1]])
    state = qsim.basis_state(bits)
    assert state[0, 4] == 1 and state[1, 3] == 1
    assert torch.allclose(qsim.expval_z(state), 1.0 - 2.0 * bits.float())
    flipped = qsim.apply(state, qsim.X, 2)
    assert flipped[0, 5] == 1 and flipped[1, 2] == 1
    # CNOT with control on wire 2 and target on wire 0.
    out = qsim.apply(qsim.basis_state(torch.tensor([[0, 0, 1]])), qsim.CNOT, [2, 0])
    assert out[0, 5] == 1


def test_two_qubit_rotations_match_decompositions():
    torch.manual_seed(0)
    state = torch.randn(4, 8, dtype=qsim.CDTYPE)
    state = state / state.norm(dim=1, keepdim=True)
    theta = torch.tensor([0.2, 0.9, 1.7, 2.6])
    # RZZ = CNOT · RZ(target) · CNOT
    direct = qsim.apply(state, qsim.rzz(theta), [0, 2])
    built = qsim.apply(qsim.apply(qsim.apply(state, qsim.CNOT, [0, 2]), qsim.rz(theta), 2), qsim.CNOT, [0, 2])
    assert torch.allclose(direct, built, atol=1e-5)
    # RXX = (H⊗H) · RZZ · (H⊗H)
    direct = qsim.apply(state, qsim.rxx(theta), [1, 2])
    built = qsim.apply(qsim.apply(state, qsim.H, 1), qsim.H, 2)
    built = qsim.apply(built, qsim.rzz(theta), [1, 2])
    built = qsim.apply(qsim.apply(built, qsim.H, 1), qsim.H, 2)
    assert torch.allclose(direct, built, atol=1e-5)
    assert torch.allclose(direct.norm(dim=1), torch.ones(4), atol=1e-5)


def test_autograd_matches_parameter_shift():
    torch.manual_seed(1)
    theta = torch.rand(6, requires_grad=True)

    def circuit(params):
        state = qsim.zero_state(1, 3)
        for wire in range(3):
            state = qsim.apply(state, qsim.ry(params[wire]), wire)
        state = qsim.entangle(state, "ring")
        for wire in range(3):
            state = qsim.apply(state, qsim.rx(params[3 + wire]), wire)
        return qsim.expval_z(state)[0, 0]

    (grad,) = torch.autograd.grad(circuit(theta), theta)
    shift = torch.zeros(6)
    for k in range(6):
        e = torch.zeros(6)
        e[k] = math.pi / 2
        shift[k] = 0.5 * (circuit(theta.detach() + e) - circuit(theta.detach() - e))
    assert torch.allclose(grad, shift, atol=1e-5)


def test_feature_map_kernel():
    torch.manual_seed(2)
    x = torch.rand(5, 4) * math.pi
    for entangling in (True, False):
        states = qsim.zz_feature_map(x, reps=2, entangling=entangling)
        assert torch.allclose(states.norm(dim=1), torch.ones(5), atol=1e-5)
        kernel = qsim.fidelity_kernel(states, states)
        assert torch.allclose(kernel.diag(), torch.ones(5), atol=1e-5)
        assert torch.allclose(kernel, kernel.T, atol=1e-6)
        assert np.linalg.eigvalsh(kernel.double().numpy()).min() > -1e-6
    # Without the two-qubit term the map factorizes, so the kernel is a product over qubits.
    states = qsim.zz_feature_map(x, reps=1, entangling=False)
    product = torch.ones(5, 5)
    for q in range(4):
        product = product * torch.cos((x[:, None, q] - x[None, :, q]))**2
    assert torch.allclose(qsim.fidelity_kernel(states, states), product, atol=1e-5)


def test_readout_circuit_closed_form_matches_simulation():
    torch.manual_seed(5)
    for n in (3, 6, 16):  # 16 data qubits + readout = the 17-qubit circuit used on EuroSAT
        bits = torch.randint(0, 2, (4, n))
        alpha, beta = torch.rand(n) * 2 * math.pi, torch.rand(n) * 2 * math.pi
        simulated = circuits.readout_statevector(bits, alpha, beta)
        closed = circuits.readout_closed_form(bits, alpha, beta)
        assert torch.allclose(simulated, closed, atol=2e-4), (n, simulated, closed)
    # Batched over classes: angles of shape (classes, n).
    alpha, beta = torch.rand(5, 6), torch.rand(5, 6)
    bits = torch.randint(0, 2, (7, 6))
    stacked = torch.stack([circuits.readout_closed_form(bits, alpha[c], beta[c]) for c in range(5)], 1)
    assert torch.allclose(circuits.readout_closed_form(bits, alpha, beta), stacked, atol=1e-6)


def test_double_precision_states():
    state = qsim.apply(qsim.zero_state(1, 2).to(torch.complex128), qsim.ry(torch.tensor(0.7)), 1)
    assert state.dtype == torch.complex128
    assert torch.allclose(qsim.expval_z(state)[0, 1], torch.cos(torch.tensor(0.7, dtype=torch.float64)), atol=1e-7)
    assert qsim.expval_zz(state, [(0, 1)]).dtype == torch.float64


def test_annealer_finds_exact_minimum():
    rng = np.random.default_rng(3)
    hits = 0
    for trial in range(10):
        Q = rng.normal(size=(14, 14))
        _, exact = anneal.brute_force(Q)
        x, found, samples, energies = anneal.solve_qubo(Q, num_reads=32, num_sweeps=200, seed=trial)
        assert abs(anneal.energy(Q, x) - found) < 1e-9
        assert found >= exact - 1e-9
        assert np.all(np.diff(energies) >= -1e-12)
        hits += abs(found - exact) < 1e-9
    assert hits == 10, f"simulated annealing reached the optimum in only {hits}/10 trials"


def test_annealer_on_structured_problem():
    # Choose exactly 3 of 12 items with the largest values: penalty form of a cardinality constraint.
    values = np.array([5, 1, 9, 3, 7, 2, 8, 4, 6, 0.5, 0.2, 0.1])
    penalty = 20.0
    Q = -np.diag(values) + penalty * (np.ones((12, 12)) - 2 * 3 * np.eye(12))
    x, _, _, _ = anneal.solve_qubo(Q, num_reads=16, num_sweeps=200, seed=0)
    assert x.sum() == 3 and set(np.flatnonzero(x)) == {2, 6, 4}


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print(f"{len(tests)} tests passed")
