"""HHL on a discretized 1D Poisson problem, simulated gate by gate at state-vector level.

Reproduces the core numerical claim of
    Harrow, Hassidim, Lloyd (2009), "Quantum algorithm for linear systems of
    equations", Phys. Rev. Lett. 103, 150502:
the circuit (phase estimation, eigenvalue-controlled rotation, uncomputation,
post-selection) leaves the system register in a state proportional to A^-1 b,
with an error set by the resolution of the clock register relative to the
smallest eigenvalue, i.e. by the condition number.

Problem: -u''(x) = f(x) on (0, 1) with u(0) = u(1) = 0, second-order finite
differences on 8 and 16 interior points (3 and 4 system qubits).

What is and is not done at circuit level
    * Registers: clock (n_c qubits), one ancilla, system (log2 N qubits).
    * The controlled powers exp(i A t0 2^j / T) are dense matrices built from a
      classical eigendecomposition of A. A quantum computer would use
      Hamiltonian simulation instead; this shortcut is only valid in simulation.
    * |b> and the sine-weighted clock state of the paper are written into the
      state vector directly (state preparation is not decomposed into gates).
    * The eigenvalue-controlled rotation is applied as one uniformly controlled
      RY (exact angles), not as a reversible-arithmetic circuit.
    * The quantum Fourier transform is built from Hadamard, controlled-phase
      and swap gates and checked against the DFT matrix.

Run from the repository root:  .venv/bin/python benchmarks/climate/hhl_poisson.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import plotting, qsim  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

torch.set_num_threads(3)

from qc4eo.layout import Results  # noqa: E402
OUT = Results(pathlib.Path(__file__).resolve().parents[1] / "results" / "climate")
CD = torch.complex128  # qsim.apply keeps the dtype of the state it is given
H128 = torch.tensor([[1, 1], [1, -1]], dtype=CD) / math.sqrt(2)
SWAP = torch.tensor([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=CD)

# The largest eigenvalue is mapped to this fraction of the clock range, which
# leaves headroom so that phase-estimation leakage does not wrap around.
PHASE_FRACTION = 0.75
CLOCK_QUBITS = list(range(3, 13))
SHOWN_CLOCKS = {8: (4, 9), 16: (6, 11)}  # clock sizes drawn in the solution panels


# ----------------------------------------------------------------------------
# Problem
# ----------------------------------------------------------------------------
def poisson(n: int):
    """Finite-difference matrix of -d2/dx2 with Dirichlet ends, grid, and source."""
    h = 1.0 / (n + 1)
    x = np.arange(1, n + 1) * h
    A = (2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
    source = np.exp(-0.5 * ((x - 0.30) / 0.10) ** 2) - 0.7 * np.exp(-0.5 * ((x - 0.75) / 0.08) ** 2)
    return A, x, source


# ----------------------------------------------------------------------------
# Circuit pieces
# ----------------------------------------------------------------------------
def cphase(angle: float) -> torch.Tensor:
    return torch.diag(torch.tensor([1, 1, 1, np.exp(1j * angle)], dtype=CD))


def qft(state: torch.Tensor, wires, inverse: bool = False) -> torch.Tensor:
    """|t> -> 2^(-n/2) sum_k exp(+2 pi i t k / 2^n) |k> on ``wires`` (wires[0] most significant)."""
    n = len(wires)
    gates = []
    for i in range(n):
        gates.append((H128, [wires[i]]))
        for j in range(i + 1, n):
            gates.append((cphase(2 * math.pi / 2 ** (j - i + 1)), [wires[j], wires[i]]))
    for i in range(n // 2):
        gates.append((SWAP, [wires[i], wires[n - 1 - i]]))
    if inverse:
        gates = [(g.conj().T, w) for g, w in reversed(gates)]
    for gate, w in gates:
        state = qsim.apply(state, gate, w)
    return state


def filter_f(lam_scaled: np.ndarray, kappa: float) -> np.ndarray:
    """Amplitude of the 'well-conditioned' flag in HHL (their filter function f).

    ``lam_scaled`` is the eigenvalue estimate divided by the largest eigenvalue.
    f = 1/(2 kappa lambda) above 1/kappa, a smooth ramp between 1/(2 kappa) and
    1/kappa, and 0 below: estimates that are too small to be eigenvalues are
    discarded instead of being inverted.
    """
    hi, lo = 1.0 / kappa, 0.5 / kappa
    f = np.zeros_like(lam_scaled)
    well = lam_scaled >= hi
    f[well] = 1.0 / (2.0 * kappa * lam_scaled[well])
    ramp = (lam_scaled >= lo) & ~well
    f[ramp] = 0.5 * np.sin(0.5 * np.pi * (lam_scaled[ramp] - lo) / (hi - lo))
    return f


def hhl(A: np.ndarray, b: np.ndarray, n_clock: int, window: str = "sine", kappa: float | None = None) -> dict:
    """Run the HHL circuit and return the post-selected system register.

    ``window`` is the initial clock state: 'sine' is the state used in the paper
    (it suppresses the tails of phase estimation), 'uniform' is the textbook
    Hadamard layer.
    """
    dim = len(b)
    n_sys = int(round(math.log2(dim)))
    lam, vec = np.linalg.eigh(A)  # classical shortcut, used only to build exp(iAt)
    kappa = lam[-1] / lam[0] if kappa is None else kappa
    T = 2**n_clock
    t0 = 2 * np.pi * PHASE_FRACTION * T / lam[-1]  # total evolution time
    n = n_clock + 1 + n_sys
    clock, system = list(range(n_clock)), list(range(n_clock + 1, n))

    # --- state preparation: clock |0..0>, ancilla |0>, system |b> -------------
    b_hat = b / np.linalg.norm(b)
    clock0 = np.zeros(T)
    clock0[0] = 1.0
    if window == "sine":
        clock_init = math.sqrt(2.0 / T) * np.sin(np.pi * (np.arange(T) + 0.5) / T)
        state = torch.tensor(np.kron(np.kron(clock_init, [1.0, 0.0]), b_hat), dtype=CD)[None]
    else:
        clock_init = clock0
        state = torch.tensor(np.kron(np.kron(clock0, [1.0, 0.0]), b_hat), dtype=CD)[None]
        for w in clock:
            state = qsim.apply(state, H128, w)

    # --- phase estimation -----------------------------------------------------
    def controlled_evolution(state, sign):
        order = clock if sign > 0 else list(reversed(clock))
        for w in order:
            power = 2 ** (n_clock - 1 - w)
            U = (vec * np.exp(sign * 1j * lam * t0 / T * power)) @ vec.conj().T
            gate = np.eye(2 * dim, dtype=complex)
            gate[dim:, dim:] = U
            state = qsim.apply(state, torch.tensor(gate, dtype=CD), [w] + system)
        return state

    state = controlled_evolution(state, +1)
    state = qft(state, clock, inverse=True)

    # --- rotation of the ancilla controlled on the eigenvalue estimate --------
    # Clock value k stands for lambda = 2 pi k / t0. The clock wires are the most
    # significant ones, so each clock value is one row of a (T, 2N) array and the
    # uniformly controlled RY is a batched single-qubit gate on the ancilla.
    s = filter_f(np.arange(T) / (PHASE_FRACTION * T), kappa)
    c = np.sqrt(1.0 - s**2)
    rotation = torch.tensor(np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2), dtype=CD)
    state = qsim.apply(state.reshape(T, 2 * dim), rotation, 0).reshape(1, -1)

    # --- uncompute the clock ---------------------------------------------------
    state = qft(state, clock, inverse=False)
    state = controlled_evolution(state, -1)
    if window != "sine":
        for w in clock:
            state = qsim.apply(state, H128, w)

    # --- post-select the ancilla on |1> ----------------------------------------
    branch = state.reshape(T, 2, dim)[:, 1, :].numpy()  # (clock, system)
    p_success = float((np.abs(branch) ** 2).sum())
    rho = branch.T @ branch.conj() / p_success  # system state with the clock traced out
    on_clock = clock_init @ branch  # system amplitudes if the clock is found back in its initial state
    return {
        "p_success": p_success,
        "rho": rho,
        "amplitudes": on_clock / np.linalg.norm(on_clock),
        "clock_return_probability": float(np.linalg.norm(on_clock) ** 2 / p_success),
        "kappa": float(kappa),
        "t0": float(t0),
    }


def fidelity(rho: np.ndarray, x: np.ndarray) -> float:
    x_hat = x / np.linalg.norm(x)
    return float(np.real(x_hat.conj() @ rho @ x_hat))


def align(amplitudes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Remove the unobservable global phase by making <x|psi> real and positive."""
    overlap = np.vdot(x, amplitudes)
    return amplitudes * np.exp(-1j * np.angle(overlap))


# ----------------------------------------------------------------------------
# Checks against independent results
# ----------------------------------------------------------------------------
def self_checks() -> dict:
    # 1. The gate-level QFT equals the discrete Fourier transform matrix.
    n = 5
    T = 2**n
    out = qft(torch.eye(T, dtype=CD), list(range(n))).numpy()  # row t = QFT|t>
    k = np.arange(T)
    dft = np.exp(2j * np.pi * np.outer(k, k) / T) / math.sqrt(T)
    qft_error = float(np.abs(out - dft).max())
    back = qft(qft(torch.eye(T, dtype=CD), list(range(n))), list(range(n)), inverse=True).numpy()
    assert qft_error < 1e-12 and np.abs(back - np.eye(T)).max() < 1e-12, "QFT circuit is wrong"

    # 2. If every eigenvalue sits exactly on the clock grid, phase estimation is
    #    exact and HHL must return A^-1 b to rounding error (uniform clock state).
    rng = np.random.default_rng(1)
    n_clock, dim = 6, 8
    grid = np.array([6, 9, 13, 20, 27, 33, 41, 48])  # clock values of the eigenvalues
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    A = (q * (grid / (PHASE_FRACTION * 2**n_clock))) @ q.T
    b = rng.normal(size=dim)
    res = hhl(A, b, n_clock, window="uniform")
    exact_error = 1.0 - fidelity(res["rho"], np.linalg.solve(A, b))
    ideal_p = np.linalg.norm(np.linalg.solve(A / grid.max() * (PHASE_FRACTION * 2**n_clock), b)) ** 2
    ideal_p /= 4 * res["kappa"] ** 2 * np.linalg.norm(b) ** 2
    assert abs(exact_error) < 1e-10, f"HHL is not exact on grid eigenvalues: {exact_error}"
    assert abs(res["p_success"] - ideal_p) < 1e-10, "success probability differs from |A^-1 b|^2 / (2 kappa)^2"
    assert abs(res["clock_return_probability"] - 1.0) < 1e-10
    return {"qft_max_abs_error_vs_dft": qft_error, "infidelity_on_grid_eigenvalues": abs(exact_error)}


# ----------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    plotting.setup()
    checks = self_checks()

    metrics = {"self_checks": checks, "phase_fraction": PHASE_FRACTION}
    profiles, curves = {}, {}
    for dim in (8, 16):
        A, x_grid, source = poisson(dim)
        x_classical = np.linalg.solve(A, source)
        lam = np.linalg.eigvalsh(A)
        kappa = lam[-1] / lam[0]
        ideal_p = np.linalg.norm(np.linalg.solve(A / lam[-1], source)) ** 2 / (4 * kappa**2 * np.linalg.norm(source) ** 2)

        curves[dim] = {}
        per_clock = {}
        for window in ("sine", "uniform"):
            errors = []
            for n_clock in CLOCK_QUBITS:
                res = hhl(A, source, n_clock, window)
                errors.append(1.0 - fidelity(res["rho"], x_classical))
                if window == "sine":
                    per_clock[n_clock] = res
            curves[dim][window] = errors

        shown = {}
        for n_clock in SHOWN_CLOCKS[dim]:
            res = per_clock[n_clock]
            amp = align(res["amplitudes"], x_classical / np.linalg.norm(x_classical))
            shown[n_clock] = amp
        profiles[dim] = (x_grid, x_classical / np.linalg.norm(x_classical), shown)

        best = per_clock[CLOCK_QUBITS[-1]]
        # The norm of the solution is recoverable from the success probability.
        norm_estimate = math.sqrt(best["p_success"]) * 2 * kappa / lam[-1] * np.linalg.norm(source)
        metrics[f"n{dim}"] = {
            "unknowns": dim,
            "system_qubits": int(math.log2(dim)),
            "condition_number": float(kappa),
            "clock_qubits": CLOCK_QUBITS,
            "infidelity_sine_clock": [float(e) for e in curves[dim]["sine"]],
            "infidelity_uniform_clock": [float(e) for e in curves[dim]["uniform"]],
            "clock_qubits_for_infidelity_below_1e-2": next(
                (n for n, e in zip(CLOCK_QUBITS, curves[dim]["sine"]) if e < 1e-2), None
            ),
            "clock_qubits_for_infidelity_below_1e-3": next(
                (n for n, e in zip(CLOCK_QUBITS, curves[dim]["sine"]) if e < 1e-3), None
            ),
            "success_probability_at_max_clock": best["p_success"],
            "success_probability_ideal": float(ideal_p),
            "clock_return_probability_at_max_clock": best["clock_return_probability"],
            "solution_norm_relative_error_from_success_probability": float(
                abs(norm_estimate - np.linalg.norm(x_classical)) / np.linalg.norm(x_classical)
            ),
            "max_imaginary_part_of_aligned_amplitudes": float(
                max(np.abs(a.imag).max() for a in shown.values())
            ),
            "total_qubits_at_max_clock": CLOCK_QUBITS[-1] + 1 + int(math.log2(dim)),
        }
        # Independent check: with enough clock qubits the circuit agrees with numpy.linalg.solve.
        assert curves[dim]["sine"][-1] < 1e-3, "HHL does not converge to the classical solution"

    # ------------------------------------------------------------------ figure
    # Colour identifies the problem size in every panel; filled markers are the paper's
    # sine clock state (or the larger clock register), hollow markers the alternative.
    colour_of = {8: plotting.SERIES[0], 16: plotting.SERIES[1]}
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, dim in zip(axes[:2], (8, 16)):
        x_grid, x_hat, shown = profiles[dim]
        ax.plot(x_grid, x_hat, "-", color=plotting.NEUTRAL, linewidth=5, alpha=0.6, label="Classical solve (numpy)")
        (low, amp_low), (high, amp_high) = shown.items()
        ax.plot(x_grid, amp_low.real, "o:", color=colour_of[dim], markerfacecolor=plotting.SURFACE, linewidth=1.2,
                label=f"HHL, {low} clock qubits")
        ax.plot(x_grid, amp_high.real, "o", color=colour_of[dim], label=f"HHL, {high} clock qubits")
        ax.axhline(0, color=plotting.GRID, linewidth=1)
        kappa = metrics[f"n{dim}"]["condition_number"]
        ax.set_title(f"Poisson solution, {dim} unknowns (cond. {kappa:.0f})")
        ax.set_xlabel("Position x (domain length = 1)")
        ax.set_ylabel("Solution amplitude (unit-norm vector)")
        ax.set_xlim(0, 1)
        ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[2]
    for dim in (8, 16):
        for window, line in (("sine", "-"), ("uniform", "--")):
            name = "sine clock state (as in the paper)" if window == "sine" else "uniform clock state"
            ax.semilogy(CLOCK_QUBITS, curves[dim][window], line, marker="o", color=colour_of[dim],
                        markerfacecolor=colour_of[dim] if window == "sine" else plotting.SURFACE,
                        label=f"{dim} unknowns, {name}")
    ax.set_title("Error falls as the clock register grows")
    ax.set_xlabel("Clock qubits used for phase estimation")
    ax.set_ylabel("1 - fidelity with the classical solution")
    ax.set_xticks(CLOCK_QUBITS)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    plotting.save(fig, OUT / "hhl_poisson.png")

    result = {
        "paper": [
            "Harrow, Hassidim, Lloyd (2009). Quantum algorithm for linear systems of equations. Phys. Rev. Lett. 103, 150502.",
            "Aaronson (2015). Read the fine print. Nature Physics 11, 291-293.",
        ],
        "what_is_simulated": (
            "The full HHL circuit (clock register with quantum phase estimation, eigenvalue-controlled ancilla rotation, "
            "uncomputation, post-selection) is simulated as an exact state vector for a finite-difference 1D Poisson problem "
            "with 8 and 16 unknowns; exp(iAt) is built from a classical eigendecomposition and |b> is written into the "
            "register directly, both of which are simulation shortcuts, and there is no noise or sampling. "
            "Caveats (Aaronson 2015): the output is a quantum state proportional to the solution, not a readable vector; "
            "the right-hand side must be loaded as a quantum state; and the cost grows with the condition number, which "
            "for this problem grows as the square of the number of grid points, so nothing here indicates a speed-up."
        ),
        "metrics": metrics,
        "runtime_seconds": round(time.time() - start, 2),
    }
    (OUT / "hhl_poisson.json").write_text(json.dumps(result, indent=2))

    for dim in (8, 16):
        m = metrics[f"n{dim}"]
        print(f"N={dim}: kappa={m['condition_number']:.1f}  p_success={m['success_probability_at_max_clock']:.4f} "
              f"(ideal {m['success_probability_ideal']:.4f})")
        print("   clock qubits      ", CLOCK_QUBITS)
        print("   1-F sine clock    ", " ".join(f"{e:.1e}" for e in m["infidelity_sine_clock"]))
        print("   1-F uniform clock ", " ".join(f"{e:.1e}" for e in m["infidelity_uniform_clock"]))
    print(f"runtime {result['runtime_seconds']} s")


if __name__ == "__main__":
    main()
