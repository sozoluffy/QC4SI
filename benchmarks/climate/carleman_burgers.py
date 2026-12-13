"""Carleman linearization of the forced viscous Burgers equation.

Reproduces the core numerical claim of
    Liu, Kolden, Krovi, Loureiro, Trivisa, Childs (2021), "Efficient quantum
    algorithm for dissipative nonlinear differential equations", PNAS 118,
    e2026805118:
a quadratic ODE  du/dt = F2 (u⊗u) + F1 u + F0(t)  can be replaced by a linear
ODE on the lifted vector (u, u⊗u, ..., u^{⊗N}), and the truncation error decays
with the order N when the nonlinearity and forcing are weak relative to the
dissipation. The paper measures this with

    R = ( ||u_in|| ||F2|| + ||F0|| / ||u_in|| ) / |Re(lambda_1)|,

where lambda_1 is the eigenvalue of F1 closest to zero, and proves convergence
(and an efficient quantum algorithm) for R < 1.

Nothing here is simulated at circuit level. The script builds the truncated
Carleman matrix, which is the linear system a quantum linear-differential-
equation solver would be handed, and integrates it with a classical adaptive
Runge-Kutta method. The comparison is with direct integration of the nonlinear
ODE on the same 16-point grid.

Run from the repository root:  .venv/bin/python benchmarks/climate/carleman_burgers.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import plotting  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from qc4eo.layout import Results  # noqa: E402
OUT = Results(pathlib.Path(__file__).resolve().parents[1] / "results" / "climate")

N_GRID = 16  # interior grid points, as in the paper's example
LENGTH = 1.0
T_END = 3.0
ORDERS = [1, 2, 3, 4]
SAMPLE_TIMES = np.linspace(0.0, T_END, 121)
PROFILE_TIME = 0.5
# Tolerances of the adaptive Runge-Kutta integrator. They are tight because the order-4 error of
# the weak case is about 1e-11 of the solution; the absolute tolerance is scaled by the amplitude U0.
RTOL = 3e-14
ATOL_PER_UNIT_AMPLITUDE = 1e-17

# Each case differs from the paper's example (U0 = 1, nu = 0.05) in one parameter.
CASES = [
    {"key": "weak", "label": "amplitude scaled down 200x", "U0": 0.005, "nu": 0.05},
    {"key": "paper", "label": "parameters of the paper's example", "U0": 1.0, "nu": 0.05},
    {"key": "low_viscosity", "label": "viscosity 5x lower", "U0": 1.0, "nu": 0.01},
]


# ----------------------------------------------------------------------------
# Discretization:  du/dt = F2 (u⊗u) + F1 u + f0 cos(2 pi t)
# ----------------------------------------------------------------------------
def burgers_operators(n: int, nu: float):
    """Finite-difference operators of u_t + u u_x = nu u_xx on n interior points, u = 0 at both ends.

    The advection term uses the skew-symmetric (energy-conserving) central form
    u u_x = (1/3) [ u D u + D (u^2) ],  so the nonlinear ODE stays bounded at any
    viscosity. F2 is stored symmetrized over the two factors of u⊗u.
    """
    h = LENGTH / (n + 1)
    x = -LENGTH / 2 + h * np.arange(1, n + 1)
    F1 = (nu / h**2) * sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n), format="csr")
    F2 = sp.lil_matrix((n, n * n))

    def add(row, a, b, value):
        if 0 <= a < n and 0 <= b < n:
            F2[row, a * n + b] += value / 2
            F2[row, b * n + a] += value / 2

    for i in range(n):
        add(i, i, i + 1, -1 / (6 * h))
        add(i, i, i - 1, +1 / (6 * h))
        add(i, i + 1, i + 1, -1 / (6 * h))
        add(i, i - 1, i - 1, +1 / (6 * h))
    return x, F1, F2.tocsr()


def initial_condition(x, U0):
    return -U0 * np.sin(2 * np.pi * x / LENGTH)


def forcing_profile(x, U0):
    return U0 * np.exp(-((x - LENGTH / 4) ** 2) / (2 * (LENGTH / 32) ** 2))


def forcing_time(t):
    return math.cos(2 * math.pi * t)


# ----------------------------------------------------------------------------
# Carleman matrix
# ----------------------------------------------------------------------------
def kron_sum(F, n: int, j: int):
    """sum_k  I^{⊗k} ⊗ F ⊗ I^{⊗(j-1-k)}  for an operator F acting on one factor."""
    total = None
    for k in range(j):
        term = sp.kron(sp.kron(sp.identity(n**k, format="csr"), F, format="csr"),
                       sp.identity(n ** (j - 1 - k), format="csr"), format="csr")
        total = term if total is None else total + term
    return total


def carleman_matrices(F1, F2, f0, n: int, order: int):
    """Blocks of the truncated Carleman system  dy/dt = (A + g(t) A_f) y + g(t) b.

    y = (y_1, ..., y_N) with y_j standing for u^{⊗j}. A holds the diagonal blocks
    (from F1) and the super-diagonal blocks (from F2); A_f holds the sub-diagonal
    blocks (from the forcing profile f0), which multiply the time factor g(t).
    """
    f0_column = sp.csr_matrix(f0.reshape(-1, 1))
    A = [[None] * order for _ in range(order)]
    Af = [[None] * order for _ in range(order)]
    for j in range(1, order + 1):
        A[j - 1][j - 1] = kron_sum(F1, n, j)
        Af[j - 1][j - 1] = sp.csr_matrix((n**j, n**j))
        if j < order:
            A[j - 1][j] = kron_sum(F2, n, j)
        if j > 1:
            Af[j - 1][j - 2] = kron_sum(f0_column, n, j)
    b = np.zeros(sum(n**j for j in range(1, order + 1)))
    b[:n] = f0
    return sp.bmat(A, format="csr"), sp.bmat(Af, format="csr"), b


def lift(u, order: int):
    parts = [u]
    for _ in range(order - 1):
        parts.append(np.kron(parts[-1], u))
    return np.concatenate(parts)


def integrate_carleman(F1, F2, f0, u0, order: int, times, atol: float):
    n = len(u0)
    A, Af, b = carleman_matrices(F1, F2, f0, n, order)
    def rhs(t, y):
        g = forcing_time(t)
        return A @ y + g * (Af @ y + b)
    sol = solve_ivp(rhs, (times[0], times[-1]), lift(u0, order), t_eval=times, method="DOP853", rtol=RTOL, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Carleman integration failed at order {order}: {sol.message}")
    return sol.y[:n], A.shape[0], A.nnz + Af.nnz


def integrate_nonlinear(F1, F2, f0, u0, times, atol: float):
    def rhs(t, u):
        return F2 @ np.kron(u, u) + F1 @ u + f0 * forcing_time(t)
    sol = solve_ivp(rhs, (times[0], times[-1]), u0, t_eval=times, method="DOP853", rtol=RTOL, atol=atol)
    if not sol.success:
        raise RuntimeError(f"nonlinear integration failed: {sol.message}")
    return sol.y


def linear_closed_form(F1, f0, u0, times):
    """Exact solution of du/dt = F1 u + f0 cos(2 pi t) by diagonalizing the symmetric F1."""
    lam, vec = np.linalg.eigh(F1.toarray())
    c0, phi, w = vec.T @ u0, vec.T @ f0, 2 * np.pi
    out = []
    for t in times:
        particular = phi * (-lam * np.cos(w * t) + w * np.sin(w * t)) / (lam**2 + w**2)
        particular0 = phi * (-lam) / (lam**2 + w**2)
        out.append(vec @ ((c0 - particular0) * np.exp(lam * t) + particular))
    return np.array(out).T


def ratio_R(F1, F2, f0, u0) -> dict:
    """R of Liu et al. with 2-norms: spectral norm of F2 (n x n^2), Euclidean norm of the grid vectors."""
    lam1 = float(np.max(np.linalg.eigvalsh(F1.toarray())))
    norm_F2 = float(np.linalg.norm(F2.toarray(), 2))
    norm_u, norm_f = float(np.linalg.norm(u0)), float(np.linalg.norm(f0))  # max_t |cos| = 1
    nonlinear, forcing = norm_u * norm_F2 / abs(lam1), norm_f / norm_u / abs(lam1)
    return {"R": nonlinear + forcing, "nonlinear_term": nonlinear, "forcing_term": forcing,
            "lambda_1": lam1, "norm_F2": norm_F2, "norm_u_in": norm_u, "norm_F0": norm_f}


# ----------------------------------------------------------------------------
# Checks against independent results
# ----------------------------------------------------------------------------
def self_checks() -> dict:
    rng = np.random.default_rng(0)

    # 1. The discrete advection term approximates -u u_x and conserves energy exactly.
    n = 64
    x, _, F2 = burgers_operators(n, 1.0)
    u = np.sin(2 * np.pi * x) + 0.3 * np.cos(3 * np.pi * x) * (0.25 - x**2)
    du = 2 * np.pi * np.cos(2 * np.pi * x) + 0.3 * (-3 * np.pi * np.sin(3 * np.pi * x) * (0.25 - x**2) - 2 * x * np.cos(3 * np.pi * x))
    consistency = float(np.abs(F2 @ np.kron(u, u) + u * du)[2:-2].max() / np.abs(u * du).max())
    v = rng.normal(size=n)
    energy_rate = float(abs(v @ (F2 @ np.kron(v, v))) / np.linalg.norm(v) ** 3)
    assert consistency < 0.02, f"F2 does not approximate -u u_x: {consistency}"
    assert energy_rate < 1e-10, "advection term does not conserve energy"

    # 2. The Carleman blocks reproduce d/dt of u⊗u and u⊗u⊗u from the product rule.
    n = 4
    x, F1, F2 = burgers_operators(n, 0.3)
    u, f0 = rng.normal(size=n), rng.normal(size=n)
    A, Af, b = carleman_matrices(F1, F2, f0, n, 4)
    g = 0.37
    lifted_rate = (A + g * Af) @ lift(u, 4) + g * b
    du = F2 @ np.kron(u, u) + F1 @ u + g * f0
    d2 = np.kron(du, u) + np.kron(u, du)
    d3 = np.kron(np.kron(du, u), u) + np.kron(np.kron(u, du), u) + np.kron(np.kron(u, u), du)
    exact = np.concatenate([du, d2, d3])  # the last block is truncated, so it is not compared
    structure = float(np.abs(lifted_rate[: len(exact)] - exact).max())
    assert structure < 1e-10, f"Carleman blocks are wrong: {structure}"

    # 3. Order 1 is the plain linearization: compare with the closed-form solution of the
    #    forced heat equation, which uses neither the Carleman code nor the ODE integrator.
    x, F1, F2 = burgers_operators(N_GRID, 0.05)
    u0, f0 = initial_condition(x, 1.0), forcing_profile(x, 1.0)
    order1, _, _ = integrate_carleman(F1, F2, f0, u0, 1, SAMPLE_TIMES, atol=ATOL_PER_UNIT_AMPLITUDE)
    closed = linear_closed_form(F1, f0, u0, SAMPLE_TIMES)
    linear = float(np.abs(order1 - closed).max())
    assert linear < 1e-9, f"order-1 Carleman differs from the linear closed form: {linear}"

    return {"advection_consistency_relative_error_n64": consistency,
            "advection_energy_rate": energy_rate,
            "carleman_block_identity_max_error": structure,
            "order1_vs_closed_form_linear_solution_max_error": linear}


# ----------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    plotting.setup()
    checks = self_checks()

    results = {}
    for case in CASES:
        x, F1, F2 = burgers_operators(N_GRID, case["nu"])
        u0, f0 = initial_condition(x, case["U0"]), forcing_profile(x, case["U0"])
        atol = ATOL_PER_UNIT_AMPLITUDE * case["U0"]
        reference = integrate_nonlinear(F1, F2, f0, u0, SAMPLE_TIMES, atol)
        scale = np.linalg.norm(reference, axis=0).max()
        errors, error_end, solutions, dims, nnz = [], [], {}, [], []
        for order in ORDERS:
            u_carleman, dim, nonzeros = integrate_carleman(F1, F2, f0, u0, order, SAMPLE_TIMES, atol)
            err_t = np.linalg.norm(u_carleman - reference, axis=0) / scale
            errors.append(float(err_t.max()))
            error_end.append(float(err_t[-1]))
            solutions[order] = u_carleman
            dims.append(dim)
            nnz.append(int(nonzeros))
        R = ratio_R(F1, F2, f0, u0)
        results[case["key"]] = {"case": case, "x": x, "reference": reference, "solutions": solutions,
                                "errors": errors, "error_end": error_end, "R": R, "dims": dims, "nnz": nnz}
        print(f"{case['key']:>14}: U0={case['U0']} nu={case['nu']} R={R['R']:.3g} "
              f"(nonlinear {R['nonlinear_term']:.3g} + forcing {R['forcing_term']:.3g})  "
              f"max relative error by order: " + " ".join(f"{e:.2e}" for e in errors))

    weak, paper, low = (results[k]["errors"] for k in ("weak", "paper", "low_viscosity"))
    assert results["weak"]["R"]["R"] < 1 < results["paper"]["R"]["R"] < results["low_viscosity"]["R"]["R"]
    assert all(a > 20 * b for a, b in zip(weak, weak[1:])), "R < 1 case should converge quickly"
    assert all(a < b for a, b in zip(low, low[1:])), "low-viscosity case is expected to diverge"

    # ------------------------------------------------------------------ figure
    colours = {case["key"]: colour for case, colour in zip(CASES, plotting.SERIES)}
    fmt_R = lambda value: f"{value:.2f}" if value < 10 else f"{value:.0f}"
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    ax = axes[0, 0]
    for case in CASES:
        res = results[case["key"]]
        ax.semilogy(ORDERS, res["errors"], "o-", color=colours[case["key"]],
                    label=f"R = {fmt_R(res['R']['R'])}: {case['label']}")
    ax.set_title("Carleman error against truncation order")
    ax.set_xlabel("Carleman truncation order N")
    ax.set_ylabel("Largest relative error over 0 ≤ t ≤ 3")
    ax.set_xticks(ORDERS)
    ax.set_ylim(1e-14, 30)
    ax.legend(loc="lower left", fontsize=8.5)

    index = int(np.argmin(np.abs(SAMPLE_TIMES - PROFILE_TIME)))
    for ax, case in zip([axes[0, 1], axes[1, 0], axes[1, 1]], CASES):
        res, colour = results[case["key"]], colours[case["key"]]
        x = res["x"]
        pad = lambda v: np.concatenate([[0.0], v, [0.0]])  # boundary values u = 0
        xp = np.concatenate([[-LENGTH / 2], x, [LENGTH / 2]])
        ax.plot(xp, pad(res["reference"][:, 0]), ":", color=plotting.NEUTRAL, linewidth=1.5, label="Initial condition")
        ax.plot(xp, pad(res["reference"][:, index]), "-", color=plotting.NEUTRAL, linewidth=5, alpha=0.6,
                label="Nonlinear equation, direct integration")
        ax.plot(xp, pad(res["solutions"][1][:, index]), "o--", color=colour, markerfacecolor=plotting.SURFACE,
                linewidth=1.2, label="Carleman, order 1 (linear part only)")
        ax.plot(xp, pad(res["solutions"][4][:, index]), "o-", color=colour, linewidth=1.2, label="Carleman, order 4")
        ax.set_title(f"R = {fmt_R(res['R']['R'])}: velocity at t = {SAMPLE_TIMES[index]:.1f}")
        ax.set_xlabel("Position x (domain length = 1)")
        ax.set_ylabel("Velocity u")
        # Leave room for the legend below the curves when they fill the panel.
        low, high = ax.get_ylim()
        if case["key"] == "low_viscosity":
            ax.set_ylim(low - 0.55 * (high - low), high)
            ax.legend(loc="lower left", fontsize=8)
        else:
            ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    plotting.save(fig, OUT / "carleman_burgers.png")

    metrics = {"self_checks": checks, "grid_points": N_GRID, "orders": ORDERS, "final_time": T_END,
               "definition_of_R": ("R = (||u_in|| ||F2|| + ||F0|| / ||u_in||) / |Re(lambda_1)| with Euclidean norms of the "
                                   "grid vectors, the spectral norm of the symmetrized n x n^2 matrix F2, max over time of "
                                   "||F0(t)||, and lambda_1 the eigenvalue of F1 closest to zero"),
               "error_definition": "max over sampled times of ||u_Carleman(t) - u(t)||_2 divided by max_t ||u(t)||_2",
               "carleman_dimension_by_order": results["paper"]["dims"],
               "qubits_to_hold_carleman_vector_by_order": [math.ceil(math.log2(d)) for d in results["paper"]["dims"]],
               "carleman_nonzeros_by_order": results["paper"]["nnz"]}
    for case in CASES:
        res = results[case["key"]]
        e = res["errors"]
        metrics[case["key"]] = {
            "U0": case["U0"], "viscosity": case["nu"], "reynolds_number_U0_L_over_nu": case["U0"] * LENGTH / case["nu"],
            "R": res["R"]["R"], "R_nonlinear_term": res["R"]["nonlinear_term"], "R_forcing_term": res["R"]["forcing_term"],
            "lambda_1": res["R"]["lambda_1"], "norm_F2": res["R"]["norm_F2"], "norm_u_in": res["R"]["norm_u_in"],
            "max_relative_error_by_order": e,
            "relative_error_at_final_time_by_order": res["error_end"],
            "mean_error_ratio_per_order": float((e[-1] / e[0]) ** (1 / (len(e) - 1))),
        }
    result = {
        "paper": ["Liu, Kolden, Krovi, Loureiro, Trivisa, Childs (2021). Efficient quantum algorithm for dissipative "
                  "nonlinear differential equations. PNAS 118 (35), e2026805118."],
        "what_is_simulated": (
            "Classical only: the forced viscous Burgers equation on 16 grid points is lifted to the truncated Carleman linear "
            "system (orders 1 to 4, up to 69,904 variables) and that linear ODE is integrated with a classical Runge-Kutta "
            "method, then compared with direct integration of the nonlinear ODE. No quantum circuit or quantum linear-system "
            "solver is simulated; the test is whether the linear system that such a solver would receive has the right solution."
        ),
        "metrics": metrics,
        "runtime_seconds": round(time.time() - start, 2),
    }
    (OUT / "carleman_burgers.json").write_text(json.dumps(result, indent=2))
    print(f"runtime {result['runtime_seconds']} s")


if __name__ == "__main__":
    main()
