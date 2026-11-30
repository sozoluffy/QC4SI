"""Incremental 4D-Var for Lorenz-96 written as a QUBO and solved by (simulated) annealing.

Reproduces the core numerical claim of
    Kotsuki, Kawasaki, Ohashi (2024), "Quantum data assimilation: a new
    approach to solving data assimilation on quantum annealers", Nonlinear
    Processes in Geophysics 31, 237-245:
the 4D-Var cost function, made quadratic by a tangent-linear model, can be
rewritten as a quadratic unconstrained binary optimization (QUBO) problem by
encoding the analysis increment in bits, and minimizing that QUBO gives
analyses comparable to a quasi-Newton minimization.

IMPORTANT: no quantum annealer is used. The QUBO is solved with classical
simulated annealing (``qc4eo.anneal.solve_qubo``), which stands in for a D-Wave
machine. The experiment tests the formulation and the bit encoding, not hardware.

Setup
    * Lorenz-96, 40 variables, F = 8, RK4 with dt = 0.05 (6 h).
    * Truth run with observations of every variable every 6 h, error std 1.
    * Strong-constraint incremental 4D-Var, one outer loop, 24 h windows (4
      steps), static diagonal background covariance (std 0.3). The cost is
          J(d) = 1/2 d^T B^-1 d + 1/2 sum_k (M_k d - r_k)^T R^-1 (M_k d - r_k)
      with M_k the tangent-linear propagator along the background trajectory
      and r_k the observation-minus-background residuals.
    * QUBO encodings of each increment component d_i (step 0.05 in both):
        - signed:  d_i = 0.05 * sum_b 2^b (p_ib - n_ib), 4 + 4 bits, range +-0.75
        - offset:  d_i = -0.8 + 0.05 * sum_b 2^b q_ib, 5 bits, range [-0.8, 0.75]
    * Reference: L-BFGS on the same quadratic cost, and the exact minimizer
      from a direct linear solve.

Run from the repository root:  .venv/bin/python benchmarks/climate/annealing_4dvar_lorenz96.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qc4eo import anneal, plotting  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

from qc4eo.layout import Results  # noqa: E402
OUT = Results(pathlib.Path(__file__).resolve().parents[1] / "results" / "climate")

N_VARS, FORCING, DT = 40, 8.0, 0.05
WINDOW = 4  # model steps per assimilation window (24 h)
SIGMA_OBS, SIGMA_B = 1.0, 0.3
CYCLES, SPINUP = 100, 20
INITIAL_ERROR = 1.0
STEP = 0.05  # resolution of the encoded increment
ENCODINGS = {
    "signed": {"weights": STEP * np.concatenate([2.0 ** np.arange(4), -(2.0 ** np.arange(4))]), "offset": 0.0,
               "label": "signed, 4 + 4 bits per variable"},
    "offset_binary": {"weights": STEP * 2.0 ** np.arange(5), "offset": -16 * STEP,
                      "label": "offset binary, 5 bits per variable"},
}
ANNEAL_READS, ANNEAL_SWEEPS = 8, 60


# ----------------------------------------------------------------------------
# Lorenz-96 and its tangent-linear model
# ----------------------------------------------------------------------------
def tendency(x):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + FORCING


def jacobian(x):
    n = len(x)
    i = np.arange(n)
    J = -np.eye(n)
    J[i, (i + 1) % n] += x[(i - 1) % n]
    J[i, (i - 2) % n] -= x[(i - 1) % n]
    J[i, (i - 1) % n] += x[(i + 1) % n] - x[(i - 2) % n]
    return J


def step(x, h=DT):
    k1 = tendency(x)
    k2 = tendency(x + 0.5 * h * k1)
    k3 = tendency(x + 0.5 * h * k2)
    k4 = tendency(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def step_with_tangent(x, h=DT):
    """One RK4 step and its exact Jacobian (the tangent-linear model of the discrete step)."""
    I = np.eye(len(x))
    k1, K1 = tendency(x), jacobian(x)
    x2 = x + 0.5 * h * k1
    k2, K2 = tendency(x2), jacobian(x2) @ (I + 0.5 * h * K1)
    x3 = x + 0.5 * h * k2
    k3, K3 = tendency(x3), jacobian(x3) @ (I + 0.5 * h * K2)
    x4 = x + h * k3
    k4, K4 = tendency(x4), jacobian(x4) @ (I + h * K3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), I + h / 6 * (K1 + 2 * K2 + 2 * K3 + K4)


# ----------------------------------------------------------------------------
# Incremental 4D-Var cost  J(d) = 1/2 d^T A d - g^T d + c
# ----------------------------------------------------------------------------
def quadratic_cost(background, observations):
    """Assemble A, g, c from the tangent-linear propagators along the background trajectory."""
    n = len(background)
    A = np.eye(n) / SIGMA_B**2
    g, c = np.zeros(n), 0.0
    x, M = background.copy(), np.eye(n)
    for y in observations:
        x, Mk = step_with_tangent(x)
        M = Mk @ M
        residual = y - x
        A += M.T @ M / SIGMA_OBS**2
        g += M.T @ residual / SIGMA_OBS**2
        c += 0.5 * residual @ residual / SIGMA_OBS**2
    return A, g, c


def cost(A, g, c, d):
    return 0.5 * d @ A @ d - g @ d + c


def solve_lbfgs(A, g, c):
    result = minimize(lambda d: (cost(A, g, c, d), A @ d - g), np.zeros(len(g)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-10})
    return result.x


# ----------------------------------------------------------------------------
# QUBO encoding:  d = offset + D q  with q binary
# ----------------------------------------------------------------------------
def encoder(n, encoding):
    D = np.kron(np.eye(n), encoding["weights"][None, :])
    return D, encoding["offset"] * np.ones(n)


def to_qubo(A, g, c, D, offset):
    """x^T Q x + constant equals J(offset + D x) for binary x (the linear terms sit on the diagonal)."""
    Q = 0.5 * D.T @ A @ D
    Q[np.diag_indices(len(Q))] += D.T @ (A @ offset - g)
    return Q, cost(A, g, c, offset)


def representable(encoding):
    weights = encoding["weights"]
    low = encoding["offset"] + weights[weights < 0].sum()
    high = encoding["offset"] + weights[weights > 0].sum()
    return low, high


def round_to_grid(d, encoding):
    low, high = representable(encoding)
    return np.clip(low + STEP * np.round((d - low) / STEP), low, high)


def solve_qubo_increment(A, g, c, encoding, seed):
    D, offset = encoder(len(g), encoding)
    Q, _ = to_qubo(A, g, c, D, offset)
    bits, _, _, _ = anneal.solve_qubo(Q, num_reads=ANNEAL_READS, num_sweeps=ANNEAL_SWEEPS, seed=seed)
    return offset + D @ bits


# ----------------------------------------------------------------------------
# Checks against independent results
# ----------------------------------------------------------------------------
def self_checks() -> dict:
    rng = np.random.default_rng(3)

    # 1. Tangent-linear model against centred finite differences of the nonlinear step.
    x, d = FORCING + 3 * rng.normal(size=N_VARS), rng.normal(size=N_VARS)
    _, M = step_with_tangent(x)
    eps = 1e-6
    tangent = float(np.abs(M @ d - (step(x + eps * d) - step(x - eps * d)) / (2 * eps)).max())
    assert tangent < 1e-7, f"tangent-linear model is wrong: {tangent}"

    # 2. A, g, c reproduce the cost evaluated term by term.
    background = FORCING + 3 * rng.normal(size=N_VARS)
    obs = [FORCING + 3 * rng.normal(size=N_VARS) for _ in range(WINDOW)]
    A, g, c = quadratic_cost(background, obs)
    direct = 0.5 * d @ d / SIGMA_B**2
    xk, Mk = background.copy(), np.eye(N_VARS)
    for y in obs:
        xk, M1 = step_with_tangent(xk)
        Mk = M1 @ Mk
        direct += 0.5 * np.sum((Mk @ d - (y - xk)) ** 2) / SIGMA_OBS**2
    assembly = float(abs(cost(A, g, c, d) - direct) / direct)
    assert assembly < 1e-12, f"quadratic form assembled incorrectly: {assembly}"

    # 3. QUBO energy plus constant equals the cost of the decoded increment, for random bit strings.
    encoding_error = 0.0
    for encoding in ENCODINGS.values():
        D, offset = encoder(N_VARS, encoding)
        Q, constant = to_qubo(A, g, c, D, offset)
        for _ in range(20):
            bits = rng.integers(0, 2, size=D.shape[1])
            value = cost(A, g, c, offset + D @ bits)
            encoding_error = max(encoding_error, abs(anneal.energy(Q, bits) + constant - value) / abs(value))
    assert encoding_error < 1e-12, f"QUBO does not reproduce the cost: {encoding_error}"

    # 4. Tiny instance (4-variable Lorenz-96, 2 + 2 signed bits each = 16 bits): the annealer
    #    must find the exact minimum given by enumeration of all 65,536 bit strings.
    tiny = {"weights": 0.1 * np.array([1.0, 2.0, -1.0, -2.0]), "offset": 0.0}
    gaps = []
    for trial in range(5):
        truth = FORCING + 2 * rng.normal(size=4)
        background = truth + 0.3 * rng.normal(size=4)
        obs, x = [], truth
        for _ in range(WINDOW):
            x = step(x)
            obs.append(x + SIGMA_OBS * rng.normal(size=4))
        A4, g4, c4 = quadratic_cost(background, obs)
        D, offset = encoder(4, tiny)
        Q, constant = to_qubo(A4, g4, c4, D, offset)
        _, exact_energy = anneal.brute_force(Q)
        _, annealed_energy, _, _ = anneal.solve_qubo(Q, num_reads=ANNEAL_READS, num_sweeps=ANNEAL_SWEEPS, seed=trial)
        gaps.append(annealed_energy - exact_energy)
    assert max(gaps) < 1e-9, f"annealer missed the brute-force optimum on a 16-bit instance: {gaps}"

    return {"tangent_linear_vs_finite_difference_max_error": tangent,
            "quadratic_form_relative_error": assembly,
            "qubo_energy_vs_cost_relative_error": float(encoding_error),
            "tiny_instance_bits": 16,
            "tiny_instance_annealing_minus_brute_force_energy_max": float(max(gaps))}


# ----------------------------------------------------------------------------
# Cycling
# ----------------------------------------------------------------------------
def run_cycles(method, truth, observations, first_guess):
    """Assimilate window after window. ``method`` is 'lbfgs' or the name of a QUBO encoding."""
    log = {k: [] for k in ("rmse_analysis", "rmse_background", "excess", "excess_zero", "excess_rounded",
                           "increment_error", "lbfgs_error", "out_of_range")}
    background = first_guess.copy()
    for cycle in range(CYCLES):
        t0 = cycle * WINDOW
        A, g, c = quadratic_cost(background, observations[t0 + 1 : t0 + WINDOW + 1])
        exact = np.linalg.solve(A, g)
        j_min = cost(A, g, c, exact)
        if method == "lbfgs":
            increment = solve_lbfgs(A, g, c)
            log["lbfgs_error"].append(float(np.abs(increment - exact).max()))
        else:
            encoding = ENCODINGS[method]
            increment = solve_qubo_increment(A, g, c, encoding, seed=cycle)
            low, high = representable(encoding)
            log["excess_rounded"].append(cost(A, g, c, round_to_grid(exact, encoding)) - j_min)
            log["out_of_range"].append(int(np.sum((exact < low - STEP / 2) | (exact > high + STEP / 2))))
        analysis = background + increment
        log["rmse_background"].append(float(np.sqrt(np.mean((background - truth[t0]) ** 2))))
        log["rmse_analysis"].append(float(np.sqrt(np.mean((analysis - truth[t0]) ** 2))))
        log["excess"].append(cost(A, g, c, increment) - j_min)
        log["excess_zero"].append(c - j_min)
        log["increment_error"].append(float(np.sqrt(np.mean((increment - exact) ** 2))))
        x = analysis
        for _ in range(WINDOW):
            x = step(x)
        background = x
    return {k: np.array(v) for k, v in log.items()}


def main() -> None:
    start = time.time()
    plotting.setup()
    checks = self_checks()

    # Truth run and observations, shared by every method.
    rng = np.random.default_rng(0)
    x = FORCING * np.ones(N_VARS)
    x[N_VARS // 2] += 0.01
    for _ in range(2000):  # settle onto the attractor
        x = step(x)
    total_steps = CYCLES * WINDOW
    truth = np.empty((total_steps + 1, N_VARS))
    truth[0] = x
    for t in range(total_steps):
        truth[t + 1] = step(truth[t])
    observations = truth + SIGMA_OBS * rng.normal(size=truth.shape)
    first_guess = truth[0] + INITIAL_ERROR * rng.normal(size=N_VARS)
    climatological_std = float(truth.std())

    # No assimilation: the first guess is simply integrated forward.
    free, x = [], first_guess.copy()
    for cycle in range(CYCLES):
        free.append(float(np.sqrt(np.mean((x - truth[cycle * WINDOW]) ** 2))))
        for _ in range(WINDOW):
            x = step(x)
    free = np.array(free)

    runs = {"lbfgs": run_cycles("lbfgs", truth, observations, first_guess)}
    for name in ENCODINGS:
        t0 = time.time()
        runs[name] = run_cycles(name, truth, observations, first_guess)
        print(f"{name}: {CYCLES} QUBO solves in {time.time() - t0:.0f} s")
    assert runs["lbfgs"]["lbfgs_error"].max() < 1e-5, "L-BFGS did not reach the exact minimizer"

    after = slice(SPINUP, CYCLES)
    floor = STEP / math.sqrt(12)
    mean = lambda a: float(np.mean(a[after]))
    metrics = {
        "self_checks": checks,
        "setup": {"variables": N_VARS, "forcing": FORCING, "window_hours": 6 * WINDOW, "observations_per_window": WINDOW * N_VARS,
                  "observation_error_std": SIGMA_OBS, "background_error_std": SIGMA_B, "cycles": CYCLES,
                  "spinup_cycles_excluded_from_means": SPINUP, "outer_loops": 1,
                  "annealing": {"solver": "classical simulated annealing (qc4eo.anneal.solve_qubo), standing in for a D-Wave annealer",
                                "num_reads": ANNEAL_READS, "num_sweeps": ANNEAL_SWEEPS}},
        "quantization": {"increment_step": STEP, "quantization_floor_rms_per_component": floor,
                         "note": "rms error of rounding a continuous increment to a grid of this step (step / sqrt(12))"},
        "climatological_std": climatological_std,
        "no_assimilation": {"rmse_mean": mean(free)},
        "lbfgs": {"analysis_rmse_mean": mean(runs["lbfgs"]["rmse_analysis"]),
                  "background_rmse_mean": mean(runs["lbfgs"]["rmse_background"]),
                  "cost_above_minimum_mean": mean(runs["lbfgs"]["excess"]),
                  "cost_reduction_available_mean": mean(runs["lbfgs"]["excess_zero"]),
                  "max_abs_difference_from_direct_solve": float(runs["lbfgs"]["lbfgs_error"].max())},
    }
    for name, encoding in ENCODINGS.items():
        run = runs[name]
        low, high = representable(encoding)
        metrics[f"qubo_{name}"] = {
            "bits_per_variable": int(len(encoding["weights"])), "total_bits": int(len(encoding["weights"]) * N_VARS),
            "representable_range": [float(low), float(high)],
            "analysis_rmse_mean": mean(run["rmse_analysis"]),
            "background_rmse_mean": mean(run["rmse_background"]),
            "analysis_rmse_relative_to_lbfgs": mean(run["rmse_analysis"]) / mean(runs["lbfgs"]["rmse_analysis"]),
            "cost_above_minimum_mean": mean(run["excess"]),
            "cost_above_minimum_if_exact_solution_is_rounded_to_grid_mean": mean(run["excess_rounded"]),
            "fraction_of_available_cost_reduction_achieved": 1.0 - mean(run["excess"]) / mean(run["excess_zero"]),
            "rms_difference_from_exact_increment_mean": mean(run["increment_error"]),
            "rms_difference_relative_to_quantization_floor": mean(run["increment_error"]) / floor,
            "components_outside_range_after_spinup": int(run["out_of_range"][after].sum()),
            "components_outside_range_first_cycle": int(run["out_of_range"][0]),
        }

    # ------------------------------------------------------------------ figure
    days = np.arange(CYCLES) * WINDOW * 6 / 24
    c_free, c_signed, c_offset, c_zero = plotting.SERIES[:4]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    ax = axes[0]
    ax.semilogy(days, free, color=c_free, label="No assimilation")
    ax.semilogy(days, runs["lbfgs"]["rmse_analysis"], color=plotting.NEUTRAL, linewidth=5, alpha=0.7,
                label="4D-Var, L-BFGS (classical reference)")
    ax.semilogy(days, runs["offset_binary"]["rmse_analysis"], color=c_offset, linewidth=1.4,
                label=f"4D-Var, QUBO by simulated annealing: {ENCODINGS['offset_binary']['label']}")
    ax.semilogy(days, runs["signed"]["rmse_analysis"], color=c_signed, linewidth=1.4,
                label=f"4D-Var, QUBO by simulated annealing: {ENCODINGS['signed']['label']}")
    ax.axhline(SIGMA_OBS, color=plotting.TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(days[-1], SIGMA_OBS * 1.08, "observation error", ha="right", va="bottom", fontsize=8.5, color=plotting.TEXT_SECONDARY)
    ax.set_title("Lorenz-96 analysis error over 100 daily cycles")
    ax.set_xlabel("Time (days; one 24 h assimilation window per day)")
    ax.set_ylabel("Analysis RMSE (model units)")
    ax.set_ylim(0.08, 40)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    ax.semilogy(days, runs["lbfgs"]["excess_zero"], color=c_zero, label="Background, before minimization")
    ax.semilogy(days, runs["offset_binary"]["excess"], color=c_offset, linewidth=1.4,
                label=f"QUBO by simulated annealing: {ENCODINGS['offset_binary']['label']}")
    ax.semilogy(days, runs["signed"]["excess"], color=c_signed, linewidth=1.4,
                label=f"QUBO by simulated annealing: {ENCODINGS['signed']['label']}")
    ax.semilogy(days, runs["signed"]["excess_rounded"], color=plotting.TEXT_SECONDARY, linewidth=1, linestyle="--",
                label="Exact minimizer rounded to the 0.05 grid")
    ax.semilogy(days, np.maximum(runs["lbfgs"]["excess"], 1e-14), color=plotting.NEUTRAL, linewidth=2.5,
                label="L-BFGS (classical reference; at rounding level, drawn no lower than 1e-14)")
    ax.set_title("Cost left above the exact minimum of each window")
    ax.set_xlabel("Time (days; one 24 h assimilation window per day)")
    ax.set_ylabel("4D-Var cost minus its minimum (dimensionless)")
    ax.set_ylim(1e-15, 1e3)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.47), fontsize=8)  # in the empty band between the curves
    fig.tight_layout()
    plotting.save(fig, OUT / "annealing_4dvar_lorenz96.png")

    result = {
        "paper": ["Kotsuki, Kawasaki, Ohashi (2024). Quantum data assimilation: a new approach to solving data assimilation on "
                  "quantum annealers. Nonlinear Processes in Geophysics 31, 237-245."],
        "what_is_simulated": (
            "Classical only: the incremental 4D-Var cost of a 40-variable Lorenz-96 model is rewritten as a QUBO over 320 (or 200) "
            "bits and minimized with simulated annealing, which stands in for a D-Wave quantum annealer; no quantum hardware or "
            "quantum dynamics is simulated. The comparison is with L-BFGS on the same quadratic cost, cycled over 100 windows "
            "of a truth run with noisy observations."
        ),
        "metrics": metrics,
        "runtime_seconds": round(time.time() - start, 2),
    }
    (OUT / "annealing_4dvar_lorenz96.json").write_text(json.dumps(result, indent=2))

    print(f"checks: {checks}")
    print(f"no assimilation RMSE {metrics['no_assimilation']['rmse_mean']:.2f} (climatological std {climatological_std:.2f})")
    print(f"L-BFGS: analysis RMSE {metrics['lbfgs']['analysis_rmse_mean']:.4f}, cost above minimum {metrics['lbfgs']['cost_above_minimum_mean']:.1e}, "
          f"available reduction {metrics['lbfgs']['cost_reduction_available_mean']:.1f}")
    for name in ENCODINGS:
        m = metrics[f"qubo_{name}"]
        print(f"QUBO {name}: analysis RMSE {m['analysis_rmse_mean']:.4f} ({m['analysis_rmse_relative_to_lbfgs']:.3f} x L-BFGS), "
              f"cost above minimum {m['cost_above_minimum_mean']:.3f} (rounded exact {m['cost_above_minimum_if_exact_solution_is_rounded_to_grid_mean']:.3f}), "
              f"rms increment difference {m['rms_difference_from_exact_increment_mean']:.4f} (floor {floor:.4f}), "
              f"out of range after spin-up {m['components_outside_range_after_spinup']}, first cycle {m['components_outside_range_first_cycle']}")
    print(f"runtime {result['runtime_seconds']} s")


if __name__ == "__main__":
    main()
