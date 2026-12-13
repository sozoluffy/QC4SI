"""Quantum reservoir computing on the Lorenz-63 system, against a classical echo state network.

Reproduces the core numerical claim of
    Fujii, Nakajima (2017), "Harnessing disordered-ensemble quantum dynamics
    for machine learning", Phys. Rev. Applied 8, 024030;
    Pfeffer, Heyder, Schumacher (2022), "Hybrid quantum-classical reservoir
    computing of thermal convection flow", Phys. Rev. Research 4, 033176:
a fixed, untrained quantum circuit can serve as the nonlinear feature map of a
reservoir computer whose only trained part is a linear (ridge) readout, and
such a reservoir can forecast a low-order chaotic model of convection.

Reservoir (8 simulated qubits, 108 readout features)
    1. Encode: qubit i is prepared in RZ(phi_i) RY(theta_i)|0>. The 16 angles
       are fixed random linear combinations of the current Lorenz state and of
       the previous step's readout vector (this feedback is the memory, as in
       the hybrid scheme of Pfeffer et al.; the circuit restarts every step).
    2. Scramble: a fixed random circuit, three layers of RZZ on every pair of
       qubits followed by RX on every qubit (a gate version of the disordered
       Ising dynamics of Fujii and Nakajima).
    3. Read out: <Z_i>, <Z_i Z_j>, <X_i>, <X_i X_j>, <Y_i>, <Y_i Y_j>
       (three measurement settings, 3 x (8 + 28) = 108 numbers).
    4. Ridge regression maps the readout to the next Lorenz state.
The baseline is an echo state network with 108 tanh units and the same readout.
Both get the same tuning budget: a 3 x 3 grid over input scale and memory
strength plus the ridge parameter, chosen on a validation segment.

The quantum circuit is simulated exactly: expectation values are exact (no
shot noise) unless stated; a finite-shot sensitivity test is reported
separately. The circuit unitary is built gate by gate with qsim once and then
reused as a matrix; the script checks that shortcut against a gate-by-gate run.

Run from the repository root:  .venv/bin/python benchmarks/climate/reservoir_lorenz.py
"""
from __future__ import annotations

import itertools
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

DT = 0.02  # sampling interval in Lorenz time units
LYAPUNOV = 0.906  # largest Lyapunov exponent of Lorenz-63 at the standard parameters
WASHOUT, N_TRAIN, N_VAL, N_TEST = 200, 5000, 2500, 4200
RIDGES = 10.0 ** np.arange(-12.0, -1.0, 2.0)  # relative to the mean feature power; 1e-12 is near the double-precision limit
VAL_STARTS, VAL_HORIZON = 12, 500
TEST_STARTS, TEST_HORIZON = 20, 800
THRESHOLD = 0.4  # valid time: first time the normalized error exceeds this
N_QUBITS, LAYERS = 8, 3
SEEDS = [0, 1, 2, 3, 4]
INPUT_SCALES = [0.05, 0.1, 0.2]
QRC_FEEDBACK = [0.1, 0.3, 1.0]
ESN_RADIUS = [0.3, 0.6, 0.9]
SHOTS = [10**4, 10**6]  # shots per measurement setting in the finite-shot test
NOISY_INPUT_SCALES = [0.2, 0.4, 0.8]  # with sampling noise a stronger input signal is needed, so it is re-tuned


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def lorenz_rhs(s):
    x, y, z = s
    return np.array([10.0 * (y - x), x * (28.0 - z) - y, x * y - 8.0 / 3.0 * z])


def rk4(s, h):
    k1 = lorenz_rhs(s)
    k2 = lorenz_rhs(s + 0.5 * h * k1)
    k3 = lorenz_rhs(s + 0.5 * h * k2)
    k4 = lorenz_rhs(s + h * k3)
    return s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def lorenz_series(n_steps: int, substeps: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = np.array([1.0, 1.0, 20.0]) + rng.normal(size=3)
    h = DT / substeps
    for _ in range(2000 * substeps):  # settle onto the attractor
        s = rk4(s, h)
    out = np.empty((n_steps, 3))
    for i in range(n_steps):
        out[i] = s
        for _ in range(substeps):
            s = rk4(s, h)
    return out


def lyapunov_estimate(s0: np.ndarray, time_units: float = 300.0, h: float = 0.005) -> float:
    """Largest Lyapunov exponent from two nearby trajectories with renormalization (Benettin)."""
    a, d0 = s0.copy(), 1e-8
    b = a + np.array([d0, 0.0, 0.0])
    total = 0.0
    steps = int(time_units / h)
    for _ in range(steps):
        a, b = rk4(a, h), rk4(b, h)
        d = np.linalg.norm(b - a)
        total += math.log(d / d0)
        b = a + (b - a) * (d0 / d)
    return total / (steps * h)


# ----------------------------------------------------------------------------
# Reservoirs. Both expose: n_features, step(u, memory) -> new memory/readout.
# ----------------------------------------------------------------------------
class QuantumReservoir:
    def __init__(self, seed: int, input_scale: float, feedback_scale: float, shots: float | None = None):
        n = N_QUBITS
        self.n, self.dim = n, 2**n
        self.pairs = list(itertools.combinations(range(n), 2))
        rng = np.random.default_rng(1000 + seed)
        self.zz_angles = rng.uniform(0, 2 * np.pi, size=(LAYERS, len(self.pairs)))
        self.rx_angles = rng.uniform(0, 2 * np.pi, size=(LAYERS, n))
        self.n_features = 3 * (n + len(self.pairs))
        self.w_in = rng.uniform(-1, 1, size=(2 * n, 3))
        self.w_fb = rng.normal(size=(2 * n, self.n_features)) / math.sqrt(self.n_features)
        self.bias = rng.uniform(0, 2 * np.pi, size=2 * n)
        self.input_scale, self.feedback_scale = input_scale, feedback_scale
        self.shots = shots
        self.noise_rng = np.random.default_rng(5000 + seed)

        # The circuit is fixed, so its unitary is computed once by sending every basis
        # state through the gates. Row k of ``basis_out`` is U|k>. The X and Y readouts
        # only differ by a final layer of basis-change gates.
        basis_out = self.circuit(torch.eye(self.dim, dtype=qsim.CDTYPE))
        in_x = qsim.hadamard_all(basis_out)
        in_y = basis_out
        for w in range(n):
            in_y = qsim.apply(in_y, qsim.SDG, w)
        in_y = qsim.hadamard_all(in_y)
        self.unitary = basis_out.numpy().astype(np.complex128)
        self.maps = np.concatenate([basis_out.numpy(), in_x.numpy(), in_y.numpy()], axis=1).astype(np.complex128)
        signs = qsim.z_signs(n).numpy().astype(np.float64)
        self.table = np.concatenate([signs, np.stack([signs[:, i] * signs[:, j] for i, j in self.pairs], 1)], 1)
        self.bit = signs < 0  # (dim, n): True where the basis state has that qubit in |1>

    # -- gate-level definition -------------------------------------------------
    def circuit(self, state: torch.Tensor) -> torch.Tensor:
        for layer in range(LAYERS):
            for (i, j), angle in zip(self.pairs, self.zz_angles[layer]):
                state = qsim.apply(state, qsim.rzz(float(angle)), [i, j])
            for i, angle in enumerate(self.rx_angles[layer]):
                state = qsim.apply(state, qsim.rx(float(angle)), i)
        return state

    def angles(self, u: np.ndarray, memory: np.ndarray):
        a = self.input_scale * (u @ self.w_in.T) + self.feedback_scale * (memory @ self.w_fb.T) + self.bias
        return a[:, : self.n], a[:, self.n :]

    def features_gate_by_gate(self, u: np.ndarray, memory: np.ndarray) -> np.ndarray:
        """Reference path: every gate applied with qsim (single precision). Used only as a check."""
        theta, phi = (torch.tensor(a, dtype=torch.float32) for a in self.angles(u, memory))
        state = qsim.angle_state(theta)
        for w in range(self.n):
            state = qsim.apply(state, qsim.rz(phi[:, w]), w)
        state = self.circuit(state)
        in_x = qsim.hadamard_all(state)
        in_y = state
        for w in range(self.n):
            in_y = qsim.apply(in_y, qsim.SDG, w)
        in_y = qsim.hadamard_all(in_y)
        parts = []
        for s in (state, in_x, in_y):
            parts += [qsim.expval_z(s), qsim.expval_zz(s, self.pairs)]
        return torch.cat(parts, 1).numpy()

    # -- fast path used in the time loop ----------------------------------------
    def step(self, u: np.ndarray, memory: np.ndarray) -> np.ndarray:
        theta, phi = self.angles(u, memory)
        zero = np.cos(theta / 2) * np.exp(-0.5j * phi)  # amplitude of |0> on each qubit
        one = np.sin(theta / 2) * np.exp(0.5j * phi)
        psi = np.where(self.bit[None], one[:, None, :], zero[:, None, :]).prod(axis=2)  # product state
        out = psi @ self.maps
        prob = (out.real**2 + out.imag**2).reshape(len(u), 3, self.dim)
        r = (prob @ self.table).reshape(len(u), self.n_features)
        if self.shots is not None:  # independent Gaussian approximation of sampling error
            r = r + self.noise_rng.normal(size=r.shape) * np.sqrt(np.clip(1 - r**2, 0, None) / self.shots)
        return r


class EchoStateNetwork:
    def __init__(self, seed: int, input_scale: float, spectral_radius: float, n_units: int):
        rng = np.random.default_rng(2000 + seed)
        w = rng.normal(size=(n_units, n_units))
        self.w = w * (spectral_radius / np.abs(np.linalg.eigvals(w)).max())
        self.w_in = input_scale * rng.uniform(-1, 1, size=(n_units, 3))
        self.bias = rng.uniform(-1, 1, size=n_units)
        self.n_features = n_units

    def step(self, u: np.ndarray, memory: np.ndarray) -> np.ndarray:
        return np.tanh(memory @ self.w.T + u @ self.w_in.T + self.bias)


def drive(model, inputs: np.ndarray) -> np.ndarray:
    """Teacher-forced pass. Row t is the readout after the reservoir has seen inputs[0..t]."""
    states = np.empty((len(inputs), model.n_features))
    memory = np.zeros((1, model.n_features))
    for t in range(len(inputs)):
        memory = model.step(inputs[t : t + 1], memory)
        states[t] = memory[0]
    return states


def closed_loop(model, u0: np.ndarray, memory0: np.ndarray, readout: np.ndarray, steps: int) -> np.ndarray:
    """Autonomous forecast: the prediction becomes the next input. ``readout`` is (batch, features + 1, 3)."""
    u, memory = u0, memory0
    out = np.empty((steps, len(u0), 3))
    for t in range(steps):
        memory = model.step(u, memory)
        u = np.einsum("bf,bfo->bo", memory, readout[:, :-1]) + readout[:, -1]
        u = np.clip(u, -50, 50)  # keeps a diverged forecast finite; errors that large are far past the threshold
        out[t] = u
    return out


def ridge_readouts(states: np.ndarray, targets: np.ndarray, ridges) -> list[np.ndarray]:
    """Ridge solutions for every regularization strength from one SVD. The penalty is relative to the mean feature power."""
    X = np.hstack([states, np.ones((len(states), 1))])
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    scale = (s**2).sum() / X.shape[1]
    proj = U.T @ targets
    return [Vt.T @ ((s / (s**2 + lam * scale))[:, None] * proj) for lam in ridges]


def valid_time(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Valid prediction time in Lyapunov times for arrays of shape (steps, batch, 3) in standardized units."""
    error = np.linalg.norm(pred - truth, axis=-1) / math.sqrt(3.0)  # sqrt(3) = rms norm of the standardized state
    bad = error > THRESHOLD
    first = np.where(bad.any(0), bad.argmax(0), len(error))
    return first * DT * LYAPUNOV


def forecast_from(model, Z, states, readout, starts, horizon):
    """Closed-loop forecasts from several start indices; returns predictions and the matching truth."""
    readouts = np.repeat(readout[None], len(starts), axis=0) if readout.ndim == 2 else readout
    pred = closed_loop(model, Z[starts], states[starts - 1], readouts, horizon)
    truth = np.stack([Z[s + 1 : s + 1 + horizon] for s in starts], 1)
    return pred, truth


def fit_and_validate(model, Z, split) -> dict:
    """Train readouts for every ridge value and pick the one with the longest validation forecasts."""
    states = drive(model, Z[:-1])
    targets = Z[1:]
    readouts = ridge_readouts(states[split["train"]], targets[split["train"]], RIDGES)
    Xv = np.hstack([states[split["val"]], np.ones((N_VAL, 1))])
    one_step = np.array([np.sqrt(np.mean((Xv @ W - targets[split["val"]]) ** 2)) for W in readouts])
    starts = np.tile(split["val_starts"], len(RIDGES))
    stacked = np.repeat(np.stack(readouts), VAL_STARTS, axis=0)
    pred, truth = forecast_from(model, Z, states, stacked, starts, VAL_HORIZON)
    vpt = valid_time(pred, truth).reshape(len(RIDGES), VAL_STARTS).mean(1)
    best = int(np.lexsort((one_step, -vpt))[0])  # longest valid time, ties broken by one-step error
    return {"states": states, "readout": readouts[best], "ridge": float(RIDGES[best]),
            "val_valid_time": float(vpt[best]), "val_one_step_rmse": float(one_step[best])}


def test_scores(model, Z, fit, split) -> dict:
    targets = Z[1:]
    Xt = np.hstack([fit["states"][split["test"]], np.ones((N_TEST, 1))])
    one_step = float(np.sqrt(np.mean((Xt @ fit["readout"] - targets[split["test"]]) ** 2)))
    pred, truth = forecast_from(model, Z, fit["states"], fit["readout"], split["test_starts"], TEST_HORIZON)
    return {"one_step_rmse": one_step, "valid_times": valid_time(pred, truth), "pred": pred, "truth": truth}


def grid_search(make_model, grid, Z, split):
    table = []
    for a, b in grid:
        fit = fit_and_validate(make_model(a, b), Z, split)
        table.append({"input_scale": a, "memory": b, "ridge": fit["ridge"],
                      "val_valid_time": fit["val_valid_time"], "val_one_step_rmse": fit["val_one_step_rmse"]})
    best = max(table, key=lambda row: (row["val_valid_time"], -row["val_one_step_rmse"]))
    return best, table


# ----------------------------------------------------------------------------
def main() -> None:
    start = time.time()
    plotting.setup()

    total = WASHOUT + N_TRAIN + N_VAL + N_TEST + 1
    raw = lorenz_series(total)
    train = slice(WASHOUT, WASHOUT + N_TRAIN)
    mean, std = raw[train].mean(0), raw[train].std(0)
    Z = (raw - mean) / std
    v0, t0 = WASHOUT + N_TRAIN, WASHOUT + N_TRAIN + N_VAL
    split = {
        "train": train, "val": slice(v0, t0), "test": slice(t0, t0 + N_TEST),
        "val_starts": v0 + np.arange(VAL_STARTS) * ((N_VAL - VAL_HORIZON - 1) // (VAL_STARTS - 1)),
        "test_starts": t0 + np.arange(TEST_STARTS) * ((N_TEST - TEST_HORIZON - 1) // (TEST_STARTS - 1)),
    }

    # ---------------------------------------------------------------- checks
    lyap = lyapunov_estimate(raw[0])
    assert abs(lyap - LYAPUNOV) < 0.05, f"Lyapunov exponent estimate {lyap:.3f} is off"
    probe = QuantumReservoir(seed=0, input_scale=0.3, feedback_scale=0.3)
    rng = np.random.default_rng(7)
    u_probe, m_probe = rng.normal(size=(6, 3)), rng.uniform(-1, 1, size=(6, probe.n_features))
    fast_vs_gates = float(np.abs(probe.step(u_probe, m_probe) - probe.features_gate_by_gate(u_probe, m_probe)).max())
    unitarity = float(np.abs(probe.unitary.conj() @ probe.unitary.T - np.eye(probe.dim)).max())
    assert fast_vs_gates < 2e-5, f"fast path differs from the gate-by-gate simulation: {fast_vs_gates}"
    assert unitarity < 2e-5, f"circuit matrix is not unitary: {unitarity}"
    n_features = probe.n_features

    # -------------------------------------------------------------- baselines
    targets = Z[1:]
    persistence_rmse = float(np.sqrt(np.mean((Z[:-1][split["test"]] - targets[split["test"]]) ** 2)))
    hold = np.stack([np.repeat(Z[s][None], TEST_HORIZON, 0) for s in split["test_starts"]], 1)
    truth = np.stack([Z[s + 1 : s + 1 + TEST_HORIZON] for s in split["test_starts"]], 1)
    persistence_vpt = valid_time(hold, truth)
    X = np.hstack([Z[:-1], np.ones((len(Z) - 1, 1))])
    w_lin = np.linalg.lstsq(X[train], targets[train], rcond=None)[0]
    linear_rmse = float(np.sqrt(np.mean((X[split["test"]] @ w_lin - targets[split["test"]]) ** 2)))

    # ------------------------------------------------- tuning on validation
    grid_q = list(itertools.product(INPUT_SCALES, QRC_FEEDBACK))
    grid_e = list(itertools.product(INPUT_SCALES, ESN_RADIUS))
    best_q, table_q = grid_search(lambda a, b: QuantumReservoir(0, a, b), grid_q, Z, split)
    print(f"quantum reservoir grid done ({time.time() - start:.0f} s): best {best_q}")
    best_e, table_e = grid_search(lambda a, b: EchoStateNetwork(0, a, b, n_features), grid_e, Z, split)
    print(f"echo state network grid done ({time.time() - start:.0f} s): best {best_e}")

    # -------------------------------------------- test over reservoir seeds
    def over_seeds(make_model):
        rows, first = [], None
        for seed in SEEDS:
            model = make_model(seed)
            fit = fit_and_validate(model, Z, split)
            scores = test_scores(model, Z, fit, split)
            rows.append({"seed": seed, "ridge": fit["ridge"], "one_step_rmse": scores["one_step_rmse"],
                         "valid_time_mean": float(scores["valid_times"].mean()),
                         "valid_time_median": float(np.median(scores["valid_times"]))})
            if first is None:
                first = (model, fit, scores)
        return rows, first

    rows_q, (model_q, fit_q, scores_q) = over_seeds(lambda s: QuantumReservoir(s, best_q["input_scale"], best_q["memory"]))
    print(f"quantum reservoir seeds done ({time.time() - start:.0f} s)")
    rows_e, (model_e, fit_e, scores_e) = over_seeds(lambda s: EchoStateNetwork(s, best_e["input_scale"], best_e["memory"], n_features))

    # ------------------------- ablation and finite-shot sensitivity (seed 0)
    memoryless = QuantumReservoir(0, best_q["input_scale"], 0.0)
    fit_m = fit_and_validate(memoryless, Z, split)
    scores_m = test_scores(memoryless, Z, fit_m, split)
    shot_rows = []
    for shots in SHOTS:
        candidates = []
        for scale in NOISY_INPUT_SCALES:
            noisy = QuantumReservoir(0, scale, best_q["memory"], shots=shots)
            candidates.append((noisy, fit_and_validate(noisy, Z, split), scale))
        noisy, fit_n, scale = max(candidates, key=lambda c: c[1]["val_valid_time"])
        scores_n = test_scores(noisy, Z, fit_n, split)
        shot_rows.append({"shots_per_measurement_setting": shots, "input_scale": scale, "ridge": fit_n["ridge"],
                          "one_step_rmse": scores_n["one_step_rmse"],
                          "valid_time_mean": float(scores_n["valid_times"].mean())})
    print(f"ablations done ({time.time() - start:.0f} s)")

    # ------------------------------------------------------ long free runs
    long_steps = 3000
    s0 = split["test_starts"][:1]
    long_q = closed_loop(model_q, Z[s0], fit_q["states"][s0 - 1], fit_q["readout"][None], long_steps)[:, 0] * std + mean
    long_e = closed_loop(model_e, Z[s0], fit_e["states"][s0 - 1], fit_e["readout"][None], long_steps)[:, 0] * std + mean
    long_truth = raw[s0[0] + 1 : s0[0] + 1 + long_steps]
    climate = lambda a: {"mean_z": float(a[:, 2].mean()), "std_x": float(a[:, 0].std()), "std_z": float(a[:, 2].std())}

    summary = lambda rows, key: {"median": float(np.median([r[key] for r in rows])),
                                 "min": float(min(r[key] for r in rows)), "max": float(max(r[key] for r in rows))}
    q_vpt, e_vpt = summary(rows_q, "valid_time_mean"), summary(rows_e, "valid_time_mean")
    q_rmse, e_rmse = summary(rows_q, "one_step_rmse"), summary(rows_e, "one_step_rmse")

    # ------------------------------------------------------------- figures
    c_q, c_e = plotting.SERIES[0], plotting.SERIES[1]
    name_q, name_e = "Quantum reservoir (8 qubits, simulated)", "Echo state network (108 units)"
    time_axis = np.arange(1, TEST_HORIZON + 1) * DT * LYAPUNOV
    # The forecast figure is drawn by climate/figures.py, together with the classical
    # dynamics control of polynomial_lorenz.py, from the arrays saved here.
    np.savez_compressed(OUT / "reservoir_lorenz.npz", lead_time=time_axis,
                        truth_x=scores_q["truth"][:, 0, 0] * std[0] + mean[0],
                        quantum_x=scores_q["pred"][:, 0, 0] * std[0] + mean[0],
                        echo_x=scores_e["pred"][:, 0, 0] * std[0] + mean[0],
                        quantum_valid=scores_q["valid_times"], echo_valid=scores_e["valid_times"],
                        persistence=persistence_vpt.mean(), quantum_median=q_vpt["median"], echo_median=e_vpt["median"])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharex=True, sharey=True)
    for ax, traj, colour, title in [
        (axes[0], long_truth, plotting.NEUTRAL, "Lorenz-63 (truth)"),
        (axes[1], long_q, c_q, "Quantum reservoir, free-running"),
        (axes[2], long_e, c_e, "Echo state network, free-running"),
    ]:
        ax.plot(traj[:, 0], traj[:, 2], color=colour, linewidth=0.6)
        ax.set_title(title)
        ax.set_xlabel("Lorenz x (dimensionless)")
        ax.set_xlim(-24, 24)
        ax.set_ylim(0, 52)
    axes[0].set_ylabel("Lorenz z (dimensionless)")
    fig.suptitle(f"Attractor traced over {long_steps * DT:.0f} time units ({long_steps * DT * LYAPUNOV:.0f} Lyapunov times) without any input from the truth",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    plotting.save(fig, OUT / "reservoir_lorenz_attractor.png")

    # --------------------------------------------------------------- output
    assert q_rmse["median"] < 0.1 * persistence_rmse and e_rmse["median"] < 0.1 * persistence_rmse
    assert q_vpt["median"] > 5 * persistence_vpt.mean() and e_vpt["median"] > 5 * persistence_vpt.mean()
    better = "quantum reservoir" if q_vpt["median"] > e_vpt["median"] else "echo state network"
    metrics = {
        "setup": {"qubits": N_QUBITS, "circuit_layers": LAYERS, "readout_features": n_features, "dt": DT,
                  "train_steps": N_TRAIN, "validation_steps": N_VAL, "test_steps": N_TEST,
                  "valid_time_threshold": THRESHOLD, "lyapunov_exponent_used": LYAPUNOV,
                  "test_starts": TEST_STARTS, "test_horizon_lyapunov_times": TEST_HORIZON * DT * LYAPUNOV,
                  "reservoir_seeds": SEEDS, "memory_mechanism": "previous readout vector fed back into the encoding angles"},
        "checks": {"lyapunov_exponent_estimated": lyap, "fast_path_vs_gate_by_gate_max_abs_diff": fast_vs_gates,
                   "circuit_unitarity_max_abs_error": unitarity},
        "selected_hyperparameters": {"quantum_reservoir": {"input_scale": best_q["input_scale"], "feedback_scale": best_q["memory"]},
                                     "echo_state_network": {"input_scale": best_e["input_scale"], "spectral_radius": best_e["memory"]}},
        "validation_grid": {"quantum_reservoir": table_q, "echo_state_network": table_e},
        "test_one_step_rmse_standardized": {"quantum_reservoir": q_rmse, "echo_state_network": e_rmse,
                                            "persistence": persistence_rmse, "linear_autoregression": linear_rmse},
        "test_valid_time_lyapunov_times": {"quantum_reservoir": q_vpt, "echo_state_network": e_vpt,
                                           "persistence": float(persistence_vpt.mean()),
                                           "note": "mean over 20 held-out starts; median/min/max over 5 reservoir seeds"},
        "per_seed": {"quantum_reservoir": rows_q, "echo_state_network": rows_e},
        "longer_median_valid_time": better,
        "seed_ranges_overlap": bool(q_vpt["min"] <= e_vpt["max"] and e_vpt["min"] <= q_vpt["max"]),
        "quantum_reservoir_without_feedback_seed0": {"one_step_rmse": scores_m["one_step_rmse"],
                                                     "valid_time_mean": float(scores_m["valid_times"].mean())},
        "quantum_reservoir_finite_shots_seed0": {
            "noise_model": ("independent Gaussian noise of variance (1 - r^2) / shots added to every expectation value at every "
                            "step, in training and in the closed loop; input scale and ridge re-tuned on the validation segment"),
            "results": shot_rows},
        "free_run_statistics_seed0": {"truth": climate(long_truth), "quantum_reservoir": climate(long_q),
                                      "echo_state_network": climate(long_e)},
    }
    result = {
        "paper": [
            "Fujii, Nakajima (2017). Harnessing disordered-ensemble quantum dynamics for machine learning. Phys. Rev. Applied 8, 024030.",
            "Pfeffer, Heyder, Schumacher (2022). Hybrid quantum-classical reservoir computing of thermal convection flow. Phys. Rev. Research 4, 033176.",
        ],
        "what_is_simulated": (
            "An 8-qubit reservoir circuit (angle encoding of the Lorenz-63 state and of the previous readout, a fixed random "
            "RZZ/RX circuit, Pauli expectation values) is simulated exactly as a state vector; the headline numbers use exact "
            "expectation values with no shot or device noise, and memory is carried classically by feeding the previous readout "
            "back in. The readout is classical ridge regression, and the comparison is with a classical echo state network with "
            "the same number of readout features and the same tuning budget."
        ),
        "metrics": metrics,
        "runtime_seconds": round(time.time() - start, 2),
    }
    (OUT / "reservoir_lorenz.json").write_text(json.dumps(result, indent=2))

    print(f"Lyapunov exponent estimate {lyap:.3f}; fast path vs gates {fast_vs_gates:.1e}")
    print(f"one-step RMSE  QRC {q_rmse}  ESN {e_rmse}  persistence {persistence_rmse:.3f}  linear {linear_rmse:.4f}")
    print(f"valid time     QRC {q_vpt}  ESN {e_vpt}  persistence {persistence_vpt.mean():.2f}")
    print(f"memoryless QRC {metrics['quantum_reservoir_without_feedback_seed0']}")
    print(f"finite shots   {shot_rows}")
    print(f"free run       {metrics['free_run_statistics_seed0']}")
    print(f"runtime {result['runtime_seconds']} s")


if __name__ == "__main__":
    main()
