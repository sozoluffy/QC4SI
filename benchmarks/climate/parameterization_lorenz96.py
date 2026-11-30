"""A learned parameterization inside a running model: closures for the two-scale Lorenz-96 system.

A weather or climate model resolves the large scales and has to estimate the effect of what it
does not resolve. The article
    Pastori, Grundner, Eyring, Schwabe (2026), "Quantum neural networks for cloud cover
    parameterizations in climate models", Machine Learning: Earth
trains a variational circuit for such a term on climate-model output and scores it offline. This
study asks the same question on the standard test bed for parameterizations, the two-scale model
of Lorenz (1996) with 8 slow and 256 fast variables, in the configuration of
    Arnold, Moroz, Palmer (2013), "Stochastic parametrisations and model uncertainty in the
    Lorenz '96 system", Phil. Trans. R. Soc. A 371, 20110479
(h = 1, b = c = 10, F = 20; they build on Wilks 2005), where the learned term can also be run
inside the model. The question is the first article's and the test bed, the cubic closure, the
red noise, and the Hellinger distance are the second's. Putting a circuit inside the model and
testing it outside its training climate is this repository's own design: no article reports
these numbers. The study scores

    * offline   how well a closure reproduces the subgrid term U_k on trajectories it has not seen;
    * online    the reduced model with that closure: how long its forecasts stay valid, whether its
                climate (the distribution of X) is that of the full model, and whether it blows up;
    * outside the training climate   every closure is trained at the forcing F = 20 and tested at
                F = 12, 16, 20, 24, 28, which no closure has seen. A weaker forcing keeps the inputs
                inside the training range and a stronger one takes them outside it;
    * shots     the circuit called with 1 to 1,000 measurements per time step, against the same
                circuit with Gaussian noise of the same variance and against noise fitted to the
                residual of the closure, the usual stochastic parameterization of this model.

Closures (``qc4eo/closures.py``), each on two sets of inputs, X_k alone and X_k with two
neighbours on each side: linear regression, a cubic polynomial (the usual form of deterministic
closure), an MLP with the circuit's parameter count, a wider MLP, and a five-qubit data
re-uploading circuit with and without its CNOT ring.

One difference from Arnold et al. Every closure here is fitted to the subgrid term at one
instant, which the full model supplies. They fit their cubic to the tendency that one forecast
step leaves unexplained, estimated from the series of X (``lorenz96.tendency_over_step``).
``--published`` fits their cubic to this model, which returns their coefficients, and runs the
cubic of each target inside the reduced model.

IMPORTANT: the circuits are simulated exactly on a classical computer (a state vector with 32
amplitudes). Expectation values are exact unless shots are stated; with shots, measurement
outcomes are sampled from the exact distribution, without device noise. Nothing here measures
hardware, and nothing here is a quantum advantage.

Protocol. Ten training draws; a draw is 16 new trajectories of the full model (4,096 rows) and
a new random start of every trained network. Learning rates and ridge strengths are chosen by
cross-validation grouped by trajectory, over one grid for the circuits and the networks. The
test trajectories are the same for every draw and are generated with other seeds. The design,
the scores, and the tolerances below were fixed on development trajectories, generated with
seeds of their own, before the run that is reported. One exception is on record: a trial of
the pipeline with a three-epoch training budget printed test scores of barely trained closures.
After it the learning-rate grid gained its largest value, on the validation errors of the
development trajectories, and nothing else that enters a score was changed.

Run from the repository root (the draws are independent, so they can run in parallel):

    .venv/bin/python benchmarks/climate/parameterization_lorenz96.py --truth
    .venv/bin/python benchmarks/climate/parameterization_lorenz96.py --draws 0 1      # one process per group of draws
    .venv/bin/python benchmarks/climate/parameterization_lorenz96.py --merge
    .venv/bin/python benchmarks/climate/parameterization_lorenz96.py                  # or everything in one process
    .venv/bin/python benchmarks/climate/parameterization_lorenz96.py --published      # the model against the published closure
    .venv/bin/python benchmarks/climate/parameterization_lorenz96.py --fields         # after the merge: forecasts as fields

The capacity and paired-comparison part uses the ``quantum-advantage-checker`` package
through ``qc4eo/advantage.py`` and is left out, with a note in the result file, when the package
is not installed. The figures are drawn by ``climate/figures.py``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qc4eo import advantage as A  # noqa: E402
from qc4eo import closures as C  # noqa: E402
from qc4eo import lorenz96 as L  # noqa: E402

from qc4eo.layout import Results  # noqa: E402
OUT = Results(ROOT / "results" / "climate")
CACHE = ROOT / "data" / "lorenz96"
NAME = "parameterization_lorenz96"

MODEL = L.TwoScale()
F_TRAIN = 20.0
FORCINGS = (12.0, 16.0, 20.0, 24.0, 28.0)
DT_TRUTH, DT_MODEL = 0.001, 0.005
INPUTS = {"local": (0,), "stencil": (-2, -1, 0, 1, 2)}
INPUT_LABEL = {"local": "X_k alone", "stencil": "X_k and two neighbours on each side"}
DRAWS = tuple(range(10))
DIAGNOSTIC_DRAWS = (0, 1, 2)
SPIN_UP = 10.0  # time units from a random start before anything is saved
TRAIN_TRAJECTORIES, TRAIN_TIMES, TRAIN_INTERVAL = 16, 32, 0.25
TEST_MEMBERS, TEST_TIME, SAVE_INTERVAL = 100, 20.0, 0.05
FORECAST_HORIZON, CLIMATE_FROM = 8.0, 4.0
THRESHOLD = 0.4  # valid time: first time the normalized error exceeds this, as in reservoir_lorenz.py
QUBITS, LAYERS = 5, 3
SHOTS = (1, 10, 100, 1000)
ENSEMBLE_STARTS, ENSEMBLE_MEMBERS, ENSEMBLE_TIME = 50, 10, 3.0
SPREAD_WINDOW = (0.1, 1.0)  # lead times over which spread and error of an ensemble are compared
GRID = np.linspace(-25.0, 35.0, 241)  # X values on which the closures of one input are saved
BINS = 60
ORDER = ("linear", "cubic", "mlp_equal", "mlp_wide", "circuit", "circuit_product")
GATE = ("circuit", "circuit_product")
COMPARATORS = {"circuit": ("mlp_equal", "cubic", "linear", "mlp_wide"),  # the counterpart first: equal parameter count
               "circuit_product": ("mlp_equal", "cubic", "linear", "mlp_wide")}
VARIANTS = tuple(f"{kind}_{shots}" for shots in SHOTS for kind in ("shots", "gaussian")) + ("white", "red", "mlp_equal_red", "cubic_red")

# Declared before any test trajectory was scored: tolerances of the paired comparisons, in the unit of each score.
EPSILON = {"r2": 1.0, "valid_time": 0.05, "hellinger": 0.005}
EPSILON_STRICT = {"r2": 0.5, "valid_time": 0.025, "hellinger": 0.0025}
DIRECTION = {"r2": "higher", "valid_time": "higher", "hellinger": "lower"}
ALPHA = 0.05
G_SHARE = 0.1  # threshold on the geometric difference as a share of sqrt(rows), as in the classification study
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
FISHER_DRAWS, FISHER_ROWS = 100, 100
FISHER_COUNTS = (1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def tag(forcing):
    return f"{forcing:g}"


# ----------------------------------------------------------------------------
# Data: the full model
# ----------------------------------------------------------------------------
def build_truth(forcing, path):
    """Test trajectories of one forcing, and the full model restarted with fast variables it does not know."""
    index = FORCINGS.index(forcing)
    every = round(SAVE_INTERVAL / DT_TRUTH)
    x, y = L.spin_up(TEST_MEMBERS, forcing, SPIN_UP, DT_TRUTH, MODEL, seed=500 + index)
    X, U, _, _ = L.truth_run(x, y, forcing, round(TEST_TIME / DT_TRUTH), DT_TRUTH, every, MODEL)
    # A reference for the valid time: the full model from the true X and the fast variables of another trajectory. It is
    # not a ceiling. Fast variables that do not fit X disturb it at once, and a closure that returns the mean of U can do better.
    restart, _, _, _ = L.truth_run(x, np.roll(y, 1, 0), forcing, round(FORECAST_HORIZON / DT_TRUTH), DT_TRUTH, every, MODEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(scratch, X=X, U=U, restart=restart)
    os.replace(scratch, path)


def truth(forcing):
    """The test data of one forcing: X and U of shape ``(times, members, K)`` every 0.05 time units.

    Generated once and kept in ``benchmarks/data/lorenz96`` (ignored by git); the seeds are fixed.
    """
    path = CACHE / f"truth_F{tag(forcing)}.npz"
    if not path.exists():
        log(f"generating the test trajectories at F = {tag(forcing)}")
        build_truth(forcing, path)
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def training_series(forcing, draw):
    """X and U of the training trajectories of one draw at the model's time step, shape ``(times, trajectories, K)``."""
    seed = 1000 + 10 * draw + FORCINGS.index(forcing)
    x, y = L.spin_up(TRAIN_TRAJECTORIES, forcing, SPIN_UP, DT_TRUTH, MODEL, seed=seed)
    steps = round((TRAIN_TIMES - 1) * TRAIN_INTERVAL / DT_TRUTH)
    X, U, _, _ = L.truth_run(x, y, forcing, steps, DT_TRUTH, round(DT_MODEL / DT_TRUTH), MODEL)
    return X, U


def rows_of(X, U, offsets, step):
    """Closure inputs, targets, and the trajectory of every row, from every ``step``-th saved time."""
    X, U = X[::step], U[::step]
    groups = np.broadcast_to(np.arange(X.shape[1])[None, :, None], U.shape)
    return L.stencil(X, offsets).reshape(-1, len(offsets)), U.reshape(-1), groups.reshape(-1)


# ----------------------------------------------------------------------------
# Closures and scores
# ----------------------------------------------------------------------------
def closures(inputs):
    count = C.Circuit.parameter_count(QUBITS, LAYERS)
    hidden = C.equal_size_hidden(inputs, count)
    return [C.Polynomial(1), C.Polynomial(3),
            C.Mlp((hidden,), "mlp_equal", f"MLP, {hidden} hidden units (the circuit's parameter count)"),
            C.Mlp((32, 32), "mlp_wide", "MLP, two hidden layers of 32 units"),
            C.Circuit(QUBITS, LAYERS, True), C.Circuit(QUBITS, LAYERS, False)]


def offline(model, test, offsets):
    """Share of the variance of U that the closure explains on the test trajectories, in percent, and its error."""
    x, u, _ = rows_of(test["X"], test["U"], offsets, round(TRAIN_INTERVAL / SAVE_INTERVAL))
    error = model.predict(x) - u
    return {"r2": float(100.0 * (1.0 - np.mean(error**2) / u.var())), "rmse": float(np.sqrt(np.mean(error**2))), "bias": float(error.mean())}


def histogram_range(test):
    """Bins for the distribution of X at one forcing: the range of the full model, widened by a quarter on each side."""
    low, high = float(test["X"].min()), float(test["X"].max())
    return low - 0.25 * (high - low), high + 0.25 * (high - low)


def histogram(values, low, high):
    values = values[np.isfinite(values)]
    counts = np.histogram(np.clip(values, low, high), np.linspace(low, high, BINS + 1))[0]
    return counts / max(1, counts.sum())


def error_curve(run, reference, scale, times):
    """Root-mean-square error over trajectories and variables at the first ``times`` saved times, in units of ``scale``."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.nanmean((run[:times] - reference[:times]) ** 2, axis=(1, 2))) / scale


def online(function, test, forcing, offsets):
    """The reduced model with one closure, from the first state of every test trajectory.

    Returns the scores and the arrays the figures need. The valid time is taken on the first
    ``FORECAST_HORIZON`` time units and the climate on everything after ``CLIMATE_FROM``.
    """
    reference = test["X"]
    scale = float(reference.std())
    every = round(SAVE_INTERVAL / DT_MODEL)
    run, blown = L.reduced_run(reference[0], C.with_stencil(function, offsets), forcing, round(TEST_TIME / DT_MODEL), DT_MODEL, every)
    horizon, start = round(FORECAST_HORIZON / SAVE_INTERVAL) + 1, round(CLIMATE_FROM / SAVE_INTERVAL)
    valid = L.valid_time(run[:horizon], reference[:horizon], scale, THRESHOLD, SAVE_INTERVAL)
    low, high = histogram_range(test)
    climate = run[start:]
    lead = round(ENSEMBLE_TIME / SAVE_INTERVAL) + 1
    curve = error_curve(run, reference, scale, lead)
    first = error_curve(run[:, :ENSEMBLE_STARTS], reference[:, :ENSEMBLE_STARTS], scale, lead)  # the starts the ensembles use
    scores = {"valid_time": float(valid.mean()), "valid_time_median": float(np.median(valid)),
              "hellinger": L.hellinger(climate, reference[start:], BINS, low, high),
              "mean": float(np.nanmean(climate)) if np.isfinite(climate).any() else None,
              "std": float(np.nanstd(climate)) if np.isfinite(climate).any() else None,
              "blown": float(blown.mean()), "error_at_1": float(curve[round(1.0 / SAVE_INTERVAL)]),
              "error_at_1_ensemble_starts": float(first[round(1.0 / SAVE_INTERVAL)])}
    return scores, {"histogram": histogram(climate, low, high), "error": curve, "error_first": first,
                    "example": run[: round(4.0 / SAVE_INTERVAL) + 1, 0, 0]}


def ensemble(make, test, offsets):
    """Ensembles of the reduced model from the same start: error of the ensemble mean and spread, by lead time.

    ``make()`` returns a fresh random closure. The members of an ensemble differ only in the
    closure's noise, so the spread measures how much of its own error the closure accounts for.
    Both are in units of the standard deviation of X.
    """
    reference = test["X"]
    scale = float(reference.std())
    steps, every = round(ENSEMBLE_TIME / DT_MODEL), round(SAVE_INTERVAL / DT_MODEL)
    start = np.repeat(reference[0, :ENSEMBLE_STARTS], ENSEMBLE_MEMBERS, axis=0)
    run, _ = L.reduced_run(start, C.with_stencil(make(), offsets), F_TRAIN, steps, DT_MODEL, every)
    run = run.reshape(len(run), ENSEMBLE_STARTS, ENSEMBLE_MEMBERS, MODEL.K)
    with np.errstate(invalid="ignore"):
        error = np.sqrt(np.nanmean((np.nanmean(run, 2) - reference[: len(run), :ENSEMBLE_STARTS]) ** 2, axis=(1, 2))) / scale
        spread = np.sqrt(np.nanmean(np.nanvar(run, 2, ddof=1), axis=(1, 2))) / scale
    lead = np.arange(len(run)) * SAVE_INTERVAL
    window = (lead >= SPREAD_WINDOW[0] - 1e-9) & (lead <= SPREAD_WINDOW[1] + 1e-9)
    ratio = float(np.sqrt(np.sum(spread[window] ** 2) / np.sum(error[window] ** 2)))
    return {"spread_to_error": ratio, "ensemble_error_at_1": float(error[round(1.0 / SAVE_INTERVAL)])}, error, spread


def residual_noise(model, X, U, offsets):
    """Size and memory of what a closure leaves out, on the training trajectories at the model's time step."""
    x, u, _ = rows_of(X, U, offsets, 1)
    residual = (u - model.predict(x)).reshape(U.shape)
    residual = residual - residual.mean()
    return {"residual_deviation": float(residual.std()), "lag_one": float(np.mean(residual[1:] * residual[:-1]) / np.mean(residual**2))}


def variants(fitted, noise):
    """The random closures of the shot study: name -> a function of a random generator that returns a fresh closure."""
    circuit, mlp, cubic = fitted["circuit"], fitted["mlp_equal"], fitted["cubic"]
    out = {}
    for shots in SHOTS:
        out[f"shots_{shots}"] = lambda rng, s=shots: (lambda x: circuit.sampled(x, s, rng))
        out[f"gaussian_{shots}"] = lambda rng, s=shots: (lambda x: circuit.gaussian(x, s, rng))
    out["white"] = lambda rng: C.with_white_noise(circuit.exact, noise["circuit"]["residual_deviation"], rng)
    out["red"] = lambda rng: C.RedNoise(circuit.exact, noise["circuit"]["residual_deviation"], noise["circuit"]["lag_one"], rng)
    out["mlp_equal_red"] = lambda rng: C.RedNoise(mlp.predict, noise["mlp_equal"]["residual_deviation"], noise["mlp_equal"]["lag_one"], rng)
    out["cubic_red"] = lambda rng: C.RedNoise(cubic.predict, noise["cubic"]["residual_deviation"], noise["cubic"]["lag_one"], rng)
    return out


def variant_label(name):
    kind, _, shots = name.partition("_")
    if kind == "shots":
        return f"Circuit, {int(shots):,} shot{'s' if int(shots) > 1 else ''} per call"
    if kind == "gaussian":
        return f"Circuit, exact value + Gaussian noise of the variance of {int(shots):,} shot{'s' if int(shots) > 1 else ''}"
    return {"white": "Circuit, exact value + white noise of the size of its residual", "red": "Circuit, exact value + red noise fitted to its residual",
            "mlp_equal_red": "MLP of the circuit's size + red noise fitted to its residual",
            "cubic_red": "Cubic polynomial + red noise fitted to its residual"}[name]


# ----------------------------------------------------------------------------
# The checker's diagnostics on the training rows
# ----------------------------------------------------------------------------
def checker_available():
    try:
        import quantum_advantage_checker  # noqa: F401
    except ImportError:
        return False
    return True


def diagnostics(fitted, x, u, seed):
    """The checker's record of every closure on training rows: capacity, alignment, complexity, geometry.

    The kernels of these quantities have one row and one column per training row, so they are
    computed on ``A.SUBSET_ROWS`` rows drawn from the training rows, the same for every closure.
    """
    l1 = A.checker().l1
    index = np.sort(np.random.default_rng(seed).choice(len(x), min(A.SUBSET_ROWS, len(x)), replace=False))
    x, u = x[index], u[index]
    targets = ((u - u.mean()) / u.std())[:, None]  # unit variance, so that the model complexity is read against the rows
    inputs = (x - x.mean(0)) / x.std(0)
    out, records = {}, {}
    for key, model in fitted.items():
        features = A.trace_normalized(model.features(x))
        rec = A.record(key, "qml" if key in GATE else "classical", features, inputs, targets, seed)
        scalars = A.scalars(rec, features, targets)
        curve = [l1.model_complexity(features @ features.T, targets, lam) for lam in LAMBDAS]
        scalars["complexity_curve"] = {"regularization": list(LAMBDAS), "s_k_share": [float(np.mean(c["s_k"]) / len(features)) for c in curve],
                                       "training_share": [float(np.mean(c["training_error_term"]) / len(features)) for c in curve]}
        out[key], records[key] = scalars, {"features": features, "record": rec}
    geometry = A.geometry(records, [key for key in ORDER if key not in GATE], list(GATE), G_SHARE, seed, paper_rule=())
    return out, geometry


def fisher(rows):
    """Effective dimension of the two circuits and of the MLP of the same size, from Fisher matrices at uniform parameters."""
    inputs = rows.shape[1]
    hidden = C.equal_size_hidden(inputs, C.Circuit.parameter_count(QUBITS, LAYERS))
    torch.manual_seed(0)
    angles = torch.as_tensor(rows[:, np.arange(QUBITS) % inputs], dtype=torch.float32)
    models = {"circuit": (C._Circuit(QUBITS, LAYERS, True), angles), "circuit_product": (C._Circuit(QUBITS, LAYERS, False), angles),
              "mlp_equal": (torch.nn.Sequential(torch.nn.Linear(inputs, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1)),
                            torch.as_tensor(rows, dtype=torch.float32))}
    out = {"source": "Abbas et al. 2021, The power of quantum neural networks, Def. 3.1 and Eq. 3, for a Gaussian output of unit variance",
           "rows": int(len(rows)), "parameter_space": "uniform on [-1, 1]^d", "interval": "pointwise 95% bootstrap over the parameter draws", "models": {}}
    for key, (model, data) in models.items():
        matrices = A.fisher_matrices_regression(model, data, FISHER_DRAWS, 0)
        out["models"][key] = A.effective_dimensions(matrices, FISHER_COUNTS, seed=0)
    return out


# ----------------------------------------------------------------------------
# One training draw
# ----------------------------------------------------------------------------
def run_every_stage(x, closure, forcing, steps, dt, every):
    """The reduced model with the closure evaluated at every stage of the time step, for the check of the coupling."""
    f = lambda state: L.reduced_tendency(state, closure(state), forcing)
    out = [x.copy()]
    for index in range(1, steps + 1):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if index % every == 0:
            out.append(x.copy())
    return np.stack(out)


def run_draw(draw, with_checker):
    started = time.perf_counter()
    torch.set_num_threads(1)
    tests = {forcing: truth(forcing) for forcing in FORCINGS}
    series = {forcing: training_series(forcing, draw) for forcing in FORCINGS}
    step = round(TRAIN_INTERVAL / DT_MODEL)
    record = {"deterministic": {}, "reference": {}, "stochastic": {}, "noise": {}, "diagnostics": {}, "geometry": {}, "checks": {}}
    arrays = {}
    for name, offsets in INPUTS.items():
        x, u, groups = rows_of(*series[F_TRAIN], offsets, step)
        fitted, record["deterministic"][name] = {}, {}
        for model in closures(len(offsets)):
            _, fit_s, quantum_fit_s = A.timed(model.fit, x, u, groups, draw)
            test_rows = rows_of(tests[F_TRAIN]["X"], tests[F_TRAIN]["U"], offsets, round(TRAIN_INTERVAL / SAVE_INTERVAL))[0]
            _, predict_s, quantum_predict_s = A.timed(model.predict, test_rows)
            best = min(model.extra["validation_mse"].values()) if model.extra["validation_mse"] else None
            entry = {"parameters": int(model.extra["parameters"]), "setting": float(model.setting),
                     "setting_at_edge_of_grid": bool(model.extra["setting_at_edge_of_grid"]),
                     "validation_r2": None if best is None else float(100.0 * (1.0 - best / u.var())),
                     "validation_mse": dict(model.extra["validation_mse"]),  # by setting; added after the reported run, whose parts lack it
                     "train_r2": float(100.0 * (1.0 - np.mean((model.predict(x) - u) ** 2) / u.var())),
                     "fit_s": fit_s, "quantum_fit_s": quantum_fit_s, "predict_s": predict_s, "quantum_predict_s": quantum_predict_s, "by_forcing": {}}
            histograms, errors, examples = [], [], []
            for forcing in FORCINGS:
                scores, extra = online(model.predict, tests[forcing], forcing, offsets)
                entry["by_forcing"][tag(forcing)] = dict(offline(model, tests[forcing], offsets), **scores)
                histograms.append(extra["histogram"]), errors.append(extra["error"]), examples.append(extra["example"])
                if forcing == F_TRAIN:
                    arrays[f"error_first_{name}_{model.key}"] = extra["error_first"]
            arrays[f"hist_{name}_{model.key}"], arrays[f"error_{name}_{model.key}"] = np.stack(histograms), np.stack(errors)
            if draw == 0:
                arrays[f"example_{name}_{model.key}"] = np.stack(examples)
            if name == "local":
                arrays[f"curve_{model.key}"] = model.predict(GRID[:, None])
            fitted[model.key], record["deterministic"][name][model.key] = model, entry
            here = entry["by_forcing"][tag(F_TRAIN)]
            log(f"draw {draw} {name:7s} {model.key:15s} fit {fit_s:6.1f}s  R2 {here['r2']:.2f}  valid {here['valid_time']:.3f}  "
                f"Hellinger {here['hellinger']:.4f}  setting {model.setting}")

        # the cost of leaving the training climate, measured against a wide MLP that was trained in the test climate
        record["reference"][name], histograms = {}, []
        for forcing in FORCINGS:
            if forcing == F_TRAIN:
                reference = fitted["mlp_wide"]
            else:
                reference = C.Mlp((32, 32), "mlp_wide", "").fit(*rows_of(*series[forcing], offsets, step), draw)
            scores, extra = online(reference.predict, tests[forcing], forcing, offsets)
            record["reference"][name][tag(forcing)] = dict(offline(reference, tests[forcing], offsets), **scores)
            histograms.append(extra["histogram"])
        arrays[f"hist_reference_{name}"] = np.stack(histograms)
        log(f"draw {draw} {name:7s} references trained at each test forcing done")

        # shots and noise, in the training climate
        noise = {key: residual_noise(fitted[key], *series[F_TRAIN], offsets) for key in ("circuit", "mlp_equal", "cubic")}
        record["noise"][name], record["stochastic"][name] = noise, {}
        test = tests[F_TRAIN]
        sample = rows_of(test["X"], test["U"], offsets, round(TRAIN_INTERVAL / SAVE_INTERVAL))[0]
        one_shot = float(np.sqrt(fitted["circuit"].shot_variance(sample).mean()))
        for index, (variant, make) in enumerate(variants(fitted, noise).items()):
            scores, extra = online(make(np.random.default_rng([draw, index, 0])), test, F_TRAIN, offsets)
            spread_scores, error, spread = ensemble(lambda: make(np.random.default_rng([draw, index, 1])), test, offsets)
            kind, _, shots = variant.partition("_")
            deviation = one_shot / math.sqrt(int(shots)) if kind in ("shots", "gaussian") else noise[{"white": "circuit", "red": "circuit"}.get(variant, variant[:-4])]["residual_deviation"]
            record["stochastic"][name][variant] = dict(scores, **spread_scores, noise_deviation=float(deviation))
            arrays[f"hist_{name}_{variant}"], arrays[f"ensemble_error_{name}_{variant}"], arrays[f"ensemble_spread_{name}_{variant}"] = extra["histogram"], error, spread
        log(f"draw {draw} {name:7s} shots and noise done: 1 shot {record['stochastic'][name]['shots_1']['valid_time']:.3f}, "
            f"1,000 shots {record['stochastic'][name]['shots_1000']['valid_time']:.3f}, red noise {record['stochastic'][name]['red']['valid_time']:.3f}")

        if with_checker and draw in DIAGNOSTIC_DRAWS:
            try:  # a failure here must not cost the scores of the draw; it is recorded and reported by the merge
                record["diagnostics"][name], record["geometry"][name] = diagnostics(fitted, x, u, draw)
                log(f"draw {draw} {name:7s} checker diagnostics done")
            except Exception as problem:  # noqa: BLE001
                record.setdefault("diagnostics_error", {})[name] = repr(problem)
                log(f"draw {draw} {name:7s} CHECKER DIAGNOSTICS FAILED: {problem!r}")
        if draw == 0:
            arrays[f"fisher_rows_{name}"] = ((x - x.mean(0)) / x.std(0))[np.random.default_rng(0).choice(len(x), FISHER_ROWS, replace=False)]
            check = record["checks"]
            for key in GATE:  # the NumPy evaluation of the trained circuit against the gate-by-gate simulator
                model = fitted[key]
                angles = torch.as_tensor(model._angles(model._standardized(x[:256])), dtype=torch.float32)
                with torch.no_grad():
                    gap = float(np.abs(model.features(x[:256]) - model.model.gate_by_gate(angles).numpy()).max())
                check["fast_evaluation_against_gate_by_gate"] = max(gap, check.get("fast_evaluation_against_gate_by_gate", 0.0))
            if name == "local":  # the closure called once per step against the closure called at every stage
                cubic, reference = fitted["cubic"], test["X"]
                closure = C.with_stencil(cubic.predict, offsets)
                run = run_every_stage(reference[0], closure, F_TRAIN, round(TEST_TIME / DT_MODEL), DT_MODEL, round(SAVE_INTERVAL / DT_MODEL))
                horizon, start = round(FORECAST_HORIZON / SAVE_INTERVAL) + 1, round(CLIMATE_FROM / SAVE_INTERVAL)
                low, high = histogram_range(test)
                once = record["deterministic"]["local"]["cubic"]["by_forcing"][tag(F_TRAIN)]
                check["closure_once_per_step_against_every_stage"] = {
                    "model": "cubic polynomial of X_k", "valid_time": [once["valid_time"], float(L.valid_time(run[:horizon], reference[:horizon], float(reference.std()), THRESHOLD, SAVE_INTERVAL).mean())],
                    "hellinger": [once["hellinger"], L.hellinger(run[start:], reference[start:], BINS, low, high)]}
    record["seconds"] = time.perf_counter() - started
    return record, arrays


# ----------------------------------------------------------------------------
# Parts and their merge
# ----------------------------------------------------------------------------
def save_part(folder, draw, record, arrays):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"draw_{draw}.json").write_text(json.dumps(A.rounded(record, 12)), encoding="utf-8")
    np.savez_compressed(folder / f"draw_{draw}.npz", **arrays)


def stacked(records):
    """One nested dictionary whose leaves are lists over the draws; a key that some draws lack is left out."""
    first = records[0]
    if isinstance(first, dict):
        return {key: stacked([r[key] for r in records]) for key in first if all(isinstance(r, dict) and key in r for r in records)}
    return list(records)


def stat(values):
    values = np.array([np.nan if v is None else v for v in values], dtype=float)
    return {"mean": float(np.nanmean(values)), "std": float(np.nanstd(values))}


def paired(a, b):
    """Mean paired difference a - b over the draws with a two-sided 95% interval from Student's t."""
    from scipy.stats import t as student

    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    spread = float(difference.std(ddof=1))
    return {"mean": float(difference.mean()), "ci95": float(student.ppf(0.975, len(difference) - 1) * spread / math.sqrt(len(difference))), "count": int(len(difference))}


def baselines():
    """Per forcing: statistics of the full model, the reduced model without a closure, and the full model restarted with unknown fast variables."""
    out, arrays = {}, {"truth_hist": [], "truth_edges": [], "truth_example": [], "truth_conditional": []}
    edges = np.linspace(-14.0, 22.0, 37)
    for forcing in FORCINGS:
        test = truth(forcing)
        X, U = test["X"], test["U"]
        scale = float(X.std())
        start, horizon = round(CLIMATE_FROM / SAVE_INTERVAL), round(FORECAST_HORIZON / SAVE_INTERVAL) + 1
        low, high = histogram_range(test)
        none, _ = online(lambda rows: np.zeros(len(rows)), test, forcing, (0,))
        half = TEST_MEMBERS // 2
        restart = L.valid_time(test["restart"][:horizon], X[:horizon], scale, THRESHOLD, SAVE_INTERVAL)
        memory = L.autocorrelation(X, [round(10.0 / SAVE_INTERVAL)])[0]  # near zero in a chaotic regime, large in a regular one
        out[tag(forcing)] = {"x_mean": float(X.mean()), "x_std": scale, "x_min": float(X.min()), "x_max": float(X.max()),
                             "u_mean": float(U.mean()), "u_std": float(U.std()), "autocorrelation_after_10_time_units": float(memory),
                             "hellinger_of_two_halves": L.hellinger(X[start:, :half], X[start:, half:], BINS, low, high),
                             "full_model_with_unknown_fast_variables_valid_time": float(restart.mean()), "no_closure": none}
        which = np.digitize(X.ravel(), edges)
        arrays["truth_conditional"].append([U.ravel()[which == i].mean() if (which == i).sum() >= 200 else np.nan for i in range(1, len(edges))])
        arrays["truth_hist"].append(histogram(X[start:], low, high)), arrays["truth_edges"].append(np.linspace(low, high, BINS + 1))
        arrays["truth_example"].append(X[: round(4.0 / SAVE_INTERVAL) + 1, 0, 0])
        if forcing in (F_TRAIN, FORCINGS[-1]):
            pick = np.random.default_rng(0).choice(X.size, 3000, replace=False)
            arrays[f"scatter_x_{tag(forcing)}"], arrays[f"scatter_u_{tag(forcing)}"] = X.ravel()[pick], U.ravel()[pick]
    arrays = {key: np.array(value) for key, value in arrays.items()}
    arrays["conditional_edges"] = edges
    return out, arrays


def residual_memory():
    """How fast the residual of a closure forgets, beside the first-order process that the red noise assumes.

    The red noise takes its memory from the autocorrelation of the residual after one time step,
    as the usual recipe does. The residual is smooth, so that value is close to 1 whatever its
    memory is. This check measures both on the training trajectories of the first draw, for the
    cubic closure of X_k, which needs no training run.
    """
    series = training_series(F_TRAIN, 0)
    cubic = C.Polynomial(3).fit(*rows_of(*series, INPUTS["local"], round(TRAIN_INTERVAL / DT_MODEL)), 0)
    x, u, _ = rows_of(*series, INPUTS["local"], 1)
    residual = (u - cubic.predict(x)).reshape(series[1].shape)
    residual = residual - residual.mean()
    rho = lambda lag: float(np.mean(residual[lag:] * residual[:-lag]) / np.mean(residual**2))
    lags = (1, 10, 20)
    return {"closure": "cubic polynomial of X_k", "steps": list(lags), "time_units": [lag * DT_MODEL for lag in lags],
            "autocorrelation": [rho(lag) for lag in lags], "first_order_process": [rho(1) ** lag for lag in lags]}


def contract(score, forcing, name):
    """The service every closure is asked to provide, in the checker's words, for one score at one forcing."""
    metric = {"r2": "share of the variance of the subgrid term explained on test trajectories, in percent",
              "valid_time": "mean valid time of forecasts of the reduced model, in model time units",
              "hellinger": "Hellinger distance between the distributions of X of the reduced and of the full model"}[score]
    return A.checker().l1.learning_service_contract(
        task=f"two-scale Lorenz-96: estimate the subgrid term from {INPUT_LABEL[name]}; trained at F = {tag(F_TRAIN)}, scored at F = {tag(forcing)}",
        accuracy_metric=metric,
        accuracy_estimator={"estimator": f"{TEST_MEMBERS} test trajectories of {TEST_TIME:g} time units, the same for every draw",
                            "confidence": "paired one-sided t tests over training draws"},
        accuracy_epsilon=EPSILON[score], quality_direction=DIRECTION[score],
        data_protocol={"training": f"{TRAIN_TRAJECTORIES} trajectories of the full model per draw, {TRAIN_TRAJECTORIES * TRAIN_TIMES * MODEL.K} rows",
                       "test": "trajectories generated with other seeds; no closure sees them before scoring"},
        size_axis="training rows", tuning_budget={"search": f"learning rates {list(C.RATES)} or ridge strengths {list(C.RIDGES)}, "
                                                            f"{C.FOLDS} folds grouped by trajectory"}, seeds=list(DRAWS))


def comparisons(deterministic):
    """The checker's paired comparison of each circuit with the classical closures, per input set, score, and forcing."""
    today = datetime.date.today().isoformat()
    size = TRAIN_TRAJECTORIES * TRAIN_TIMES * MODEL.K
    out = {}
    for name in INPUTS:
        out[name] = {}
        for key in GATE:
            out[name][key] = {}
            for score in EPSILON:
                out[name][key][score] = {}
                for forcing in FORCINGS:
                    def evidence(model, resources=None):
                        d = deterministic[name][model]
                        runs = {size: {"seeds": list(DRAWS), "quality": d["by_forcing"][tag(forcing)][score], **{f: d[f] for f in ("fit_s", "quantum_fit_s", "predict_s", "quantum_predict_s")}}}
                        return A.evidence(model, runs, "quality", resources)

                    declared = contract(score, forcing, name)
                    reference = evidence(key, {"qubits": QUBITS, "evidence_type": "exact state-vector simulation"})
                    others = [evidence(model) for model in COMPARATORS[key]]
                    entry = A.quality_comparison(declared, reference, others, ALPHA, today)
                    strict = dict(declared, fields=dict(declared["fields"], accuracy_epsilon=EPSILON_STRICT[score]))
                    entry["at_strict_tolerance"] = {k: v for k, v in A.quality_comparison(strict, reference, others, ALPHA, today).items()
                                                    if k in ("status", "accuracy_epsilon", "size_status")}
                    out[name][key][score][tag(forcing)] = entry
    return out


def merge(folder, with_checker):
    parts = sorted(folder.glob("draw_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    draws = [int(p.stem.split("_")[1]) for p in parts]
    if draws != list(DRAWS):
        raise SystemExit(f"the parts cover the draws {draws}, but the study declares {list(DRAWS)}")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in parts]
    per_draw = stacked([{k: r[k] for k in ("deterministic", "reference", "stochastic", "noise")} for r in records])
    failed = {d: r["diagnostics_error"] for r, d in zip(records, draws) if r.get("diagnostics_error")}
    if failed:
        raise SystemExit(f"the checker diagnostics failed in the draws {failed}; fix the cause and re-run those draws, or merge with --no-checker")
    diagnostic = [r for r, d in zip(records, draws) if d in DIAGNOSTIC_DRAWS and len(r["diagnostics"]) == len(INPUTS)]
    truth_scores, truth_arrays = baselines()

    differences = {}
    for name in INPUTS:
        differences[name] = {}
        for key in GATE:
            differences[name][key] = {}
            for other in [k for k in ORDER if k != key]:
                differences[name][key][other] = {
                    score: {tag(f): paired(per_draw["deterministic"][name][key]["by_forcing"][tag(f)][score],
                                           per_draw["deterministic"][name][other]["by_forcing"][tag(f)][score]) for f in FORCINGS}
                    for score in EPSILON}
    shift = {name: {key: {score: {tag(f): paired(per_draw["deterministic"][name][key]["by_forcing"][tag(f)][score], per_draw["reference"][name][tag(f)][score])
                                  for f in FORCINGS} for score in EPSILON} for key in ORDER} for name in INPUTS}
    # what the neighbours add: the same closure on five inputs minus on X_k alone, paired over the draws
    neighbours = {key: {score: {tag(f): paired(per_draw["deterministic"]["stencil"][key]["by_forcing"][tag(f)][score],
                                               per_draw["deterministic"]["local"][key]["by_forcing"][tag(f)][score]) for f in FORCINGS}
                        for score in EPSILON} for key in ORDER}
    # does the offline score order the closures as the online scores do: rank correlations over the twelve closures
    mean_of = lambda name, key, f, score: float(np.mean(per_draw["deterministic"][name][key]["by_forcing"][tag(f)][score]))
    orders = {tag(f): {f"r2_against_{score}": A.rank_correlation([mean_of(n, k, f, "r2") for n in INPUTS for k in ORDER],
                                                                 [mean_of(n, k, f, score) for n in INPUTS for k in ORDER])
                       for score in ("valid_time", "hellinger")} for f in FORCINGS}

    arrays = dict(truth_arrays, grid=GRID, lead=np.arange(round(ENSEMBLE_TIME / SAVE_INTERVAL) + 1) * SAVE_INTERVAL,
                  example_time=np.arange(round(4.0 / SAVE_INTERVAL) + 1) * SAVE_INTERVAL)
    loaded = [np.load(folder / f"draw_{d}.npz") for d in draws]
    for key in loaded[0].files:
        if key.startswith(("example_", "fisher_rows_")):
            arrays[key] = loaded[0][key]
        else:
            arrays[key] = np.stack([part[key] for part in loaded]).astype(np.float32)

    checker = {"available": False, "note": "the quantum-advantage-checker package was not installed when this file was written"}
    if with_checker and checker_available():
        checker = {"available": True, "provenance": A.provenance(),
                   "declared": {"accuracy_epsilon": EPSILON, "accuracy_epsilon_strict": EPSILON_STRICT, "alpha": ALPHA, "quality_direction": DIRECTION,
                                "g_threshold_share_of_sqrt_rows": G_SHARE, "regularization": A.REGULARIZATION, "ridge_alpha": A.RIDGE_ALPHA,
                                "max_training_error": A.MAX_TRAINING_ERROR, "comparators": {k: list(v) for k, v in COMPARATORS.items()}},
                   "diagnostic_draws": [d for d in draws if d in DIAGNOSTIC_DRAWS],
                   "diagnostics": stacked([r["diagnostics"] for r in diagnostic]) if diagnostic else {},
                   "geometry": {name: [r["geometry"][name] for r in diagnostic] for name in INPUTS} if diagnostic else {},
                   "fisher": {name: fisher(arrays[f"fisher_rows_{name}"]) for name in INPUTS},
                   "comparisons": comparisons(per_draw["deterministic"])}
        if diagnostic:  # does a read-out with more capacity explain more of U: rank correlation over the twelve closures
            pairs = [(name, key) for name in INPUTS for key in ORDER]
            checker["capacity_against_offline_score"] = A.rank_correlation(
                [float(np.mean(checker["diagnostics"][name][key]["normalized_effective_dimension"])) for name, key in pairs],
                [mean_of(name, key, F_TRAIN, "r2") for name, key in pairs])
    arrays = {key: value for key, value in arrays.items() if not key.startswith("fisher_rows_")}

    labels = {name: {m.key: m.label for m in closures(len(offsets))} for name, offsets in INPUTS.items()}
    result = {
        "paper": ["Pastori, Grundner, Eyring, Schwabe (2026), Quantum neural networks for cloud cover parameterizations in climate models.",
                  "Test bed: Lorenz (1996), Predictability: a problem partly solved, in the configuration of Arnold, Moroz, Palmer (2013), "
                  "Stochastic parametrisations and model uncertainty in the Lorenz '96 system, whose cubic closure and red noise are the usual "
                  "closures of this model; that article builds on Wilks (2005)."],
        "what_is_simulated": (
            f"The two-scale Lorenz-96 model with {MODEL.K} slow and {MODEL.K * MODEL.J} fast variables is the truth. A closure estimates the term "
            "that the fast variables supply from the slow variables alone, and the reduced model runs with it. The circuits "
            f"({QUBITS} qubits, {LAYERS} re-uploading layers) are simulated exactly as state vectors; with shots, measurement outcomes are "
            "sampled from the exact distribution, without device noise. Everything else is classical numerics."),
        "metrics": {
            "setup": {
                "slow_variables": MODEL.K, "fast_variables_per_slow": MODEL.J, "h": MODEL.h, "b": MODEL.b, "c": MODEL.c,
                "training_forcing": F_TRAIN, "test_forcings": list(FORCINGS), "time_step_full_model": DT_TRUTH, "time_step_reduced_model": DT_MODEL,
                "inputs": {name: {"offsets": list(offsets), "label": INPUT_LABEL[name]} for name, offsets in INPUTS.items()},
                "training_draws": list(DRAWS), "training_trajectories": TRAIN_TRAJECTORIES, "training_rows": TRAIN_TRAJECTORIES * TRAIN_TIMES * MODEL.K,
                "training_interval": TRAIN_INTERVAL, "test_trajectories": TEST_MEMBERS, "test_time": TEST_TIME, "forecast_horizon": FORECAST_HORIZON,
                "climate_from": CLIMATE_FROM, "valid_time_threshold": THRESHOLD, "qubits": QUBITS, "layers": LAYERS, "shots": list(SHOTS),
                "ensemble_starts": ENSEMBLE_STARTS, "ensemble_members": ENSEMBLE_MEMBERS, "spread_window": list(SPREAD_WINDOW),
                "reliable_spread_to_error": math.sqrt(ENSEMBLE_MEMBERS / (ENSEMBLE_MEMBERS + 1)),
                "epochs": C.EPOCHS, "batch": C.BATCH, "learning_rates": list(C.RATES), "ridge_strengths": list(C.RIDGES), "folds": C.FOLDS,
                "closure_coupling": "called once per time step and held over the four Runge-Kutta stages",
            },
            "order": list(ORDER), "gate_models": list(GATE), "variants": list(VARIANTS),
            "labels": labels, "variant_labels": {v: variant_label(v) for v in VARIANTS},
            "truth": truth_scores, "per_draw": per_draw, "paired_differences": differences, "cost_of_leaving_the_training_climate": shift,
            "gain_from_the_neighbours": neighbours, "rank_correlation_of_offline_and_online_scores": orders,
            "checker": checker, "checks": dict(records[0]["checks"], residual_memory=residual_memory()),
        },
        "runtime_seconds": float(sum(r["seconds"] for r in records)), "processes": len(parts),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{NAME}.json").write_text(json.dumps(A.rounded(result, 6), indent=1), encoding="utf-8")
    np.savez_compressed(OUT / f"{NAME}.npz", **arrays)
    log(f"wrote {OUT / (NAME + '.json')} and its arrays")


# ----------------------------------------------------------------------------
# Against the published closure, and forecasts as fields
# ----------------------------------------------------------------------------
PUBLISHED = {
    "source": "Arnold, Moroz, Palmer (2013), Stochastic parametrisations and model uncertainty in the Lorenz '96 system, Phil. Trans. R. Soc. A 371, "
              "20110479: the cubic fits printed in Figure 2 and the additive AR(1) noise of Table 2, read from the authors' preprint",
    "note": "Table 3 of the preprint prints b2 = -0.136 for c = 10 where Figure 2 prints -0.0136; the value of the figure is used.",
    # b0..b3 of U = b0 + b1 X + b2 X^2 + b3 X^3, and the lag-one autocorrelation and standard deviation of what the cubic leaves
    "by_c": {"10": {"cubic": [0.341, 1.30, -0.0136, -0.00235], "lag_one": 0.986, "deviation": 1.99},
             "4": {"cubic": [-0.198, 0.575, -0.00550, -0.000223], "lag_one": 0.993, "deviation": 2.12}},
}
PUBLISHED_TRAJECTORIES, PUBLISHED_TIME, PUBLISHED_LAGS = 64, 20.0, 10
TARGETS = {"over_one_step": "the tendency over one forecast step (eq. 3.3 of the article)", "instantaneous": "the subgrid term at one instant (this study)"}
FIELD_INPUTS, FIELD_CLOSURES, FIELD_TIME = "stencil", ("circuit", "mlp_equal", "cubic"), 4.0


def cubic_closure(b):
    """U = b0 + b1 X + b2 X^2 + b3 X^3 as a closure of X_k alone."""
    b = [float(v) for v in b]
    return lambda rows: b[0] + rows[:, 0] * (b[1] + rows[:, 0] * (b[2] + rows[:, 0] * b[3]))


def cubic_fit(X, target, lags):
    """Least-squares cubic of ``target`` in X, as the article fits it, and what it leaves: size, memory, share explained."""
    b = np.polyfit(X.ravel(), target.ravel(), 3)[::-1]
    residual = target - cubic_closure(b)(X.reshape(-1, 1)).reshape(X.shape)
    residual = residual - residual.mean()
    variance = float(np.mean(residual**2))
    rho = [float(np.mean(residual[lag:] * residual[:-lag]) / variance) for lag in range(1, lags + 1)]
    return {"cubic": [float(v) for v in b], "deviation": math.sqrt(variance), "lag_one": rho[0], "autocorrelation": rho,
            "r2": float(100.0 * (1.0 - variance / target.var()))}


def published():
    """The full model against the closure that was published for it, and what the published target changes.

    Arnold et al. (2013) fit a cubic in X_k to the subgrid tendency estimated from the series of X
    over one forecast step, and print its coefficients for two ratios of the time scales. Part 1
    fits the same cubic to trajectories of this repository's model: a model that differed from
    theirs would not return their coefficients. Part 2: the study trains every closure on the
    subgrid term at one instant instead. The cubic fitted each way and the published cubic are
    run inside the reduced model of the study, on its test trajectories at every forcing. No
    circuit and no network is involved, and nothing is chosen here.
    """
    started = time.perf_counter()
    every = round(DT_MODEL / DT_TRUTH)
    reproduced, arrays = {}, {}
    for index, (name, values) in enumerate(PUBLISHED["by_c"].items()):
        p = dataclasses.replace(MODEL, c=float(name))
        x, y = L.spin_up(PUBLISHED_TRAJECTORIES, F_TRAIN, SPIN_UP, DT_TRUTH, p, seed=900 + index)
        X, U, _, _ = L.truth_run(x, y, F_TRAIN, round(PUBLISHED_TIME / DT_TRUTH), DT_TRUTH, every, p)
        targets = {"over_one_step": L.tendency_over_step(X, F_TRAIN, DT_MODEL), "instantaneous": U[:-1]}
        X = X[:-1]
        entry = {"rows": int(X.size), "x_min": float(X.min()), "x_max": float(X.max()), "x_std": float(X.std()),
                 "correlation_of_the_two_targets": float(np.corrcoef(targets["over_one_step"].ravel(), targets["instantaneous"].ravel())[0, 1]),
                 "rms_difference_of_the_two_targets": float(np.sqrt(np.mean((targets["over_one_step"] - targets["instantaneous"]) ** 2)))}
        theirs = cubic_closure(values["cubic"])(X.reshape(-1, 1))
        for key, target in targets.items():
            fit = cubic_fit(X, target, PUBLISHED_LAGS)
            ours = cubic_closure(fit["cubic"])(X.reshape(-1, 1))
            fit["target_std"] = float(target.std())
            fit["rms_from_the_published_cubic"] = float(np.sqrt(np.mean((ours - theirs) ** 2)))  # over the states the model visits
            entry[key] = fit
        reproduced[name] = entry
        pick = np.random.default_rng(index).choice(X.size, 4000, replace=False)
        arrays[f"scatter_x_{name}"] = X.ravel()[pick]
        for key, target in targets.items():
            arrays[f"scatter_{key}_{name}"] = target.ravel()[pick]
        log(f"c = {name}: cubic over one step {np.round(entry['over_one_step']['cubic'], 5).tolist()}, published {values['cubic']}; "
            f"at one instant {np.round(entry['instantaneous']['cubic'], 5).tolist()}")

    # inside the reduced model of the study (c = 10), on its test trajectories
    ours = reproduced[tag(MODEL.c)]
    candidates = {"published": PUBLISHED["by_c"][tag(MODEL.c)]["cubic"], "over_one_step": ours["over_one_step"]["cubic"], "instantaneous": ours["instantaneous"]["cubic"]}
    inside = {}
    for key, b in candidates.items():
        inside[key], errors, examples = {"cubic": [float(v) for v in b], "by_forcing": {}}, [], []
        for forcing in FORCINGS:
            test = truth(forcing)
            scores, extra = online(cubic_closure(b), test, forcing, INPUTS["local"])
            rows, u, _ = rows_of(test["X"], test["U"], INPUTS["local"], round(TRAIN_INTERVAL / SAVE_INTERVAL))
            scores["r2_of_the_instantaneous_term"] = float(100.0 * (1.0 - np.mean((cubic_closure(b)(rows) - u) ** 2) / u.var()))
            inside[key]["by_forcing"][tag(forcing)] = scores
            errors.append(extra["error"]), examples.append(extra["example"])
        arrays[f"error_{key}"], arrays[f"example_{key}"] = np.stack(errors), np.stack(examples)
        here = inside[key]["by_forcing"][tag(F_TRAIN)]
        log(f"cubic, {key:14s} at F = {tag(F_TRAIN)}: valid {here['valid_time']:.3f}  Hellinger {here['hellinger']:.4f}  blown {here['blown']:.2f}")
    arrays["lead"] = np.arange(round(ENSEMBLE_TIME / SAVE_INTERVAL) + 1) * SAVE_INTERVAL
    arrays["example_time"] = np.arange(round(4.0 / SAVE_INTERVAL) + 1) * SAVE_INTERVAL
    arrays["truth_example"] = np.stack([truth(forcing)["X"][: round(4.0 / SAVE_INTERVAL) + 1, 0, 0] for forcing in FORCINGS])

    result = {
        "paper": [PUBLISHED["source"] + "."],
        "what_is_simulated": "Classical numerics only: the two-scale Lorenz-96 model, cubic closures fitted by least squares, and the reduced model "
                             "of the study with each of them. No circuit and no network is involved.",
        "metrics": {
            "setup": {"slow_variables": MODEL.K, "fast_variables_per_slow": MODEL.J, "h": MODEL.h, "b": MODEL.b, "forcing": F_TRAIN,
                      "time_scale_ratios": [float(name) for name in PUBLISHED["by_c"]], "study_time_scale_ratio": MODEL.c,
                      "trajectories": PUBLISHED_TRAJECTORIES, "time_units": PUBLISHED_TIME, "time_step_full_model": DT_TRUTH,
                      "forecast_step": DT_MODEL, "lags": PUBLISHED_LAGS, "test_forcings": list(FORCINGS), "targets": TARGETS},
            "published": PUBLISHED, "reproduced": reproduced, "inside_the_reduced_model": inside,
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{NAME}_published.json").write_text(json.dumps(A.rounded(result, 6), indent=1), encoding="utf-8")
    np.savez_compressed(OUT / f"{NAME}_published.npz", **{key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()})
    log(f"wrote {OUT / (NAME + '_published.json')} and its arrays")


def fields():
    """Forecasts of the first training draw as fields X_k(t), for the figure that sets each beside the full model.

    A draw saves one variable of one forecast per closure and not the trained closures. The
    closures shown are therefore fitted again here: on the training rows of the first draw, with
    the seed of that draw and the setting its cross-validation chose, which is read from the
    result file. That is the fit the draw made last, so it gives the same closure. The check is
    the forecast: its first variable is compared with the one the draw saved.
    """
    started = time.perf_counter()
    torch.set_num_threads(1)
    study = json.loads((OUT / f"{NAME}.json").read_text(encoding="utf-8"))["metrics"]
    saved = np.load(OUT / f"{NAME}.npz")
    offsets = INPUTS[FIELD_INPUTS]
    x, u, _ = rows_of(*training_series(F_TRAIN, 0), offsets, round(TRAIN_INTERVAL / DT_MODEL))
    times, every = round(FIELD_TIME / SAVE_INTERVAL) + 1, round(SAVE_INTERVAL / DT_MODEL)
    record, arrays = {}, {"time": np.arange(times) * SAVE_INTERVAL}
    tests = {forcing: truth(forcing) for forcing in (F_TRAIN, FORCINGS[-1])}
    for forcing, test in tests.items():
        arrays[f"truth_{tag(forcing)}"] = test["X"][:times, 0]
    for model in closures(len(offsets)):
        if model.key not in FIELD_CLOSURES:
            continue
        model.setting = study["per_draw"]["deterministic"][FIELD_INPUTS][model.key]["setting"][0]
        model._fit_once(np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64), model.setting, 0)
        record[model.key] = {"setting": float(model.setting), "largest_difference_from_the_saved_forecast": {}, "valid_time_of_this_forecast": {}}
        for forcing, test in tests.items():
            reference = test["X"]
            run, _ = L.reduced_run(reference[0], C.with_stencil(model.predict, offsets), forcing, round(FIELD_TIME / DT_MODEL), DT_MODEL, every)
            before = saved[f"example_{FIELD_INPUTS}_{model.key}"][FORCINGS.index(forcing)]
            valid = L.valid_time(run[:, :1], reference[:times, :1], float(reference.std()), THRESHOLD, SAVE_INTERVAL)[0]
            record[model.key]["largest_difference_from_the_saved_forecast"][tag(forcing)] = float(np.nanmax(np.abs(run[:, 0, 0] - before)))
            record[model.key]["valid_time_of_this_forecast"][tag(forcing)] = float(valid)
            arrays[f"field_{tag(forcing)}_{model.key}"] = run[:, 0]
        log(f"{model.key:10s} fitted again; largest difference from the saved forecast {record[model.key]['largest_difference_from_the_saved_forecast']}")
    result = {"what": "Forecasts of the reduced model as fields X_k(t): first test trajectory, first training draw, closures fitted again with the "
                      "setting and the seed of that draw.",
              "inputs": FIELD_INPUTS, "input_label": INPUT_LABEL[FIELD_INPUTS], "forcings": [float(f) for f in tests], "time_units": FIELD_TIME,
              "save_interval": SAVE_INTERVAL, "valid_time_threshold": THRESHOLD, "std_of_x": {tag(f): float(t["X"].std()) for f, t in tests.items()},
              "closures": record, "runtime_seconds": time.perf_counter() - started}
    (OUT / f"{NAME}_fields.json").write_text(json.dumps(A.rounded(result, 9), indent=1), encoding="utf-8")
    np.savez_compressed(OUT / f"{NAME}_fields.npz", **{key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()})
    log(f"wrote {OUT / (NAME + '_fields.json')} and its arrays")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--truth", action="store_true", help="generate the test trajectories of every forcing and stop")
    parser.add_argument("--forcings", type=float, nargs="+", default=list(FORCINGS), help="with --truth: only these forcings")
    parser.add_argument("--draws", type=int, nargs="+", help="run only these training draws and save them as parts")
    parser.add_argument("--merge", action="store_true", help="combine the parts of all draws into the result file")
    parser.add_argument("--parts", default=str(CACHE / "parts"), help="folder of the parts")
    parser.add_argument("--no-checker", action="store_true", help="leave out the part that needs the quantum-advantage-checker package")
    parser.add_argument("--published", action="store_true", help="compare the model with the closure published for it, and stop")
    parser.add_argument("--fields", action="store_true", help="after --merge: save forecasts of the first draw as fields for the map figure, and stop")
    args = parser.parse_args()
    with_checker = not args.no_checker and checker_available()
    folder = pathlib.Path(args.parts)
    if args.truth:
        for forcing in args.forcings:
            truth(forcing)
        return
    if args.published or args.fields:
        if args.published:
            published()
        if args.fields:
            fields()
        return
    if not args.merge:
        for draw in args.draws if args.draws is not None else DRAWS:
            record, arrays = run_draw(draw, with_checker)
            save_part(folder, draw, record, arrays)
            log(f"draw {draw} done in {record['seconds'] / 60:.1f} minutes")
    if args.merge or args.draws is None:
        merge(folder, with_checker)


if __name__ == "__main__":
    main()
