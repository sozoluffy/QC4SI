"""Paired Lorenz-96 pilots for training target, input encoding and closure memory.

Run ``python benchmarks/climate/lorenz96_followups.py --workers 3`` from the
repository root. The full model supplies the training targets and independent
reference trajectories. Saved forecasts use the reduced RK4 map with the
closure fixed over each step, as in parameterization_lorenz96.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import os
import time

import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch import nn

from parameterization_lorenz96 import (
    OUT, CACHE, DT_TRUTH, DT_MODEL, FORECAST_HORIZON, F_TRAIN,
    INPUTS, PUBLISHED, SAVE_INTERVAL, SPIN_UP, THRESHOLD, cubic_closure,
    histogram_range, log,
)
from qc4eo import closures as C
from qc4eo import lorenz96 as L


OFFSETS = INPUTS["stencil"]
QUBITS, LAYERS = 5, 3
EPOCHS, CIRCUIT_EPOCHS = 70, 45
TRAIN_MEMBERS, TEST_MEMBERS = 16, 48
TRAIN_TIME, TEST_TIME = 8.0, 16.0
ROW_STRIDE = round(0.25 / DT_MODEL)
SAVE_STRIDE = round(SAVE_INTERVAL / DT_MODEL)
CLIMATE_START = round(4.0 / SAVE_INTERVAL)
FIELD_ROWS = round(4.0 / SAVE_INTERVAL) + 1
LAGS = (0, 4, 10, 20, 40)
ACF_LAGS = (1, 2, 4, 8, 12, 20)
ROLLOUT_STEPS = 20
REFINE_UPDATES = 64
PHASE_LIMIT = 1.0
TARGETS = {"instant": "Instantaneous", "step": "Arnold one-step"}
CASES = {
    "encoding": [(10, f) for f in (12, 16, 20, 24, 28)],
    "memory": [(c, f) for c in (10, 4) for f in (20, 12)],
}


def bounded(z):
    return (2.0 / np.pi) * np.arctan(z)


class PilotCircuit(C._Circuit):
    """The original circuit with optional phase limits and exact product evaluation."""

    def __init__(self, entangled, limited):
        super().__init__(QUBITS, LAYERS, entangled)
        self.limited = limited

    def phase_scales(self):
        if self.limited:
            return PHASE_LIMIT * torch.tanh(self.scale)
        return self.scale

    def expectations(self, angles):
        scale = self.phase_scales()
        if self.entangling:
            return C.circuit_expectations(self.theta, scale, self.source, self.signs, angles)
        x, y, z = torch.zeros_like(angles), torch.zeros_like(angles), torch.ones_like(angles)
        for theta, layer_scale in zip(self.theta, scale):
            angle = layer_scale * angles + theta[:, 0]
            co, si = torch.cos(angle), torch.sin(angle)
            x, z = co * x + si * z, co * z - si * x
            co, si = torch.cos(theta[:, 1]), torch.sin(theta[:, 1])
            x, y = co * x - si * y, si * x + co * y
        return z


class Circuit(C.Circuit):
    def __init__(self, entangled, limited):
        super().__init__(QUBITS, LAYERS, entangled)
        self.limited = limited
        self.label = "Entangled circuit" if entangled else "Product circuit"
        self.label += " · bounded angles" if limited else " · linear angles"
        self.key += "_bounded" if limited else "_linear"

    def _angles(self, z):
        return super()._angles(bounded(z) if self.limited else z)

    def _train(self, z, t, setting, seed):
        torch.manual_seed(seed)
        self.model = C.train_regression(PilotCircuit(self.entangling, self.limited), self._angles(z),
                                        t, CIRCUIT_EPOCHS, setting, C.BATCH, seed)
        self._export()
        self.scales = self.model.phase_scales().detach().double().numpy().copy()
        self.extra["parameters"] = C.count_parameters(self.model)
        with torch.no_grad():
            z_check = z[:32]
            simulated = self.model(torch.as_tensor(self._angles(z_check), dtype=torch.float32)).numpy()[:, 0]
        np.testing.assert_allclose(self._output(z_check), simulated, atol=2e-5, rtol=0.0)


class Mlp(C.Mlp):
    def __init__(self, hidden, key, label, limited=False):
        super().__init__(hidden, key, label)
        self.limited = limited

    def _standardized(self, x):
        z = super()._standardized(x)
        return bounded(z) if self.limited else z

    def _train(self, z, t, setting, seed):
        torch.manual_seed(seed)
        sizes = (z.shape[1],) + self.hidden
        layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layers.extend((nn.Linear(n_in, n_out), nn.Tanh()))
        self.body, self.head = nn.Sequential(*layers), nn.Linear(sizes[-1], 1)
        self.model = C.train_regression(nn.Sequential(self.body, self.head), z, t, EPOCHS, setting, C.BATCH, seed)
        self.export()

    def export(self):
        self.weights = [(layer.weight.detach().double().numpy().T, layer.bias.detach().double().numpy())
                        for layer in self.body if isinstance(layer, nn.Linear)]
        self.readout = (self.head.weight.detach().double().numpy()[0], float(self.head.bias.detach()))
        self.extra["parameters"] = C.count_parameters(self.model)


class Fourier(C.Closure):
    """Ridge on local harmonics and pair interactions of the five input channels."""

    family = "classical"
    grid = C.RIDGES

    def __init__(self, limited):
        super().__init__()
        self.limited = limited
        self.key = "fourier_bounded" if limited else "fourier_linear"
        self.label = "Fourier ridge · bounded angles" if limited else "Fourier ridge · linear angles"

    def _features(self, z):
        angles = bounded(z) if self.limited else z
        pairs = np.triu_indices(angles.shape[1], k=1)
        inputs = np.concatenate((angles, 2 * angles, 3 * angles, angles[:, pairs[0]] + angles[:, pairs[1]],
                                 angles[:, pairs[0]] - angles[:, pairs[1]]), axis=1)
        return np.concatenate((np.sin(inputs), np.cos(inputs)), axis=1)

    def _train(self, z, t, setting, seed):
        features = self._features(z)
        self.model = Ridge(alpha=setting * len(z)).fit(features, t)
        self.extra["parameters"] = features.shape[1] + 1

    def _output(self, z):
        return self.model.predict(self._features(z))


def series(c, forcing, seed, testing):
    size, duration = (TEST_MEMBERS, TEST_TIME) if testing else (TRAIN_MEMBERS, TRAIN_TIME)
    cache = CACHE / f"followup-v1-c{c}-f{forcing}-seed{seed}-n{size}-t{duration:g}.npz"
    if not cache.exists():
        p = L.TwoScale(c=c)
        x, y = L.spin_up(size, forcing, SPIN_UP, DT_TRUTH, p, seed=seed)
        total = round(duration / DT_MODEL) + max(LAGS) + 1
        stride = round(DT_MODEL / DT_TRUTH)
        x, u, _, _ = L.truth_run(x, y, forcing, total * stride, DT_TRUTH, stride, p)
        cache.parent.mkdir(parents=True, exist_ok=True)
        scratch = cache.with_name(cache.stem + f"-{os.getpid()}.tmp.npz")
        np.savez(scratch, x=x, u=u)
        os.replace(scratch, cache)
    with np.load(cache) as data:
        return data["x"], data["u"]


def select_rows(x, u, lags):
    indices = np.arange(max(LAGS), len(x), ROW_STRIDE)
    features = np.concatenate([L.stencil(x[indices - lag], OFFSETS) for lag in lags], axis=-1)
    groups = np.broadcast_to(np.arange(x.shape[1])[None, :, None], u[indices].shape)
    return features.reshape(-1, features.shape[-1]), u[indices].ravel(), groups.ravel()


def score(predict, lags, reference, forcing, target_name):
    x, u = reference
    first = max(LAGS)
    full = x[first : first + round(TEST_TIME / DT_MODEL) + 1 : SAVE_STRIDE]
    history = list(x[:first])

    def closure(state):
        history.append(state.copy())
        features = np.concatenate([L.stencil(history[-1 - lag], OFFSETS) for lag in lags], axis=-1)
        del history[:-max(LAGS)]
        return predict(features.reshape(-1, features.shape[-1])).reshape(state.shape)

    forecast, blown = L.reduced_run(full[0], closure, forcing, round(TEST_TIME / DT_MODEL), DT_MODEL, SAVE_STRIDE)
    scale = float(full.std())
    upper = round(FORECAST_HORIZON / SAVE_INTERVAL) + 1
    valid = L.valid_time(forecast[:upper], full[:upper], scale, THRESHOLD, SAVE_INTERVAL)
    climate, full_climate = forecast[CLIMATE_START:], full[CLIMATE_START:]
    low, high = histogram_range({"X": full})
    climate_difference = L.hellinger(climate, full_climate, low=low, high=high)
    acf, full_acf = L.autocorrelation(climate, ACF_LAGS), L.autocorrelation(full_climate, ACF_LAGS)
    acf_rmse = float(np.sqrt(np.mean((acf - full_acf) ** 2))) if np.isfinite(acf).all() else None
    with np.errstate(invalid="ignore"):
        errors = ((forecast[:FIELD_ROWS] - full[:FIELD_ROWS]) / scale) ** 2
        count = np.isfinite(errors).sum((1, 2))
        rmse = np.sqrt(np.divide(np.nansum(errors, axis=(1, 2)), count,
                                out=np.full(len(errors), np.nan), where=count > 0))
    x_rows, u_rows, _ = select_rows(x[:-1], u[:-1], lags)
    pred = predict(x_rows)
    summary = {"valid_time": float(valid.mean()), "hellinger": climate_difference, "blown": float(blown.mean()),
               "autocorrelation_rmse": acf_rmse, "r2_instant": float(100.0 * (1.0 - np.mean((pred - u_rows) ** 2) / u_rows.var()))}
    if target_name == "step":
        target = L.tendency_over_step(x, forcing, DT_MODEL)
        _, u_step, _ = select_rows(x[:-1], target, lags)
        summary["r2_target"] = float(100.0 * (1.0 - np.mean((pred - u_step) ** 2) / u_step.var()))
    else:
        summary["r2_target"] = summary["r2_instant"]
    return summary, full[:FIELD_ROWS, 0], forecast[:FIELD_ROWS, 0], rmse, acf, full_acf


def fit(model, x, u, groups, seed, rate=None):
    if rate is None:
        return model.fit(x, u, groups, seed)
    model.setting = rate
    model._fit_once(x, u, rate, seed)
    return model


def stencil_tensor(x):
    return torch.stack([torch.roll(x, -offset, dims=-1) for offset in OFFSETS], dim=-1)


def rk4_tensor(x, u, forcing):
    def tendency(state):
        return -torch.roll(state, 1, -1) * (torch.roll(state, 2, -1) - torch.roll(state, -1, -1)) - state + forcing - u

    k1 = tendency(x)
    k2 = tendency(x + 0.5 * DT_MODEL * k1)
    k3 = tendency(x + 0.5 * DT_MODEL * k2)
    k4 = tendency(x + DT_MODEL * k3)
    return x + DT_MODEL / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def refine(model, x, u, lags, seed, rollout):
    """Paired extra updates with a fixed amount of identical trajectory windows."""
    copy_model = copy.deepcopy(model)
    if isinstance(model, Mlp):
        network = copy_model.model
    else:
        network = nn.Linear(len(OFFSETS) * len(lags), 1)
        with torch.no_grad():
            network.weight.copy_(torch.as_tensor(model.model.coef_))
            network.bias.fill_(model.model.intercept_)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0008)
    centre = torch.as_tensor(model.centre, dtype=torch.float32)
    spread = torch.as_tensor(model.spread, dtype=torch.float32)
    states = torch.as_tensor(x, dtype=torch.float32)
    targets = torch.as_tensor(u, dtype=torch.float32)
    np.testing.assert_allclose(rk4_tensor(states[0], targets[0], F_TRAIN).numpy(),
                               L.reduced_step(x[0], u[0], F_TRAIN, DT_MODEL), atol=4e-6, rtol=1e-7)
    rng = np.random.default_rng(seed)
    initial = np.arange(-max(LAGS), 1)
    state_scale = float(x.std())
    for _ in range(REFINE_UPDATES):
        times = rng.integers(max(LAGS), len(x) - ROLLOUT_STEPS, size=24)
        members = rng.integers(0, x.shape[1], size=24)
        history = list(states[times[None, :] + initial[:, None], members[None, :]])
        state = history[-1]
        optimizer.zero_grad()
        loss = 0.0
        steps = ROLLOUT_STEPS if rollout else 1
        for step in range(steps):
            features = torch.cat([stencil_tensor(history[-1 - lag]) for lag in lags], dim=-1)
            output = network((features - centre) / spread).squeeze(-1)
            if step == 0:
                loss = nn.functional.mse_loss(output, (targets[times, members] - model.u_mean) / model.u_std)
            if rollout:
                state = rk4_tensor(state, model.u_mean + model.u_std * output, F_TRAIN)
                history.append(state)
                # Normalize by the error scale of the whole training series and by lead.
                scale = state_scale * (step + 1) * DT_MODEL
                loss = loss + nn.functional.mse_loss(state / scale, states[times + step + 1, members] / scale) / steps
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
    if isinstance(model, Mlp):
        copy_model.export()
    else:
        copy_model.model.coef_ = network.weight.detach().double().numpy()[0]
        copy_model.model.intercept_ = float(network.bias.detach())
    return copy_model


def encoding_models(x, u, draw):
    for target_key, name in TARGETS.items():
        target = u[:-1] if target_key == "instant" else L.tendency_over_step(x, F_TRAIN, DT_MODEL)
        train_x, train_u, groups = select_rows(x[:-1], target, (0,))
        n_hidden = C.equal_size_hidden(len(OFFSETS), C.Circuit.parameter_count(QUBITS, LAYERS))
        models = [(Mlp((n_hidden,), "mlp_equal", "Equal-size MLP"), 0.3),
                  (Mlp((n_hidden,), "mlp_equal_bounded", "Equal-size MLP · bounded inputs", True), 0.3),
                  (Mlp((32, 32), "mlp_wide", "Wide MLP"), 0.1),
                  (Fourier(False), None), (Fourier(True), None)]
        models += [(Circuit(entangled, limited), 0.3) for entangled in (False, True) for limited in (False, True)]
        for model, rate in models:
            fit(model, train_x, train_u, groups, draw, rate)
            yield (f"{model.key}_{target_key}", f"{model.label} · {name}", model.family, model.predict,
                   (0,), target_key, model.extra.get("parameters"))
            log(f"encoding draw {draw}: scored {model.key} on {name}")


def memory_models(x, u, draw):
    for lags, history in (((0,), "present"), (LAGS, "history")):
        train_x, train_u, groups = select_rows(x, u, lags)
        hidden = (28,) if history == "present" else (7,)
        models = [(C.Polynomial(1), "ridge", "Ridge", None),
                  (Mlp(hidden, "mlp", "Small MLP"), "mlp", "Small MLP", 0.1)]
        if lags == (0,):
            models.append((Mlp((32, 32), "mlp_wide", "Wide MLP"), "mlp_wide", "Wide MLP", 0.1))
        for model, key, label, rate in models:
            baseline = fit(model, train_x, train_u, groups, draw, rate)
            for rollout in (False, True):
                learner = refine(baseline, x, u, lags, draw, rollout)
                mode = "rollout" if rollout else "one_step"
                yield (f"{key}_{history}_{mode}", f"{label} · {history} · {'rollout' if rollout else 'one-step'}",
                       "classical", learner.predict, lags, "instant", learner.extra.get("parameters"))


def run_draw(spec):
    study, draw = spec
    torch.set_num_threads(1)
    scores = {}
    for c, forcing in CASES[study]:
        scores[c, forcing] = []
    for c in sorted({c for c, _ in CASES[study]}, reverse=True):
        x, u = series(c, int(F_TRAIN), 3800 + draw, False)
        cases = {(c, f): series(c, f, 5870 + f, True) for c0, f in CASES[study] if c0 == c}
        published = cubic_closure(PUBLISHED["by_c"][str(c)]["cubic"])

        def predict_cubic(inputs):
            return published(inputs[:, 2:3])

        models = encoding_models(x, u, draw) if study == "encoding" else memory_models(x, u, draw)
        for key, label, family, predict, lags, target, parameters in models:
            for case, reference in cases.items():
                metrics, *arrays = score(predict, lags, reference, case[1], target)
                scores[case].append((key, label, family, parameters, metrics, arrays))
        for case, reference in cases.items():
            metrics, *arrays = score(predict_cubic, (0,), reference, case[1], "step")
            scores[case].append(("published_cubic", "Published Arnold cubic", "classical", 4, metrics, arrays))
        log(f"{study} draw {draw}: finished c={c}")
    return scores


def group_mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def plot_selection(case, study):
    """Highlight on matched fields using the strongest baseline observed in the pilot."""
    def priority(model):
        return model["blown"], -model["valid_time"], model["hellinger"]

    if study == "encoding":
        baselines = [m for m in case["models"] if m["family"] == "classical"]
        bounded_step = min((m for m in case["models"] if m["family"] == "gate" and m["key"].endswith("_bounded_step")),
                           key=priority)["key"]
        candidates = ["circuit_linear_instant", bounded_step.replace("_bounded_", "_linear_"), bounded_step]
        case["plot"] = case["forcing"] in (20, 28)
    else:
        baselines = [m for m in case["models"] if "_present_" in m["key"] or m["key"] == "published_cubic"]
        ridge = min((m for m in case["models"] if m["key"].startswith("ridge_history_")), key=priority)["key"]
        candidates = ["mlp_history_one_step", "mlp_history_rollout", ridge]
        case["plot"] = case["forcing"] == 12 or case["c"] == 4
    best = min(baselines, key=priority)
    case["baseline"] = best["key"]
    case["show"] = [best["key"], *candidates]


def save(study, results, draws, elapsed):
    fields = {"truth": [], "forecast": [], "rmse": [], "autocorrelation": [], "truth_autocorrelation": []}
    cases = []
    for c, forcing in CASES[study]:
        case = {"label": f"c = {c}, F = {forcing}", "c": c, "forcing": forcing, "models": []}
        models = [item[c, forcing] for item in results]
        full, _, _, _, full_acf = models[0][0][-1]
        fields["truth"].append(full)
        fields["truth_autocorrelation"].append(full_acf)
        field_rows, curves, autocorrelations = [], [], []
        for row in zip(*models, strict=True):
            key, label, family, params, _, arrays = row[0]
            if any(r[0] != key for r in row):
                raise ValueError(f"different model order across draws of {study}")
            metrics = {name: [r[4][name] for r in row] for name in row[0][4]}
            case["models"].append({"key": key, "label": label, "family": family, "parameters": params,
                                   **{name: group_mean(values) for name, values in metrics.items()}, "per_draw": metrics})
            field_rows.append(arrays[1])
            curves.append(np.nanmean([r[-1][2] for r in row], axis=0))
            autocorrelations.append(np.nanmean([r[-1][3] for r in row], axis=0))
        fields["forecast"].append(field_rows)
        fields["rmse"].append(curves)
        fields["autocorrelation"].append(autocorrelations)
        plot_selection(case, study)
        cases.append(case)
    name = f"lorenz96_{study}"  # the numbers and the fields go to the folders of their kinds
    np.savez_compressed(OUT / f"{name}.npz", **fields, time=np.arange(FIELD_ROWS) * SAVE_INTERVAL,
                        autocorrelation_lags=np.array(ACF_LAGS) * SAVE_INTERVAL)
    setup = {
        "training_forcing": F_TRAIN, "training_trajectories": TRAIN_MEMBERS, "test_trajectories": TEST_MEMBERS,
        "test_duration": TEST_TIME, "draws": draws, "valid_threshold": THRESHOLD, "field_draw": draws[0],
        "valid_time_horizon": FORECAST_HORIZON,
        "circuits": "Classically simulated, exact expectations, with no device noise or finite shots",
        "field_trajectory": 0, "figure_rmse": "Mean over draws of normalized RMSE over finite test forecasts",
        "bounds": "For bounded-angle circuits, arctan maps standardized inputs to (-1, 1), and scales are limited to ±1 radian per layer",
        "network_epochs": EPOCHS, "circuit_epochs": CIRCUIT_EPOCHS,
        "tuning": "Fixed neural rates informed by the prior study, grouped four-fold validation for ridge. No test-based tuning.",
        "memory_lags": [lag * DT_MODEL for lag in LAGS], "rollout_duration": ROLLOUT_STEPS * DT_MODEL,
        "refine_updates": REFINE_UPDATES, "history_initialization": "All closures use the same initial X. History closures also receive preceding observed X only.",
    }
    setup["figure_baseline_rule"] = "Lowest failure rate, longest valid forecast time, then lowest Hellinger distance among applicable classical baselines"
    report = {"study": study, "setup": setup, "cases": cases, "wall_seconds": round(elapsed, 2), "valid_time_threshold": THRESHOLD}
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log(f"wrote {name}.json and {name}.npz in {OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", *CASES), default="all")
    parser.add_argument("--draws", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    started = time.perf_counter()
    studies = tuple(CASES) if args.study == "all" else (args.study,)
    # Build shared caches before workers so concurrent identical trajectories are not integrated twice.
    test_cases = {case for study in studies for case in CASES[study]}
    train_cases = {(c, int(F_TRAIN), 3800 + draw, False) for c, _ in test_cases for draw in args.draws}
    test_cases = {(c, f, 5870 + f, True) for c, f in test_cases}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        prep = [pool.submit(series, *case) for case in sorted(train_cases | test_cases)]
        for future in prep:
            future.result()
        log("full-model training and reference trajectories prepared")
        work = {study: [pool.submit(run_draw, (study, draw)) for draw in args.draws] for study in studies}
        for study in studies:
            save(study, [future.result() for future in work[study]], args.draws, time.perf_counter() - started)


if __name__ == "__main__":
    main()
