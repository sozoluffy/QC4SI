"""An encoding that cannot turn back, and the target a closure is fitted to: the two-scale Lorenz-96 system.

``parameterization_lorenz96.py`` found that a circuit closure is level with the network of its
size in the climate it was trained in and loses more outside it, and gave a reason: a circuit
with free input scales is periodic in its inputs, so outside the range of the training rows it
turns back where a network levels off. Two things were left open there.

    * the encoding   Does a circuit that cannot run through a period keep its skill outside
                     the training climate? The bounded circuit squashes its inputs to (-1, 1)
                     and limits every input scale to one radian (``closures.Circuit(bounded=True)``).
                     Its control is the network of the same size on the same squashed inputs.
    * the target     Every closure there is fitted to the subgrid term at one instant. The
                     article that published the usual closure of this model (Arnold, Moroz,
                     Palmer 2013) fits the tendency that one forecast step leaves unexplained.
                     Do the comparisons hold on that target?

A pilot of both (``lorenz96_followups.py``: three draws, fixed learning rates, 45 epochs for
the circuits and 70 for the networks) pointed to yes for the first and to a change for the
second. This is the full run under the protocol of the main study: its ten training draws,
its test trajectories, its training budget for every network, and its learning rates chosen
on four folds grouped by trajectory, over one grid for the circuits and the networks.

Closures, all on X_k with two neighbours on each side, each on both targets: the circuit, the
bounded circuit, the network with the circuit's parameter count, the same network on squashed
inputs, and the wide network. On the instantaneous target the circuit, the network, and the
wide network are the closures of the main study; the merge checks that their scores are the
same numbers. The bounded circuit and its control are also fitted to X_k alone, to draw what
they learn beyond the training range.

IMPORTANT: the circuits are simulated exactly (a state vector with 32 amplitudes), without
shots or device noise. Nothing here measures hardware, and nothing here is a quantum advantage.

What was seen before this run: the scores of the pilot, and the test trajectories, which the
main study has scored many times. The design above was written down before any closure of
this run was scored. Nothing is chosen on a test trajectory.

    .venv/bin/python benchmarks/climate/encoding_lorenz96.py --draws 0     # and 1 to 9, one process each
    .venv/bin/python benchmarks/climate/encoding_lorenz96.py --merge
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

import parameterization_lorenz96 as S
from qc4eo import advantage as A
from qc4eo import closures as C
from qc4eo import lorenz96 as L

NAME = "encoding_lorenz96"
TARGETS = {"instant": "the subgrid term at one instant (the main study)", "step": "the tendency over one forecast step (Arnold et al. 2013)"}
ORDER = ("circuit", "circuit_bounded", "mlp_equal", "mlp_equal_bounded", "mlp_wide")
# Two further classical closures, added after the first run had the bounded circuit ahead of the three networks in one cell
# (the climate at the strongest forcing, on the article's target): the wide network on squashed inputs, and a classical model
# of the form the bounded circuit has. Fitted on the same rows, draws, and folds; ``--controls`` runs them.
CONTROLS = ("mlp_wide_bounded", "harmonics_bounded")
LABELS = {"circuit": "Circuit, 5 qubits", "circuit_bounded": "Circuit, 5 qubits, bounded angles", "mlp_equal": "MLP with the circuit's parameter count",
          "mlp_equal_bounded": "MLP with the circuit's parameter count, squashed inputs", "mlp_wide": "MLP, two hidden layers of 32 units",
          "mlp_wide_bounded": "MLP, two hidden layers of 32 units, squashed inputs",
          "harmonics_bounded": "Ridge regression on harmonics of the squashed inputs"}
GATE = ("circuit", "circuit_bounded")
LOCAL = ("circuit_bounded", "mlp_equal_bounded")  # also fitted to X_k alone, on the instantaneous target, for the curves
SCORES = ("r2", "valid_time", "hellinger")
SHARED = ("circuit", "mlp_equal", "mlp_wide")  # on the instantaneous target these are closures of the main study
FIELD_FORCINGS, FIELD_TIME = (S.F_TRAIN, S.FORCINGS[-1]), 4.0
# the comparisons that the report reads, as (first, second): first minus second, paired over the draws
PAIRS = (("circuit", "mlp_equal"), ("circuit_bounded", "mlp_equal_bounded"), ("circuit_bounded", "circuit"), ("mlp_equal_bounded", "mlp_equal"),
         ("circuit_bounded", "mlp_equal"), ("circuit", "mlp_wide"), ("circuit_bounded", "mlp_wide"))
CONTROL_PAIRS = tuple(("circuit_bounded", key) for key in CONTROLS)
CLASSICAL = ("mlp_equal", "mlp_equal_bounded", "mlp_wide") + CONTROLS  # every classical closure the bounded circuit is compared with


def closures(inputs):
    count = C.Circuit.parameter_count(S.QUBITS, S.LAYERS)
    hidden = C.equal_size_hidden(inputs, count)
    return [C.Circuit(S.QUBITS, S.LAYERS, True), C.Circuit(S.QUBITS, S.LAYERS, True, bounded=True),
            C.Mlp((hidden,), "mlp_equal", LABELS["mlp_equal"]), C.Mlp((hidden,), "mlp_equal_bounded", LABELS["mlp_equal_bounded"], bounded=True),
            C.Mlp((32, 32), "mlp_wide", LABELS["mlp_wide"])]


def control_closures():
    return [C.Mlp((32, 32), "mlp_wide_bounded", LABELS["mlp_wide_bounded"], bounded=True), C.Harmonics()]


def run_controls(draw):
    """The further classical closures on one draw: the same rows, folds, and scores as ``run_draw``."""
    started = time.perf_counter()
    torch.set_num_threads(1)
    tests = {forcing: S.truth(forcing) for forcing in S.FORCINGS}
    X, targets = training_targets(draw)
    offsets, record, arrays = S.INPUTS["stencil"], {"scores": {}}, {}
    for target, u_series in targets.items():
        x, u, groups = S.rows_of(X, u_series, offsets, round(S.TRAIN_INTERVAL / S.DT_MODEL))
        record["scores"][target] = {}
        for model in control_closures():
            model.fit(x, u, groups, draw)
            best = min(model.extra["validation_mse"].values())
            entry = {"parameters": int(model.extra["parameters"]), "setting": float(model.setting),
                     "setting_at_edge_of_grid": bool(model.extra["setting_at_edge_of_grid"]),
                     "validation_r2": float(100.0 * (1.0 - best / u.var())), "validation_mse": dict(model.extra["validation_mse"]),
                     "train_r2": float(100.0 * (1.0 - np.mean((model.predict(x) - u) ** 2) / u.var())), "by_forcing": {}}
            histograms, errors = [], []
            for forcing in S.FORCINGS:
                scores, extra = S.online(model.predict, tests[forcing], forcing, offsets)
                entry["by_forcing"][S.tag(forcing)] = dict(S.offline(model, tests[forcing], offsets), **scores)
                histograms.append(extra["histogram"]), errors.append(extra["error"])
            arrays[f"hist_{target}_{model.key}"], arrays[f"error_{target}_{model.key}"] = np.stack(histograms), np.stack(errors)
            record["scores"][target][model.key] = entry
            away = entry["by_forcing"][S.tag(S.FORCINGS[-1])]
            S.log(f"draw {draw} {target:7s} {model.key:18s} setting {model.setting:g}  F={S.tag(S.FORCINGS[-1])}: valid {away['valid_time']:.3f} H {away['hellinger']:.4f}")
    record["seconds"] = time.perf_counter() - started
    return record, arrays


def training_targets(draw):
    """The training series of one draw of the main study, and both targets at every saved time.

    One more forecast step than the main study integrates, because the tendency over a step at
    the last time needs the state after it. The earlier times are the same numbers.
    """
    seed = 1000 + 10 * draw + S.FORCINGS.index(S.F_TRAIN)
    x, y = L.spin_up(S.TRAIN_TRAJECTORIES, S.F_TRAIN, S.SPIN_UP, S.DT_TRUTH, S.MODEL, seed=seed)
    every = round(S.DT_MODEL / S.DT_TRUTH)
    steps = round((S.TRAIN_TIMES - 1) * S.TRAIN_INTERVAL / S.DT_TRUTH) + every
    X, U, _, _ = L.truth_run(x, y, S.F_TRAIN, steps, S.DT_TRUTH, every, S.MODEL)
    return X[:-1], {"instant": U[:-1], "step": L.tendency_over_step(X, S.F_TRAIN, S.DT_MODEL)}


def run_draw(draw):
    started = time.perf_counter()
    torch.set_num_threads(1)
    tests = {forcing: S.truth(forcing) for forcing in S.FORCINGS}
    X, targets = training_targets(draw)
    step = round(S.TRAIN_INTERVAL / S.DT_MODEL)
    times, every = round(FIELD_TIME / S.SAVE_INTERVAL) + 1, round(S.SAVE_INTERVAL / S.DT_MODEL)
    record, arrays = {"scores": {}, "local": {}, "targets": {}}, {}
    offsets = S.INPUTS["stencil"]
    for target, u_series in targets.items():
        x, u, groups = S.rows_of(X, u_series, offsets, step)
        record["targets"][target] = {"rows": int(len(u)), "std": float(u.std()), "mean": float(u.mean())}
        record["scores"][target] = {}
        for model in closures(len(offsets)):
            model.fit(x, u, groups, draw)
            best = min(model.extra["validation_mse"].values())
            entry = {"parameters": int(model.extra["parameters"]), "setting": float(model.setting),
                     "setting_at_edge_of_grid": bool(model.extra["setting_at_edge_of_grid"]),
                     "validation_r2": float(100.0 * (1.0 - best / u.var())), "validation_mse": dict(model.extra["validation_mse"]),
                     "train_r2": float(100.0 * (1.0 - np.mean((model.predict(x) - u) ** 2) / u.var())), "by_forcing": {}}
            histograms, errors = [], []
            for forcing in S.FORCINGS:
                scores, extra = S.online(model.predict, tests[forcing], forcing, offsets)
                entry["by_forcing"][S.tag(forcing)] = dict(S.offline(model, tests[forcing], offsets), **scores)  # r2: of the subgrid term at one instant
                histograms.append(extra["histogram"]), errors.append(extra["error"])
                if draw == 0 and forcing in FIELD_FORCINGS:  # one forecast as a field, for the figure beside the full model
                    run, _ = L.reduced_run(tests[forcing]["X"][0], C.with_stencil(model.predict, offsets), forcing, round(FIELD_TIME / S.DT_MODEL), S.DT_MODEL, every)
                    valid = L.valid_time(run[:, :1], tests[forcing]["X"][:times, :1], float(tests[forcing]["X"].std()), S.THRESHOLD, S.SAVE_INTERVAL)[0]
                    arrays[f"field_{target}_{model.key}_{S.tag(forcing)}"] = run[:, 0]
                    entry.setdefault("valid_time_of_the_pictured_forecast", {})[S.tag(forcing)] = float(valid)
            arrays[f"hist_{target}_{model.key}"], arrays[f"error_{target}_{model.key}"] = np.stack(histograms), np.stack(errors)
            if model.key in GATE:  # the NumPy evaluation of the trained circuit against the gate-by-gate simulator
                angles = torch.as_tensor(model._angles(model._standardized(x[:256])), dtype=torch.float32)
                with torch.no_grad():
                    entry["fast_evaluation_against_gate_by_gate"] = float(np.abs(model.features(x[:256]) - model.model.gate_by_gate(angles).numpy()).max())
                entry["largest_input_scale"] = float(np.abs(model.scales).max())
            record["scores"][target][model.key] = entry
            here, away = entry["by_forcing"][S.tag(S.F_TRAIN)], entry["by_forcing"][S.tag(S.FORCINGS[-1])]
            S.log(f"draw {draw} {target:7s} {model.key:18s} rate {model.setting:g}  F={S.tag(S.F_TRAIN)}: valid {here['valid_time']:.3f} H {here['hellinger']:.4f}  "
                  f"F={S.tag(S.FORCINGS[-1])}: valid {away['valid_time']:.3f} H {away['hellinger']:.4f}")
    # the bounded circuit and its control on X_k alone, for what they learn beyond the training range
    x, u, groups = S.rows_of(X, targets["instant"], S.INPUTS["local"], step)
    for model in closures(1):
        if model.key not in LOCAL:
            continue
        model.fit(x, u, groups, draw)
        entry = {"setting": float(model.setting), "by_forcing": {}}
        for forcing in S.FORCINGS:
            scores, _ = S.online(model.predict, tests[forcing], forcing, S.INPUTS["local"])
            entry["by_forcing"][S.tag(forcing)] = dict(S.offline(model, tests[forcing], S.INPUTS["local"]), **scores)
        record["local"][model.key] = entry
        arrays[f"curve_{model.key}"] = model.predict(S.GRID[:, None])
        S.log(f"draw {draw} local   {model.key:18s} rate {model.setting:g}  R2 at F={S.tag(S.FORCINGS[-1])}: {entry['by_forcing'][S.tag(S.FORCINGS[-1])]['r2']:.1f}")
    record["seconds"] = time.perf_counter() - started
    return record, arrays


SCHEME_CLOSURES = ("circuit", "circuit_bounded", "mlp_equal", "mlp_equal_bounded", "mlp_wide")
SCHEME_FORCINGS = (20.0, 24.0, 28.0)
SCHEME_PAIRS = (("circuit_bounded", "mlp_equal_bounded"), ("circuit_bounded", "mlp_equal"), ("circuit_bounded", "mlp_wide"), ("circuit", "mlp_equal"))


def euler_scores(function, test, forcing, offsets):
    """Valid time and climate of the reduced model stepped with explicit Euler steps; the scores of ``S.online``."""
    reference = test["X"]
    scale = float(reference.std())
    every = round(S.SAVE_INTERVAL / S.DT_MODEL)
    run, blown = L.reduced_run(reference[0], C.with_stencil(function, offsets), forcing, round(S.TEST_TIME / S.DT_MODEL), S.DT_MODEL, every, scheme="euler")
    horizon, start = round(S.FORECAST_HORIZON / S.SAVE_INTERVAL) + 1, round(S.CLIMATE_FROM / S.SAVE_INTERVAL)
    low, high = S.histogram_range(test)
    return {"valid_time": float(L.valid_time(run[:horizon], reference[:horizon], scale, S.THRESHOLD, S.SAVE_INTERVAL).mean()),
            "hellinger": L.hellinger(run[start:], reference[start:], S.BINS, low, high), "blown": float(blown.mean())}


def run_scheme(draw, study):
    """The closures fitted to the tendency over a step, run with the time step that this target is exact for.

    The tendency over one forecast step is the closure with which one explicit Euler step of the
    reduced model lands on the full model. The study steps the reduced model with a fourth-order
    Runge-Kutta scheme, as its main study does, so a closure fitted to that target is paired there
    with a scheme it was not defined for. This check fits the closures again, with the setting
    that validation chose in the run and the seed of the draw, and scores them with Euler steps.
    The first forcing is also scored with the Runge-Kutta scheme and compared with the saved score.
    """
    started = time.perf_counter()
    torch.set_num_threads(1)
    X, targets = training_targets(draw)
    offsets = S.INPUTS["stencil"]
    x, u, _ = S.rows_of(X, targets["step"], offsets, round(S.TRAIN_INTERVAL / S.DT_MODEL))
    saved = study["per_draw"]["scores"]["step"]
    record = {"scores": {}, "largest_difference_from_the_saved_run": 0.0}
    models = {m.key: m for m in closures(len(offsets)) if m.key in SCHEME_CLOSURES}
    for key, model in models.items():
        model.setting = saved[key]["setting"][draw]
        model._fit_once(np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64), model.setting, draw)
        record["scores"][key] = {}
        for forcing in SCHEME_FORCINGS:
            test = S.truth(forcing)
            record["scores"][key][S.tag(forcing)] = euler_scores(model.predict, test, forcing, offsets)
            if forcing == SCHEME_FORCINGS[0]:  # the same fit as in the run: its Runge-Kutta scores are the saved ones
                again, _ = S.online(model.predict, test, forcing, offsets)
                gap = max(abs(again[score] - saved[key]["by_forcing"][S.tag(forcing)][score][draw]) for score in ("valid_time", "hellinger"))
                record["largest_difference_from_the_saved_run"] = max(record["largest_difference_from_the_saved_run"], float(gap))
        here = record["scores"][key][S.tag(SCHEME_FORCINGS[-1])]
        S.log(f"draw {draw} Euler steps {key:18s} F={S.tag(SCHEME_FORCINGS[-1])}: valid {here['valid_time']:.3f} H {here['hellinger']:.4f} blown {here['blown']:.2f}")
    record["seconds"] = time.perf_counter() - started
    return record


def merge(folder):
    parts = sorted(folder.glob("draw_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    draws = [int(p.stem.split("_")[1]) for p in parts]
    if draws != list(S.DRAWS):
        raise SystemExit(f"the parts cover the draws {draws}, but the study declares {list(S.DRAWS)}")
    records = [json.loads(p.read_text(encoding="utf-8")) for p in parts]
    per_draw = S.stacked([{k: r[k] for k in ("scores", "local")} for r in records])
    control_parts = sorted(folder.glob("control_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    with_controls = [int(p.stem.split("_")[1]) for p in control_parts] == draws
    if with_controls:  # the further classical closures take their place beside the others
        controls = S.stacked([json.loads(p.read_text(encoding="utf-8"))["scores"] for p in control_parts])
        for target in TARGETS:
            per_draw["scores"][target].update(controls[target])
    order = ORDER + (CONTROLS if with_controls else ())
    pairs = PAIRS + (CONTROL_PAIRS if with_controls else ())
    classical = [key for key in CLASSICAL if key in order]
    value = lambda target, key, forcing, score: per_draw["scores"][target][key]["by_forcing"][S.tag(forcing)][score]

    differences = {target: {f"{a}_minus_{b}": {score: {S.tag(f): S.paired(value(target, a, f, score), value(target, b, f, score)) for f in S.FORCINGS}
                                              for score in SCORES} for a, b in pairs} for target in TARGETS}
    # the same closure on the article's target minus on the instantaneous target
    between = {key: {score: {S.tag(f): S.paired(value("step", key, f, score), value("instant", key, f, score)) for f in S.FORCINGS}
                     for score in SCORES} for key in order}

    def verdict(d, score):
        """ahead, level, or behind for the first model: whether the 95% interval excludes zero, and on which side."""
        if abs(d["mean"]) <= d["ci95"]:
            return "level"
        return "ahead" if (d["mean"] > 0) == (S.DIRECTION[score] == "higher") else "behind"

    # the bounded circuit against every classical closure of the study at once, per target, forcing, and score
    standing = {target: {S.tag(f): {score: {key: verdict(S.paired(value(target, "circuit_bounded", f, score), value(target, key, f, score)), score)
                                            for key in classical} for score in SCORES} for f in S.FORCINGS} for target in TARGETS}

    # the closures fitted to the tendency over a step, stepped with the scheme that this target is exact for
    scheme_parts = sorted(folder.glob("scheme_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    scheme = None
    if [int(p.stem.split("_")[1]) for p in scheme_parts] == draws:
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in scheme_parts]
        euler = S.stacked([r["scores"] for r in runs])
        scheme = {"closures": list(SCHEME_CLOSURES), "forcings": list(SCHEME_FORCINGS), "per_draw": euler,
                  "paired_differences": {f"{a}_minus_{b}": {score: {S.tag(f): S.paired(euler[a][S.tag(f)][score], euler[b][S.tag(f)][score]) for f in SCHEME_FORCINGS}
                                                            for score in ("valid_time", "hellinger")} for a, b in SCHEME_PAIRS},
                  "largest_difference_from_the_saved_run": max(r["largest_difference_from_the_saved_run"] for r in runs),
                  "seconds": float(sum(r["seconds"] for r in runs))}

    # the closures that this run shares with the main study must have the scores the main study saved
    main = json.loads((S.OUT / f"{S.NAME}.json").read_text(encoding="utf-8"))["metrics"]["per_draw"]["deterministic"]["stencil"]
    gaps = {key: max(float(np.max(np.abs(np.array(value("instant", key, f, score)) - np.array(main[key]["by_forcing"][S.tag(f)][score]))))
                     for f in S.FORCINGS for score in SCORES + ("blown",)) for key in SHARED}
    local_main = json.loads((S.OUT / f"{S.NAME}.json").read_text(encoding="utf-8"))["metrics"]["per_draw"]["deterministic"]["local"]

    arrays = {"grid": S.GRID, "lead": np.arange(round(S.ENSEMBLE_TIME / S.SAVE_INTERVAL) + 1) * S.SAVE_INTERVAL,
              "time": np.arange(round(FIELD_TIME / S.SAVE_INTERVAL) + 1) * S.SAVE_INTERVAL}
    for forcing in FIELD_FORCINGS:
        arrays[f"truth_{S.tag(forcing)}"] = S.truth(forcing)["X"][: len(arrays["time"]), 0]
    loaded = [np.load(folder / f"draw_{d}.npz") for d in draws]
    for key in loaded[0].files:
        arrays[key] = loaded[0][key] if key.startswith("field_") else np.stack([part[key] for part in loaded])
    if with_controls:
        loaded = [np.load(folder / f"control_{d}.npz") for d in draws]
        for key in loaded[0].files:
            arrays[key] = np.stack([part[key] for part in loaded])
    truth_scores = json.loads((S.OUT / f"{S.NAME}.json").read_text(encoding="utf-8"))["metrics"]["truth"]

    result = {
        "paper": ["Follows the open questions of the learned parameterization above. The bounded encoding is that of the pilot in lorenz96_followups.py; "
                  "the target over one forecast step is that of Arnold, Moroz, Palmer (2013), Stochastic parametrisations and model uncertainty in the "
                  "Lorenz '96 system, Phil. Trans. R. Soc. A 371, 20110479."],
        "what_is_simulated": (
            f"The two-scale Lorenz-96 model with {S.MODEL.K} slow and {S.MODEL.K * S.MODEL.J} fast variables is the truth, and the reduced model runs "
            f"with each closure. The circuits ({S.QUBITS} qubits, {S.LAYERS} re-uploading layers) are simulated exactly as state vectors, without shots "
            "or device noise. Everything else is classical numerics."),
        "metrics": {
            "setup": {"training_forcing": S.F_TRAIN, "test_forcings": list(S.FORCINGS), "training_draws": draws, "inputs": S.INPUT_LABEL["stencil"],
                      "targets": TARGETS, "epochs": C.EPOCHS, "batch": C.BATCH, "learning_rates": list(C.RATES), "folds": C.FOLDS,
                      "phase_limit": C.PHASE_LIMIT, "squash": "(2 / pi) arctan of the standardized input", "test_trajectories": S.TEST_MEMBERS,
                      "forecast_horizon": S.FORECAST_HORIZON, "valid_time_threshold": S.THRESHOLD, "field_forcings": list(FIELD_FORCINGS),
                      "field_time": FIELD_TIME, "slow_variables": S.MODEL.K},
            "order": list(order), "gate_models": list(GATE), "labels": LABELS, "pairs": [list(p) for p in pairs], "scores": list(SCORES),
            "classical_closures": classical, "controls_added_after_the_first_run": list(CONTROLS) if with_controls else [],
            "target_statistics": S.stacked([r["targets"] for r in records]),
            "per_draw": per_draw, "paired_differences": differences, "step_minus_instant": between,
            "bounded_circuit_against_every_classical_closure": standing,
            "step_target_with_euler_steps": scheme,
            "valid_time_of_the_pictured_forecast": {target: {key: records[0]["scores"][target][key]["valid_time_of_the_pictured_forecast"] for key in ORDER}
                                                    for target in TARGETS},
            "seconds_of_the_controls": float(sum(json.loads(p.read_text(encoding="utf-8"))["seconds"] for p in control_parts)) if with_controls else 0.0,
            "truth": {f: {k: truth_scores[f][k] for k in ("x_min", "x_max", "x_std", "hellinger_of_two_halves")} for f in truth_scores},
            "main_study_local": {key: {f: {score: local_main[key]["by_forcing"][f][score] for score in SCORES} for f in local_main[key]["by_forcing"]}
                                 for key in ("circuit", "mlp_equal")},
            "checks": {"largest_difference_from_the_main_study": gaps,
                       "fast_evaluation_against_gate_by_gate": max(max(per_draw["scores"][t][k]["fast_evaluation_against_gate_by_gate"]) for t in TARGETS for k in GATE),
                       "largest_input_scale_of_a_bounded_circuit": max(max(per_draw["scores"][t]["circuit_bounded"]["largest_input_scale"]) for t in TARGETS)},
        },
        "runtime_seconds": float(sum(r["seconds"] for r in records)), "processes": len(parts),
    }
    S.OUT.mkdir(parents=True, exist_ok=True)
    (S.OUT / f"{NAME}.json").write_text(json.dumps(A.rounded(result, 6), indent=1), encoding="utf-8")
    np.savez_compressed(S.OUT / f"{NAME}.npz", **{key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()})
    S.log(f"wrote {S.OUT / (NAME + '.json')} and its arrays; largest difference from the main study {gaps}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--draws", type=int, nargs="+", help="run only these training draws and save them as parts")
    parser.add_argument("--merge", action="store_true", help="combine the parts of all draws into the result file")
    parser.add_argument("--controls", action="store_true", help="with --draws: fit and score only the two further classical closures")
    parser.add_argument("--scheme", action="store_true", help="with --draws, after --merge: the closures of the article's target with Euler steps")
    parser.add_argument("--parts", default=str(S.CACHE / "encoding_parts"), help="folder of the parts")
    args = parser.parse_args()
    folder = pathlib.Path(args.parts)
    if args.scheme:
        study = json.loads((S.OUT / f"{NAME}.json").read_text(encoding="utf-8"))["metrics"]
        for draw in args.draws if args.draws is not None else S.DRAWS:
            record = run_scheme(draw, study)
            (folder / f"scheme_{draw}.json").write_text(json.dumps(A.rounded(record, 12)), encoding="utf-8")
            S.log(f"Euler steps of draw {draw} done in {record['seconds'] / 60:.1f} minutes")
        return
    if args.controls:
        for draw in args.draws if args.draws is not None else S.DRAWS:
            record, arrays = run_controls(draw)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"control_{draw}.json").write_text(json.dumps(A.rounded(record, 12)), encoding="utf-8")
            np.savez_compressed(folder / f"control_{draw}.npz", **arrays)
            S.log(f"controls of draw {draw} done in {record['seconds'] / 60:.1f} minutes")
        return
    if not args.merge:
        for draw in args.draws if args.draws is not None else S.DRAWS:
            record, arrays = run_draw(draw)
            S.save_part(folder, draw, record, arrays)
            S.log(f"draw {draw} done in {record['seconds'] / 60:.1f} minutes")
    if args.merge or args.draws is None:
        merge(folder)


if __name__ == "__main__":
    main()
