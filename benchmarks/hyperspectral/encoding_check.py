"""How a circuit classifier reads its inputs, tested on ground it has not seen: clipped, squashed, or left as they are.

The climate track found that a circuit with free input scales is periodic in its inputs and turns
back outside the range of its training rows, and that a bounded encoding (inputs squashed to
(-1, 1), input scales of at most one radian; ``qc4eo.closures``) keeps it from doing so. The
held-out blocks of a hyperspectral scene are the same situation for a classifier: pixels whose
inputs partly lie outside the range of the training pixels. This script puts the three encodings
side by side there.

    clipped    the encoding of this benchmark so far: each of the eight PCA features is rescaled
               to [0, pi] with the 1st and 99th percentile of the training pixels and clipped
               there, and the circuit multiplies it by a free trainable scale;
    squashed   the bounded encoding: the standardized feature goes through (2 / pi) arctan, and
               the scale is limited to one radian;
    linear     the standardized feature as it is, with a free scale: the encoding that the
               climate circuit had at first.

Each encoding is given to the circuit classifier of ``methods.py`` (eight qubits, three layers
of data re-uploading, a CNOT ring) and to the MLP with the same number of parameters, which is
its control. Protocol of ``advantage_check.py``: held-out blocks, 100 training pixels per class,
its ten training draws. The clipped circuit and the clipped MLP are the two models of that study,
unchanged, and the merge checks that they return its accuracies. Training settings are those of
``methods.py`` for every encoding (circuit: 100 epochs at a rate of 0.1; MLP: 150 epochs at
0.02); nothing is tuned here and nothing is chosen on a test pixel.

IMPORTANT: the circuits are simulated exactly (a state vector with 256 amplitudes), without
shots or device noise. Nothing here measures hardware, and nothing here is a quantum advantage.

    python benchmarks/hyperspectral/encoding_check.py --scene indian_pines --draws 0 1 2 3 4
    python benchmarks/hyperspectral/encoding_check.py --scene indian_pines --draws 5 6 7 8 9
    python benchmarks/hyperspectral/encoding_check.py --scene indian_pines --merge
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
from scipy.stats import t as student
from torch import nn

from common import DATA, RESULTS, Features, save_json, score
import methods as M
from physics_features import load_scene
from qc4eo import qsim
from qc4eo.closures import PHASE_LIMIT, squash

SCENES = ("indian_pines", "pavia_u", "salinas")
PER_CLASS, SEEDS = 100, tuple(range(10))
ENCODINGS = {"clipped": "rescaled to [0, pi] and clipped at the training range; free scale",
             "squashed": "standardized, then (2 / pi) arctan; scale of at most one radian",
             "linear": "standardized, as it is; free scale"}
ORDER = tuple(f"{kind}_{encoding}" for kind in ("circuit", "mlp") for encoding in ENCODINGS)
LABELS = {"circuit_clipped": "Circuit classifier, clipped angles (the benchmark's)", "circuit_squashed": "Circuit classifier, bounded angles",
          "circuit_linear": "Circuit classifier, linear angles", "mlp_clipped": "MLP of equal size, clipped inputs (the benchmark's)",
          "mlp_squashed": "MLP of equal size, squashed inputs", "mlp_linear": "MLP of equal size, standardized inputs"}
PAIRS = (("circuit_squashed", "circuit_clipped"), ("circuit_linear", "circuit_clipped"), ("circuit_squashed", "circuit_linear"),
         ("circuit_clipped", "mlp_clipped"), ("circuit_squashed", "mlp_squashed"), ("circuit_linear", "mlp_linear"),
         ("mlp_squashed", "mlp_clipped"), ("mlp_linear", "mlp_clipped"))
FIELDS = ("train", "in_region", "in_region_average", "held_out", "held_out_average")
SHARED = {"circuit_clipped": "circuit_classifier", "mlp_clipped": "mlp_reduced"}  # the same models in advantage_check.py


class _Circuit(nn.Module):
    """The pixel circuit of ``methods.py``; ``bounded`` limits its input scales to ``PHASE_LIMIT`` radians."""

    def __init__(self, qubits, layers, classes, bounded):
        super().__init__()
        self.bounded = bounded
        self.theta = nn.Parameter(0.3 * torch.randn(layers, qubits, 2))
        self.scale = nn.Parameter(torch.ones(layers, qubits))
        self.head = nn.Linear(qubits, classes)

    def scales(self):
        return PHASE_LIMIT * torch.tanh(self.scale) if self.bounded else self.scale

    def forward(self, x):
        state = qsim.zero_state(x.shape[0], x.shape[1])
        for theta, scale in zip(self.theta, self.scales()):
            state = qsim.apply_all(state, qsim.ry(scale * x))
            state = qsim.apply_all(state, qsim.ry(theta[:, 0]))
            state = qsim.apply_all(state, qsim.rz(theta[:, 1]))
            state = qsim.entangle(state, "ring")
        return self.head(qsim.expval_z(state))


class Encoded(M.Method):
    """The circuit classifier or its MLP control on standardized PCA features, squashed or not."""

    def __init__(self, kind, encoding):
        super().__init__()
        self.kind, self.encoding = kind, encoding
        self.key, self.label = f"{kind}_{encoding}", LABELS[f"{kind}_{encoding}"]
        self.family = "gate" if kind == "circuit" else "classical"

    def inputs(self, feats, cube):
        z = (feats.pca.transform(feats.scaler.transform(cube)) - self.centre) / self.spread
        return (squash(z) if self.encoding == "squashed" else z).astype(np.float32)

    def fit(self, feats, cube, y, seed):
        reduced = feats.pca.transform(feats.scaler.transform(cube))
        self.centre, self.spread = reduced.mean(0), reduced.std(0) + 1e-12
        classes = int(y.max())
        torch.manual_seed(seed)
        if self.kind == "circuit":
            self.model = _Circuit(8, M.CircuitClassifier.layers, classes, self.encoding == "squashed")
            M.train_network(self.model, self.inputs(feats, cube), y - 1, epochs=100, lr=0.1, batch=256, seed=seed)
            self.extra = {"largest_input_scale": float(self.model.scales().abs().max())}
        else:
            hidden = max(2, round((M.CircuitClassifier.parameter_count(8, classes) - classes) / (9 + classes)))
            self.model = nn.Sequential(nn.Linear(8, hidden), nn.Tanh(), nn.Linear(hidden, classes))
            M.train_network(self.model, self.inputs(feats, cube), y - 1, epochs=150, lr=0.02, seed=seed)
        self.extra["parameters"] = M.count_parameters(self.model)

    def predict(self, feats, cube):
        return M.predict_network(self.model, self.inputs(feats, cube))


def build(key):
    kind, encoding = key.split("_")
    if encoding == "clipped":
        return M.CircuitClassifier() if kind == "circuit" else M.MlpReduced()
    return Encoded(kind, encoding)


def out_of_range(feats, cube):
    """Per pixel: whether any of the eight inputs lies outside the range the training pixels are clipped to, and how many do."""
    reduced = feats.pca.transform(feats.scaler.transform(cube))
    outside = (reduced < feats.low) | (reduced > feats.high)
    return outside.any(1), outside.sum(1)


def run(scene, draws, log):
    labelled = np.flatnonzero(scene.labels > 0)
    held_out = ~scene.train_region[labelled]
    y = scene.labels[labelled]
    runs = {key: {field: [] for field in FIELDS + ("fit_s",)} for key in ORDER}
    shift = {field: [] for field in ("in_region_any", "held_out_any", "in_region_count", "held_out_count")}
    maps, details = {}, {}
    for seed in draws:
        train = scene.sample_training(PER_CLASS, seed)
        feats = Features(scene, train)
        x, y_train = scene.cube[train], scene.labels[train]
        is_train = np.isin(labelled, train)
        near, far = ~held_out & ~is_train, held_out
        anywhere, count = out_of_range(feats, scene.cube[labelled])
        for field, value in (("in_region_any", 100.0 * anywhere[near].mean()), ("held_out_any", 100.0 * anywhere[far].mean()),
                             ("in_region_count", count[near].mean()), ("held_out_count", count[far].mean())):
            shift[field].append(float(value))
        for key in ORDER:
            method = build(key)
            started = time.perf_counter()
            method.fit(feats, x, y_train, seed)
            runs[key]["fit_s"].append(time.perf_counter() - started)
            prediction = method.predict(feats, scene.cube[labelled])
            inside, outside = score(y[near], prediction[near], scene.num_classes), score(y[far], prediction[far], scene.num_classes)
            for field, value in (("train", 100.0 * float((prediction[is_train] == y[is_train]).mean())),
                                 ("in_region", inside["overall_accuracy"]), ("in_region_average", inside["average_accuracy"]),
                                 ("held_out", outside["overall_accuracy"]), ("held_out_average", outside["average_accuracy"])):
                runs[key][field].append(float(value))
            details[key] = {"parameters": method.extra.get("parameters"), "family": method.family}
            if "largest_input_scale" in method.extra:
                runs[key].setdefault("largest_input_scale", []).append(method.extra["largest_input_scale"])
            if seed == 0:
                full = np.zeros(len(scene.labels), dtype=np.uint8)
                full[labelled] = prediction
                maps[key] = full
        log(f"{scene.name} draw {seed}: " + ", ".join(f"{key} {runs[key]['held_out'][-1]:.1f}" for key in ORDER))
    return {"seeds": list(draws), "runs": runs, "shift": shift, "details": details}, maps


def paired(a, b):
    """Mean paired difference a - b over the draws with a two-sided 95% interval from Student's t."""
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    half = student.ppf(0.975, len(difference) - 1) * difference.std(ddof=1) / math.sqrt(len(difference))
    return {"mean": float(difference.mean()), "ci95": float(half), "count": int(len(difference))}


def merge(scene, folder):
    parts = sorted(folder.glob(f"{scene.name}_draws_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in parts]
    order = np.argsort(np.concatenate([r["seeds"] for r in records]))
    seeds = [int(s) for s in np.concatenate([r["seeds"] for r in records])[order]]
    if seeds != list(SEEDS):
        raise SystemExit(f"the parts cover the draws {seeds}, but the study declares {list(SEEDS)}")
    join = lambda pick: [float(v) for v in np.concatenate([pick(r) for r in records])[order]]
    runs = {key: {field: join(lambda r, k=key, f=field: r["runs"][k][f]) for field in records[0]["runs"][key]} for key in ORDER}
    shift = {field: join(lambda r, f=field: r["shift"][f]) for field in records[0]["shift"]}
    differences = {f"{a}_minus_{b}": {field: paired(runs[a][field], runs[b][field]) for field in ("held_out", "in_region", "held_out_average")}
                   for a, b in PAIRS}
    for key in ORDER:  # what unseen ground costs each model: unseen pixels of the training blocks minus the held-out blocks
        runs[key]["gap"] = [near - far for near, far in zip(runs[key]["in_region"], runs[key]["held_out"])]
    gaps = {f"{a}_minus_{b}": paired(runs[a]["gap"], runs[b]["gap"]) for a, b in PAIRS}
    check = {}
    previous = RESULTS / f"{scene.name}_advantage.json"
    if previous.exists():  # the two unchanged models against the study that ran them first
        before = json.loads(previous.read_text(encoding="utf-8"))["runs"]
        for key, old in SHARED.items():
            check[key] = float(np.max(np.abs(np.array(runs[key]["held_out"]) - np.array(before[old][str(PER_CLASS)]["held_out"]))))
    maps = {}
    for part in parts:
        path = part.with_suffix(".npz")
        if path.exists():
            with np.load(path) as data:
                maps.update({key: data[key] for key in data.files})
    payload = {
        "paper": ["The bounded encoding is that of the Lorenz-96 pilot in climate/lorenz96_followups.py; the circuit classifier follows "
                  + "; ".join(M.CircuitClassifier.papers) + "."],
        "what_is_simulated": "An eight-qubit circuit classifier, simulated exactly as a state vector without shots or device noise, and classical "
                             "networks of the same size.",
        "scene": scene.title, "classes": scene.classes,
        "setup": {"partition": "held-out blocks, as in run.py", "training_pixels_per_class": PER_CLASS, "seeds": seeds,
                  "held_out_pixels": int(len(scene.test_index)), "encodings": ENCODINGS, "phase_limit": PHASE_LIMIT,
                  "training": "circuit: 100 epochs, rate 0.1, batch 256; MLP: 150 epochs, rate 0.02, batch 128 (the settings of methods.py); nothing tuned",
                  "fields": "train: the training pixels; in_region: unseen labelled pixels of the training blocks; held_out: the held-out blocks; "
                            "gap: in_region minus held_out. Overall accuracy in percent; the _average fields are the mean of the class accuracies."},
        "order": list(ORDER), "labels": LABELS, "details": records[0]["details"], "pairs": [list(p) for p in PAIRS],
        "runs": runs, "paired_differences": differences, "paired_gap_differences": gaps,
        "inputs_outside_the_training_range": dict(shift, note="_any: share of pixels, in percent, with at least one of the eight inputs outside "
                                                              "the 1st to 99th percentile range of the training pixels; _count: mean number of such inputs"),
        "checks": {"largest_difference_from_advantage_check": check},
        "runtime_seconds": float(sum(sum(r["runs"][key]["fit_s"]) for r in records for key in ORDER)),
    }
    save_json(RESULTS / f"{scene.name}_encoding.json", payload)
    np.savez_compressed(RESULTS / f"{scene.name}_encoding_maps.npz", **maps)
    print(f"wrote {RESULTS / (scene.name + '_encoding.json')}; largest difference from advantage_check.py {check}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--draws", type=int, nargs="+", help="run only these training draws and save them as a part")
    parser.add_argument("--merge", action="store_true", help="combine the parts of all draws into the result file")
    parser.add_argument("--parts", default=str(DATA / "encoding_parts"), help="folder of the parts")
    args = parser.parse_args()
    torch.set_num_threads(1)  # methods.py asks for three; the draws run side by side
    scene = load_scene(args.scene)
    folder = pathlib.Path(args.parts)
    if not args.merge:
        draws = args.draws if args.draws is not None else list(SEEDS)
        started = time.strftime("%H:%M:%S")
        record, maps = run(scene, draws, lambda message: print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{args.scene}_draws_{draws[0]}.json").write_text(json.dumps(record), encoding="utf-8")
        if maps:
            np.savez_compressed(folder / f"{args.scene}_draws_{draws[0]}.npz", **maps)
        print(f"started {started}, done {time.strftime('%H:%M:%S')}", flush=True)
    if args.merge or args.draws is None:
        merge(scene, folder)


if __name__ == "__main__":
    main()
