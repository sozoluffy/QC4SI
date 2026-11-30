"""Does a deeper circuit, one without a closed form, do anything an RBF kernel does not?

    python benchmarks/hyperspectral/deep_projected.py --protocol blocks --depths 1 2 3 4
    python benchmarks/hyperspectral/deep_projected.py --protocol standard --depths 1 2 3

``projected_study.py`` tests a projected quantum kernel (Huang et al. 2021) whose circuit has one
layer and a closed form, and ``projected_check.py`` shows that at the settings validation chooses
it is an RBF kernel in another notation. This script repeats the layer: each layer is a Hadamard
on every qubit followed by the same nearest-neighbour phase unitary. From the second layer on
there is no closed form, and the one-qubit expectation values <X>, <Y>, <Z> are computed with the
exact matrix-product-state simulator of ``qc4eo/mps.py`` (bond dimension 2**depth, nothing
truncated, one qubit per input: 200 on the held-out blocks, 197 on the standard sets).

The protocol is that of ``projected_study.py``, so the numbers can be set side by side: the same
Indian Pines inputs, training draws, folds, grids of kernel width and C, and the same two classical
controls on the same inputs. The grid of encoding scales is that study's five values with two
added between its steps, 0.1 and 0.4: a first run showed the validation accuracy of the deeper
circuits peaking at 0.2 and falling by 0.8, with nothing in between. (No test pixel of the held-out
blocks had been scored when they were added.) For each depth the setting is chosen by
cross-validation on the training pixels and saved before the test pixels are scored. Depth 1 uses
the closed form; restricted to the five scales of the earlier study, it and the controls must
reproduce that study exactly, which the script checks.

Beside the headline, every encoding scale is reported with its own best width and C, because the
question has two parts: where on the scale axis the circuit stops being an RBF kernel, and what
happens to the accuracy there. For each depth and scale the script measures, on training pixels,

* the distance of the kernel matrix from the nearest RBF kernel on the same inputs, as a share of
  the kernel's own spread;
* how much an expectation value differs between pixels, in units of the shot noise of one estimate
  at 10,000 shots. This is where concentration shows: if a deep circuit sends every pixel to
  nearly the same one-qubit states, nothing is left to measure;
* the accuracy when every expectation value is sampled with 10,000 shots.

The simulation is exact and classical. A circuit of fixed depth on a chain is cheap to simulate
whether or not it has a closed form, so nothing here bears on quantum advantage. The shot model is
independent binomial sampling of each expectation value, without device noise.

Writes ``indian_pines_deep_projected_<protocol>.json`` and, for the maps of training draw 0,
``deep_projected_maps_<protocol>.npz`` (``--maps-only`` writes the maps from a finished run);
``figures.py`` draws both.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings

import numpy as np
import torch
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS, Scene, StandardScene, save_json, score
from features_study import build_features
from local_context import matrices
from projected_check import nearest_rbf_gap
from projected_study import CS, SCALES, WIDTHS, embed, gamma_base, noisy_measurements
from qc4eo.mps import bond_dimension, chain_expectations
from qc4eo.projected_kernel import projected_features

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

COUPLING = 0.5  # the value of the entangling chain in projected_study.py
SHOTS = 10000
CONTROLS = ("raw_rbf", "polynomial_rbf")
# The five scales of projected_study.py and two between its steps. The two were added after the validation curves of a first
# run were seen. No test pixel of the held-out blocks had been scored then; the standard-set scores of that run had been
# printed, and the settings chosen and the scores are the same with the larger grid.
DEEP_SCALES = tuple(sorted(set(SCALES) | {0.1, 0.4}))


def features(x, model, scale):
    """Inputs of the Gaussian kernel: the data for the controls, one-qubit expectation values for the circuits."""
    if model in CONTROLS:
        return embed(x, model, scale)
    depth = int(model.split("_")[1])
    return projected_features(x, scale, COUPLING) if depth == 1 else chain_expectations(x, scale, COUPLING, depth, chunk=128, workers=4)


def scales_of(model):
    return (0.0,) if model in CONTROLS else DEEP_SCALES


def tune(folds, y, models):
    """Cross-validated accuracy of every (scale, width, C) of every model; ``folds`` holds standardized (train, validation) inputs."""
    candidates = {m: list(itertools.product(scales_of(m), WIDTHS, CS)) for m in models}
    totals = {m: np.zeros(len(candidates[m])) for m in models}
    for (x, v), (a, b) in folds:
        for model in models:
            for scale in scales_of(model):
                phi, val = features(x, model, scale), features(v, model, scale)
                d_train, d_val = euclidean_distances(phi, squared=True), euclidean_distances(val, phi, squared=True)
                for width, C in itertools.product(WIDTHS, CS):
                    gamma = gamma_base(phi) * width
                    prediction = SVC(kernel="precomputed", C=C).fit(np.exp(-gamma * d_train), y[a]).predict(np.exp(-gamma * d_val))
                    totals[model][candidates[model].index((scale, width, C))] += float((prediction == y[b]).sum()) / len(y)
    return candidates, totals


def diagnose(x, phi, gamma):
    """On training pixels: how far the kernel is from an RBF kernel, and how much its features differ between pixels."""
    off = ~np.eye(len(x), dtype=bool)
    kernel = np.exp(-gamma * euclidean_distances(phi, squared=True))[off]
    distances = euclidean_distances(x, squared=True)[off]
    gap = nearest_rbf_gap(kernel, distances)
    spread, variation = float(kernel.std()), float(phi.std(0).mean())
    return {"mean_gap_to_nearest_rbf_kernel": gap, "kernel_value_spread": spread,
            "gap_percent_of_spread": 100.0 * gap / spread if spread > 1e-12 else None,
            "variation_between_pixels": variation, "variation_in_units_of_shot_noise": variation * float(np.sqrt(SHOTS))}


def draw(scene, protocol, seed):
    """Training pixels, test pixels, and the feature matrix of one training draw."""
    if protocol == "standard":
        return scene.train_index, scene.test_index, build_features(scene, "morphology", scene.train_index, False)
    return scene.sample_training(100, seed), scene.test_index, matrices(scene, True)["mean3"]


def save_maps(scene, protocol, models, chosen=None, expected=None):
    """Predictions on the test pixels of training draw 0 at the validated settings, for the map figures. Nothing is chosen here."""
    train, test, matrix = draw(scene, protocol, 0)
    chosen = chosen or json.loads((RESULTS / f"deep_projected_selection_{protocol}_0.json").read_text())
    expected = expected or json.loads((RESULTS / f"indian_pines_deep_projected_{protocol}.json").read_text())["runs"][0]["scores"]
    scaler = StandardScaler().fit(matrix[train])
    x, xtest, y = scaler.transform(matrix[train]), scaler.transform(matrix[test]), scene.labels[train]
    maps = {"test": test}
    for model in models:
        params = chosen[model]
        phi, target = features(x, model, params["encoding_scale"]), features(xtest, model, params["encoding_scale"])
        prediction = SVC(C=params["C"], gamma=gamma_base(phi) * params["width_multiplier"]).fit(phi, y).predict(target)
        found = score(scene.labels[test], prediction, scene.num_classes)["overall_accuracy"]
        assert abs(found - expected[model]) < 1e-9, f"{model}: the map scores {found}, the study {expected[model]}"
        maps[model] = prediction.astype(np.uint8)
    np.savez_compressed(RESULTS / f"deep_projected_maps_{protocol}.npz", **maps)
    print("wrote", RESULTS / f"deep_projected_maps_{protocol}.npz", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--protocol", default="blocks", choices=["blocks", "standard"])
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--maps-only", action="store_true", help="save the maps of training draw 0 from the saved selection, without re-running the study")
    args = parser.parse_args()
    start = time.time()
    depths = sorted(args.depths)
    models = list(CONTROLS) + [f"depth_{d}" for d in depths]
    scene = StandardScene() if args.protocol == "standard" else Scene("indian_pines")
    if args.maps_only:
        return save_maps(scene, args.protocol, models)
    pending = []
    for seed in range(1 if args.protocol == "standard" else 3):
        train, test, matrix = draw(scene, args.protocol, seed)
        y = scene.labels[train]
        if args.protocol == "blocks":
            splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(train, y, scene.block_id[train]))
            assert all(set(scene.block_id[train[a]]).isdisjoint(scene.block_id[train[b]]) for a, b in splits)
        else:
            splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y))
        folds = []
        for a, b in splits:  # scaling, and on the standard sets the features themselves, are refitted inside each fold
            fold_matrix = matrix if args.protocol == "blocks" else build_features(scene, "morphology", train[a], False)
            scaler = StandardScaler().fit(fold_matrix[train[a]])
            folds.append(((scaler.transform(fold_matrix[train[a]]), scaler.transform(fold_matrix[train[b]])), (a, b)))
        candidates, totals = tune(folds, y, models)
        chosen = {}
        for model in models:
            best = int(np.argmax(totals[model]))
            scale, width, C = candidates[model][best]
            by_scale = {}
            for s in scales_of(model):  # the best width and C at every encoding scale, for the sweep
                index = max((i for i, c in enumerate(candidates[model]) if c[0] == s), key=lambda i: totals[model][i])
                by_scale[str(s)] = {"width_multiplier": candidates[model][index][1], "C": candidates[model][index][2],
                                    "validation_accuracy": 100.0 * float(totals[model][index])}
            chosen[model] = {"encoding_scale": scale, "width_multiplier": width, "C": C, "validation_accuracy": 100.0 * float(totals[model][best]),
                             "by_scale": by_scale}
            # What the grid of projected_study.py alone would have chosen, for the check against that study.
            index = max((i for i, c in enumerate(candidates[model]) if c[0] in (0.0,) + tuple(SCALES)), key=lambda i: totals[model][i])
            chosen[model]["on_the_earlier_grid"] = dict(zip(("encoding_scale", "width_multiplier", "C"), candidates[model][index]))
        save_json(RESULTS / f"deep_projected_selection_{args.protocol}_{seed}.json", chosen)
        print(f"{args.protocol} draw {seed}: selection saved ({round(time.time() - start)} s)", flush=True)
        pending.append((seed, train, test, matrix, y, chosen))

    runs = []
    for seed, train, test, matrix, y, chosen in pending:  # only now are test pixels scored
        scaler = StandardScaler().fit(matrix[train])
        x, xtest = scaler.transform(matrix[train]), scaler.transform(matrix[test])
        truth = scene.labels[test]

        def accuracy(phi, target, params, shots=None, shot_seed=0):
            if shots is not None:
                rng = np.random.default_rng(shot_seed)
                phi, target = noisy_measurements(phi, shots, rng), noisy_measurements(target, shots, rng)
            model = SVC(C=params["C"], gamma=gamma_base(phi) * params["width_multiplier"]).fit(phi, y)
            return score(truth, model.predict(target), scene.num_classes)["overall_accuracy"]

        record = {"seed": seed, "training_pixels": int(len(train)), "test_pixels": int(len(test)), "inputs": int(x.shape[1]), "parameters": chosen,
                  "scores": {}, "scores_on_the_earlier_grid": {}, "shot_scores": {}, "sweep": {}}
        for model in models:
            sweep = {}
            for scale in scales_of(model):
                phi, target = features(x, model, scale), features(xtest, model, scale)
                params = chosen[model]["by_scale"][str(scale)]
                entry = {"accuracy": accuracy(phi, target, params), **params}
                if model not in CONTROLS:
                    entry["accuracy_with_shots"] = accuracy(phi, target, params, SHOTS, 20000 + 100 * seed)
                    entry.update(diagnose(x, phi, gamma_base(phi) * params["width_multiplier"]))
                    if scale == chosen[model]["encoding_scale"]:  # the validated setting, with three independent sets of measurements
                        record["shot_scores"][model] = [accuracy(phi, target, chosen[model], SHOTS, 10000 + 100 * seed + k) for k in range(3)]
                sweep[str(scale)] = entry
                if scale == chosen[model]["encoding_scale"]:
                    record["scores"][model] = accuracy(phi, target, chosen[model])
                if scale == chosen[model]["on_the_earlier_grid"]["encoding_scale"] and (model in CONTROLS or model == "depth_1"):
                    record["scores_on_the_earlier_grid"][model] = accuracy(phi, target, chosen[model]["on_the_earlier_grid"])
            record["sweep"][model] = sweep
            print(f"{args.protocol} draw {seed}  {model:15s} chosen scale {chosen[model]['encoding_scale']:<7} test {record['scores'][model]:5.1f}"
                  + (f"   with {SHOTS} shots {np.mean(record['shot_scores'][model]):5.1f}" if model in record["shot_scores"] else "")
                  + f"   ({round(time.time() - start)} s)", flush=True)
        runs.append(record)

    summary = {}
    for model in models:
        values = np.array([r["scores"][model] for r in runs])
        summary[model] = {"mean": float(values.mean()), "std": float(values.std()), "values": values.tolist(),
                          "chosen_scales": [r["parameters"][model]["encoding_scale"] for r in runs]}
        if model not in CONTROLS:
            shots = np.array([r["shot_scores"][model] for r in runs])
            summary[model]["with_shots"] = {"mean": float(shots.mean()), "std": float(shots.mean(1).std()), "values": shots.tolist()}
            summary[model]["bond_dimension"] = bond_dimension(int(model.split("_")[1]))
    sweep = {}
    for model in models:
        if model in CONTROLS:
            continue
        sweep[model] = {}
        for scale in DEEP_SCALES:
            cells = [r["sweep"][model][str(scale)] for r in runs]
            stat = lambda key: {"mean": float(np.mean([c[key] for c in cells])), "std": float(np.std([c[key] for c in cells]))}
            gaps = [c["gap_percent_of_spread"] for c in cells if c["gap_percent_of_spread"] is not None]
            sweep[model][str(scale)] = {"accuracy": stat("accuracy"), "accuracy_with_shots": stat("accuracy_with_shots"),
                                        "gap_percent_of_spread": {"mean": float(np.mean(gaps)), "std": float(np.std(gaps))} if gaps else None,
                                        "variation_in_units_of_shot_noise": stat("variation_in_units_of_shot_noise")}
    # Depth 1 and the controls repeat projected_study.py on the same draws and folds: they must give its numbers.
    earlier = json.loads((RESULTS / "indian_pines_projected.json").read_text())["protocols"][args.protocol]["summary"]
    same = {model: bool(np.allclose([r["scores_on_the_earlier_grid"][model] for r in runs], earlier[name]["values"])) for model, name in
            (("raw_rbf", "raw_rbf"), ("polynomial_rbf", "polynomial_rbf"), ("depth_1", "chain_projection")) if model in summary}
    save_json(RESULTS / f"indian_pines_deep_projected_{args.protocol}.json", {
        "design": __doc__, "paper": "Huang et al. 2021, Power of data in quantum machine learning",
        "protocol": args.protocol, "depths": depths, "coupling": COUPLING, "shots": SHOTS,
        "grid": {"encoding_scales": DEEP_SCALES, "encoding_scales_of_the_earlier_study": SCALES, "width_multipliers": WIDTHS, "C": CS},
        "simulation": "Exact: the closed form at depth 1, a matrix product state of bond dimension 2**depth, without truncation, at larger depth.",
        "reproduces_projected_study": same, "runs": runs, "summary": summary, "sweep": sweep, "seconds": round(time.time() - start, 1),
    })
    print("reproduces projected_study.py:", same, flush=True)
    save_maps(scene, args.protocol, models, runs[0]["parameters"], runs[0]["scores"])
    print("wrote", RESULTS / f"indian_pines_deep_projected_{args.protocol}.json")


if __name__ == "__main__":
    main()
