"""Train every method on a hyperspectral scene and test it on blocks of the image it never saw.

    python benchmarks/hyperspectral/run.py --scene pavia_u
    python benchmarks/hyperspectral/run.py --scene indian_pines

Writes ``benchmarks/results/hyperspectral/json/<scene>.json`` and the predicted maps of training draw 0
(``<scene>_maps.npz``). The figures are drawn from those files by ``figures.py``.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np

from common import RESULTS, Features, Scene, Timer, save_json, score
import methods as M

warnings.filterwarnings("ignore")

SHORT = {
    "svm_all_bands": "SVM, all bands",
    "svm_reduced": "SVM, 8 features",
    "mlp_reduced": "MLP, 8 features",
    "quantum_kernel_zz": "Quantum kernel, ZZ",
    "quantum_kernel_product": "Quantum kernel,\nno entanglement"[:],
    "circuit_classifier": "Circuit classifier",
    "quantum_extreme_learning": "Quantum extreme\nlearning",
    "qubo_svm_ensemble": "QUBO SVM ensemble",
    "coreset_qubo_svm": "Coreset QUBO SVM",
    "qubo_band_selection": "QUBO band selection",
    "qboost": "QBoost",
    "mps_classifier": "Matrix product state",
    "tt_mlp_rank4": "Tensor-train MLP",
}


def summarize(scores):
    """Mean and standard deviation over training draws of each scalar metric."""
    out = {}
    for metric in ("overall_accuracy", "average_accuracy", "kappa"):
        values = [s[metric] for s in scores]
        out[metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    out["per_class_accuracy"] = np.mean([s["per_class_accuracy"] for s in scores], 0).round(2).tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="pavia_u", choices=["pavia_u", "indian_pines"])
    parser.add_argument("--seeds", type=int, default=3, help="number of training draws")
    parser.add_argument("--per-class", type=int, default=100, help="training pixels per class")
    args = parser.parse_args()
    scene = Scene(args.scene)
    labelled = np.flatnonzero(scene.labels > 0)
    held_out = ~scene.train_region[labelled]
    raw = {}
    maps = {}
    for seed in range(args.seeds):
        train = scene.sample_training(args.per_class, seed)
        feats = Features(scene, train)
        unseen = ~np.isin(labelled, train)
        y = scene.labels[labelled]
        for method in M.all_methods():
            entry = raw.setdefault(method.key, {"method": method, "held_out": [], "in_region": [], "control": [], "seconds": []})
            with Timer() as timer:
                method.fit(feats, scene.cube[train], scene.labels[train], seed)
                prediction = method.predict(feats, scene.cube[labelled])
            entry["seconds"].append(timer.seconds)
            entry["held_out"].append(score(y[held_out], prediction[held_out], scene.num_classes))
            entry["in_region"].append(score(y[~held_out & unseen], prediction[~held_out & unseen], scene.num_classes))
            entry["extra"] = method.extra
            if hasattr(method, "predict_control"):
                control = method.predict_control(feats, scene.cube[labelled])
                entry["control"].append(score(y[held_out], control[held_out], scene.num_classes))
            if seed == 0:
                maps[method.key] = method.predict(feats, scene.cube)
            print(f"seed {seed}  {method.label:40s} held-out {entry['held_out'][-1]['overall_accuracy']:5.1f}  "
                  f"in-region {entry['in_region'][-1]['overall_accuracy']:5.1f}  {timer.seconds:6.1f}s", flush=True)

    records = {}
    for key, entry in raw.items():
        method = entry["method"]
        records[key] = {
            "label": method.label, "short": SHORT[key], "family": method.family, "papers": list(method.papers),
            "note": method.note, "held_out": summarize(entry["held_out"]), "in_region": summarize(entry["in_region"]),
            "seconds_per_run": float(np.mean(entry["seconds"])), "details": entry["extra"],
        }
        if entry["control"]:
            records[key]["classical_control_held_out"] = summarize(entry["control"])
    order = sorted(records, key=lambda k: records[k]["held_out"]["overall_accuracy"]["mean"])

    save_json(RESULTS / f"{scene.name}.json", {
        "scene": scene.title,
        "protocol": {
            "training_pixels_per_class": args.per_class, "training_draws": args.seeds,
            "training_blocks": scene.train_blocks.tolist(), "block_grid": "see common.SCENES",
            "held_out_pixels": int(held_out.sum()), "classes": scene.classes, "classes_dropped": scene.dropped,
            "simulation": "Exact state-vector simulation without noise or shot sampling; QUBOs solved by simulated annealing.",
        },
        "methods": {key: records[key] for key in order[::-1]},
    })
    np.savez_compressed(RESULTS / f"{scene.name}_maps.npz", **{key: value.astype(np.uint8) for key, value in maps.items()})
    print("wrote", RESULTS / f"{scene.name}.json")


if __name__ == "__main__":
    main()
