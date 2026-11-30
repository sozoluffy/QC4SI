"""Boosting on a hyperspectral scene: the conventional algorithms next to ensembles of small circuits.

    python benchmarks/hyperspectral/boosting.py --scene pavia_u
    python benchmarks/hyperspectral/boosting.py --scene indian_pines

The suite already has QBoost, where a QUBO picks a subset of decision stumps (``run.py``). This
script adds what it should be read against, under the same protocol (held-out blocks, 100 training
pixels per class, three training draws):

* AdaBoost (multi-class SAMME) with decision stumps and with depth-3 trees, and gradient boosting
  in its classical and histogram-based forms, on all bands;
* the tree-based algorithms again on the eight PCA features the circuits receive;
* AdaBoost whose weak learners are four-qubit circuits, as in the quantum AdaBoost of Wang et al.
  (2024). Its controls: the same boosting with MLPs of equal parameter count and with MLPs of
  equal read-out width (four hidden units), and all three kinds of learner bagged with equal
  votes, which shows what the reweighting itself adds.

Rounds, tree depth, and the gradient-boosting learning rate are fixed in advance at standard
values. The learning rate of the network learners is chosen by cross-validation on the training
pixels, with folds grouped by block. Circuits are simulated exactly, without noise or shots.

Writes ``<scene>_boosting.json`` and the predicted maps of training draw 0 to
``<scene>_boosting_maps.npz``; ``figures.py`` draws both.
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np

from common import RESULTS, Features, Scene, Timer, save_json, score
import methods as M
from run import summarize

warnings.filterwarnings("ignore")

TREE_ROUNDS = (1, 2, 5, 10, 20, 50, 100, 200)
NETWORK_ROUNDS = (1, 2, 3, 5, 7, 10, 15, 20, 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="pavia_u", choices=["pavia_u", "indian_pines"])
    parser.add_argument("--seeds", type=int, default=3, help="number of training draws")
    parser.add_argument("--per-class", type=int, default=100, help="training pixels per class")
    parser.add_argument("--only", default="", help="comma-separated keys of methods to run; the saved results of the others are kept")
    args = parser.parse_args()
    only = set(filter(None, args.only.split(",")))
    scene = Scene(args.scene)
    labelled = np.flatnonzero(scene.labels > 0)
    held_out = ~scene.train_region[labelled]
    y = scene.labels[labelled]
    raw, maps = {}, {}
    for seed in range(args.seeds):
        train = scene.sample_training(args.per_class, seed)
        feats = Features(scene, train)
        unseen = ~np.isin(labelled, train)
        for method in M.boosting_methods():
            if only and method.key not in only:
                continue
            method.groups = scene.block_id[train]
            checkpoints = NETWORK_ROUNDS if method.rounds <= max(NETWORK_ROUNDS) else TREE_ROUNDS
            entry = raw.setdefault(method.key, {"method": method, "held_out": [], "in_region": [], "curve": [], "seconds": [], "extra": []})
            with Timer() as timer:
                method.fit(feats, scene.cube[train], scene.labels[train], seed)
                staged = method.staged_predict(feats, scene.cube[labelled], checkpoints)
            prediction = staged[max(staged)]
            entry["seconds"].append(timer.seconds)
            entry["held_out"].append(score(y[held_out], prediction[held_out], scene.num_classes))
            entry["in_region"].append(score(y[~held_out & unseen], prediction[~held_out & unseen], scene.num_classes))
            # Boosting may stop early; later checkpoints then keep the final ensemble.
            entry["curve"].append([100.0 * float((staged[min(c, max(staged))][held_out] == y[held_out]).mean()) for c in checkpoints])
            entry["rounds"] = list(checkpoints)
            entry["extra"].append(method.extra)
            if seed == 0:
                maps[method.key] = method.predict(feats, scene.cube).astype(np.uint8)
            print(f"seed {seed}  {method.label:48s} held-out {entry['held_out'][-1]['overall_accuracy']:5.1f}  "
                  f"in-region {entry['in_region'][-1]['overall_accuracy']:5.1f}  {timer.seconds:6.1f}s  {method.extra}", flush=True)

    records = {}
    for key, entry in raw.items():
        method = entry["method"]
        curve = np.array(entry["curve"])
        records[key] = {
            "label": method.label, "family": method.family, "papers": list(method.papers), "note": method.note,
            "weak_learner": method.learner if isinstance(method, M.Boosted) else "regression trees", "inputs": method.inputs,
            "held_out": summarize(entry["held_out"]), "in_region": summarize(entry["in_region"]),
            "rounds": entry["rounds"], "held_out_by_round": {"mean": curve.mean(0).tolist(), "std": curve.std(0).tolist()},
            "seconds_per_run": float(np.mean(entry["seconds"])), "details_per_draw": entry["extra"],
        }
    if only:  # keep what was saved for the other methods, in the reporting order
        saved = json.loads((RESULTS / f"{scene.name}_boosting.json").read_text())["methods"]
        maps = {**dict(np.load(RESULTS / f"{scene.name}_boosting_maps.npz")), **maps}
        records = {m.key: records.get(m.key) or saved[m.key] for m in M.boosting_methods() if m.key in records or m.key in saved}
    save_json(RESULTS / f"{scene.name}_boosting.json", {
        "scene": scene.title,
        "protocol": {
            "training_pixels_per_class": args.per_class, "training_draws": args.seeds, "held_out_pixels": int(held_out.sum()),
            "classes": scene.classes,
            "fixed_in_advance": "200 rounds for trees and 30 for networks; depth-1 and depth-3 trees; gradient boosting at learning rate 0.1; "
                                "30 epochs per network learner",
            "chosen_on_training_data": "learning rate of the network learners (0.03, 0.1, 0.3, 1.0), by three-fold cross-validation grouped by block",
            "simulation": "Exact state-vector simulation without noise or shot sampling.",
            "not_implemented": "The quantum boosting algorithm of Arunachalam & Maity (2020) speeds up the search for each weak learner on a "
                               "fault-tolerant computer; it returns the classifier AdaBoost returns, so it has no accuracy of its own to report.",
        },
        "methods": records,
    })
    np.savez_compressed(RESULTS / f"{scene.name}_boosting_maps.npz", **maps)
    print("wrote", RESULTS / f"{scene.name}_boosting.json")


if __name__ == "__main__":
    main()
