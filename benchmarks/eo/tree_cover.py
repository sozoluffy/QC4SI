"""Tree cover as a boosting problem: conventional boosting, QBoost, and boosted circuits on one binary task.

    python benchmarks/eo/tree_cover.py

``run.py`` detects forest with QBoost, where a QUBO picks a subset of decision stumps, and
compares it with AdaBoost only. This script puts the whole family side by side on the same
images: AdaBoost with decision stumps and gradient boosting on the 512 backbone features,
QBoost, and AdaBoost whose weak learners are four-qubit circuits, with its controls (MLPs of
equal parameter count and of equal read-out width, boosted and bagged, and the circuits bagged).

Every model is trained on the same class-balanced draw of 500 forest and 500 other EuroSAT
training patches, three draws (the circuit ensembles set the budget: each needs about three
minutes at this size). It is scored on the EuroSAT test split and then applied to the
Berlin scene, where its decision is compared with WorldCover on the patches that are either
at least 90% or at most 10% tree cover.

Rounds and tree depth are fixed in advance; the learning rate of the network learners is chosen
by cross-validation on the training patches. Circuits are simulated exactly, and the QUBO is
solved by simulated annealing.

Writes ``tree_cover_boosting.json`` and the Berlin decisions of draw 0 to
``berlin_tree_boosting.npz``; ``figures_eo.py`` draws them.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler

import common as C
import methods as H  # hyperspectral/methods.py

# eo/run.py holds the wrappers and the QBoost tree-cover model. It is loaded by path because
# ``common`` puts the hyperspectral folder, which has its own ``run.py``, first on the import path.
_spec = importlib.util.spec_from_file_location("eo_run", pathlib.Path(__file__).with_name("run.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

warnings.filterwarnings("ignore")

PER_CLASS = 500
NAMES = {"all_inputs": "512 backbone features", "few_inputs": "8 PCA features"}
BUILDERS = [lambda: H.Boosted("stump", "all", **NAMES), lambda: H.GradientBoosted("all", **NAMES),
            lambda: H.Boosted("mlp", "angles", **NAMES), lambda: H.Boosted("mlp4", "angles", **NAMES),
            lambda: H.Boosted("circuit", "angles", **NAMES), lambda: H.Boosted("mlp", "angles", bagged=True, **NAMES),
            lambda: H.Boosted("mlp4", "angles", bagged=True, **NAMES), lambda: H.Boosted("circuit", "angles", bagged=True, **NAMES),
            # Classical models on the eight inputs the circuits and MLPs receive.
            lambda: H.Boosted("tree", "angles", **NAMES), lambda: H.GradientBoosted("angles", **NAMES), H.SvmReduced]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default="", help="comma-separated keys of models to run; the saved results of the others are kept")
    only = set(filter(None, parser.parse_args().only.split(",")))
    start = time.time()
    images, labels, classes = C.load_eurosat()
    train, test = C.stratified_split(labels)
    forest = (labels == classes.index("Forest")).astype(int)
    features = C.cached_features("eurosat", images)
    scaler = StandardScaler().fit(features[train])
    scene, cover = C.load_scene()
    patches, grid = C.cut_patches(C.match_statistics(scene, images[train]))
    x_train, x_test = R.Inputs(scaler.transform(features[train]), None), R.Inputs(scaler.transform(features[test]), None)
    x_scene = R.Inputs(scaler.transform(C.backbone_features(patches)), None)
    del images, patches

    lookup = np.zeros(256)
    lookup[10] = 1.0
    fraction = C.cut_patches(lookup[cover])[0].mean((1, 2))
    clear, truth = (fraction > 0.9) | (fraction < 0.1), fraction > 0.5

    def scores(on_test, on_scene):
        on_test, on_scene, y = np.asarray(on_test, bool), np.asarray(on_scene, bool), forest[test].astype(bool)
        recall = lambda prediction, target: [float(prediction[target].mean()), float((~prediction)[~target].mean())]
        return {"eurosat_accuracy": 100.0 * float((on_test == y).mean()), "eurosat_balanced_accuracy": 100.0 * float(np.mean(recall(on_test, y))),
                "berlin_agreement": 100.0 * float((on_scene[clear] == truth[clear]).mean()),
                "berlin_balanced_agreement": 100.0 * float(np.mean(recall(on_scene[clear], truth[clear])))}

    raw, maps = {}, {}

    def record(key, label, family, papers, note, seed, on_test, on_scene, extra):
        entry = raw.setdefault(key, {"label": label, "family": family, "papers": list(papers), "note": note, "runs": [], "details_per_draw": []})
        entry["runs"].append(scores(on_test, on_scene))
        entry["details_per_draw"].append(extra)
        if seed == 0:
            maps[key] = np.asarray(on_scene, bool)
        print(f"draw {seed}  {label:52s} " + "  ".join(f"{k} {v:5.1f}" for k, v in entry["runs"][-1].items()), flush=True)

    for seed in range(3):
        for build in BUILDERS:
            model = build()
            if only and model.key not in only:
                continue
            head = R.Borrowed(build, model.key, model.label, model.family, model.papers, model.note, subset=PER_CLASS)
            head.fit(x_train, forest[train], seed)
            record(head.key, head.label, head.family, head.papers, head.note, seed, head.predict(x_test), head.predict(x_scene), head.extra)
        if only and "qboost" not in only:
            continue
        # QBoost on the same images (``Borrowed`` draws them the same way).
        rng = np.random.default_rng(seed)
        index = np.sort(np.concatenate([rng.choice(np.flatnonzero(forest[train] == c), PER_CLASS, replace=False) for c in (0, 1)]))
        tree = R.TreeCoverQBoost()
        selected, pool = tree.fit(R.Inputs(x_train.features[index], None), forest[train][index].astype(bool), seed)
        record("qboost", "QBoost: stumps chosen by a QUBO, 16 PCA features", "annealing", tree.papers,
               "A QUBO picks a subset of 288 decision stumps on 16 principal components of the backbone features; solved by simulated annealing.",
               seed, tree.predict(x_test), tree.predict(x_scene), {"weak_classifiers_selected": selected, "weak_classifiers_available": pool})

    summary = lambda runs, key: {"mean": float(np.mean([r[key] for r in runs])), "std": float(np.std([r[key] for r in runs]))}
    models = {key: {**{k: v for k, v in entry.items() if k != "runs"}, **{metric: summary(entry["runs"], metric) for metric in entry["runs"][0]}}
              for key, entry in raw.items()}
    if only:  # keep what was saved for the other models
        models = {**json.loads((C.RESULTS / "tree_cover_boosting.json").read_text())["models"], **models}
        maps = {**{k: v for k, v in np.load(C.RESULTS / "berlin_tree_boosting.npz").items() if k not in ("grid", "tree_fraction")}, **maps}
    (C.RESULTS / "tree_cover_boosting.json").write_text(json.dumps({
        "protocol": {
            "task": "Forest against the other nine EuroSAT classes",
            "training": f"{PER_CLASS} forest and {PER_CLASS} other patches drawn from the EuroSAT training split, the same draw for every model; three draws",
            "training_patches": 2 * PER_CLASS,
            "eurosat_test": {"patches": int(len(test)), "forest": int(forest[test].sum())},
            "berlin": "decision compared with ESA WorldCover 2021 on patches that are at least 90% or at most 10% tree cover",
            "berlin_patches_compared": int(clear.sum()), "berlin_patches_with_tree_cover": int(truth[clear].sum()),
            "fixed_in_advance": "200 rounds for trees and 30 for networks; decision stumps; gradient boosting at learning rate 0.1; 30 epochs per network learner",
            "chosen_on_training_data": "learning rate of the network learners (0.03, 0.1, 0.3, 1.0), by three-fold cross-validation",
            "simulation": "Exact state-vector simulation without noise or shot sampling; the QUBO is solved by simulated annealing.",
        },
        "models": models, "runtime_seconds": round(time.time() - start, 1),
    }, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(C.RESULTS / "berlin_tree_boosting.npz", grid=np.array(grid), tree_fraction=fraction, **maps)
    print("wrote", C.RESULTS / "tree_cover_boosting.json")


if __name__ == "__main__":
    main()
