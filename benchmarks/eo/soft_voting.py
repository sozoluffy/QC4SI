"""Compare hard and calibrated probability voting on Berlin's patch grid.

Reproduce the selected classical heads from the source benchmark. Calibrate
out-of-fold EuroSAT scores. EuroSAT has no patch adjacency, so the voting
radius, spectral scale and soft blend are fixed before Berlin scoring.
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import common as C
from methods import Boosted
from eo.run import Reduced
from qc4eo.probability_voting import VotingGrid, class_boundaries, map_metrics
from qc4eo.voting import whitened_guide


RAW = ("raw", 0, 0.0, 0.0)
CALIBRATED = ("soft", 0, 0.0, 0.0)
HARD = ("hard", 2, 1.0, 1.0)
SOFT = ("soft", 2, 1.0, 0.5)
SETTINGS = {"baseline": RAW, "calibrated": CALIBRATED, "hard": HARD, "soft": SOFT}
TREE_CLASSES = ("Other cover", "Tree cover")


def three_class_training(y, classes, train):
    target = np.array([C.THREE_CLASSES.index(name) if name in C.THREE_CLASSES else 2 for name in classes])[y]
    named = train[target[train] != 2]
    other = [k for k, name in enumerate(classes) if name not in C.THREE_CLASSES]
    per_class = round(max(np.bincount(target[named])) / len(other))
    rng = np.random.default_rng(0)
    rest = [rng.choice(train[y[train] == k], per_class, replace=False) for k in other]
    return target, np.sort(np.concatenate([named] + rest))


def forest_training(y, classes, train, seed):
    target = (y == classes.index("Forest")).astype(int)
    rng = np.random.default_rng(seed)
    subset = [rng.choice(train[target[train] == k], 500, replace=False) for k in (0, 1)]
    return target, np.sort(np.concatenate(subset))


def head_scores(task, x, y, target, seed):
    if task == "three":
        model = LogisticRegression(C=1.0, max_iter=3000).fit(x, y)
        return model.predict(target), model.decision_function(target)
    features = Reduced(x)
    ensemble = Boosted("stump", "all")
    ensemble.fit(features, x, y + 1, seed)
    rows = features.spectra(target)
    votes = np.zeros((len(rows), 2))
    for learner, alpha in zip(ensemble.learners, ensemble.alphas):
        votes[np.arange(len(rows)), learner.predict(rows)] += alpha
    return votes.argmax(1), votes / votes.sum(axis=1, keepdims=True)


def calibrated(task, x, y, target, seed):
    """Fit a multinomial or binary calibrator on source-only held-out scores."""
    oof = np.empty((len(x), len(np.unique(y))))
    folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    for source, held in folds.split(x, y):
        _, oof[held] = head_scores(task, x[source], y[source], x[held], seed)
    calibrator = LogisticRegression(C=1.0, max_iter=1000).fit(oof, y)
    head, scores = head_scores(task, x, y, target, seed)
    return head, calibrator.predict_proba(scores)


def run_task(task, source, target, training, y, truth, archived, grid, weights, maps, seeds):
    labels = C.THREE_CLASSES if task == "three" else TREE_CLASSES
    clear = truth >= 0
    boundary = class_boundaries(truth.reshape(maps["grid"]), unknown=-1).ravel()[clear]
    maps[f"truth__{task}"] = truth.reshape(maps["grid"])
    maps[f"test__{task}"] = clear.reshape(maps["grid"])
    model = "ResNet18 + logistic regression" if task == "three" else "ResNet18 + AdaBoost decision stumps"
    label_map = {"baseline": model, "hard": "Hard vote", "soft": "Calibrated soft vote", "calibrated": "Calibrated, no vote"}
    runs = []
    for seed in seeds:
        subset = training(seed)
        before, probability = calibrated(task, source[subset], y[subset], target, seed)
        predictions = {kind: grid.predict(before, probability, setting, weights, preserve=0.9)
                       for kind, setting in SETTINGS.items()}
        scores = {kind: map_metrics(truth[clear], prediction[clear], len(labels), boundary)
                  for kind, prediction in predictions.items()}
        if task == "tree":
            for kind, prediction in predictions.items():
                positive = prediction[clear] == 1
                scores[kind]["forest_precision"] = 100.0 * float(np.mean(truth[clear][positive] == 1)) if positive.any() else None
                scores[kind]["forest_recall"] = scores[kind]["per_class_recall"][1]
            probs = probability[grid.at_center]
            aggregate = weights[SOFT[1:3]] @ probability
            margin = np.abs(probs[:, 0] - probs[:, 1])
            mix = SOFT[3] * (1 - margin) * (probs.max(axis=1) < 0.9)
            soft = probs + mix[:, None] * (aggregate - probs)
            scores["calibrated"]["forest_average_precision"] = 100.0 * float(average_precision_score(truth[clear], probs[clear, 1]))
            scores["soft"]["forest_average_precision"] = 100.0 * float(average_precision_score(truth[clear], soft[clear, 1]))
        record = {"seed": seed, "training_patches": len(subset), "scores": scores}
        if seed == seeds[0]:
            if archived is not None:
                past_label, past_map = archived
                predictions["classical_reference"] = past_map
                label_map["classical_reference"] = past_label
                record["classical_reference"] = map_metrics(truth[clear], past_map[clear], len(labels), boundary)
            for kind, prediction in predictions.items():
                maps[f"{kind}__{task}"] = prediction.reshape(maps["grid"]).astype(np.uint8)
        runs.append(record)
        print(task, seed, {kind: round(value["average_accuracy"], 2) for kind, value in scores.items()}, flush=True)
    metrics = ("overall_accuracy", "average_accuracy", "macro_f1", "boundary_accuracy", "forest_precision", "forest_recall", "forest_average_precision")
    summary = {}
    for kind in SETTINGS:
        summary[kind] = {}
        for metric in metrics:
            values = [r["scores"][kind].get(metric) for r in runs]
            if all(v is not None for v in values):
                summary[kind][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "values": values}
    return {"classes": labels, "reference": "ESA WorldCover 2021" if task == "tree" else "OpenStreetMap land use and ESA WorldCover 2021",
            "reference_patches": int(clear.sum()), "map_model_labels": label_map, "runs": runs, "summary": summary}


def main():
    started = time.perf_counter()
    images, y, classes = C.load_eurosat()
    train, _ = C.stratified_split(y)
    features = C.cached_features("eurosat", images)
    scene, _ = C.load_scene()
    patches, shape = C.cut_patches(C.match_statistics(scene, images[train]))
    target = C.cached_features("berlin", patches)
    del images, patches
    centers = np.arange(len(target))
    grid = VotingGrid(centers, shape, np.zeros(len(target), dtype=int), settings=(HARD[1:3],))
    guide = whitened_guide(features[train], target)
    weights = grid.weights(guide, settings=(HARD[1:3],))
    scaler = StandardScaler().fit(features[train])
    source, target = scaler.transform(features), scaler.transform(target)
    maps = {"grid": np.array(shape)}
    with np.load(C.RESULTS / "berlin_tree_boosting.npz") as archive:
        fraction = archive["tree_fraction"]
    tree_truth = np.where(fraction > 0.9, 1, np.where(fraction < 0.1, 0, -1))
    with np.load(C.RESULTS / "berlin_three_osm.npz") as archive:
        three_truth = archive["reference"].astype(int)
    with np.load(C.RESULTS / "berlin_three_maps.npz") as archive:
        archived_cnn = ("Archived three-class CNN control (draw 0)", archive["cnn_control"].astype(int))
    three_target, three_subset = three_class_training(y, classes, train)
    tree_target, _ = forest_training(y, classes, train, 0)
    with threadpool_limits(limits=1):
        results = {
            "three": run_task("three", source, target, lambda _: three_subset, three_target, three_truth,
                              archived_cnn, grid, weights, maps, (0,)),
            "tree": run_task("tree", source, target, lambda seed: forest_training(y, classes, train, seed)[1],
                             tree_target, tree_truth, None, grid, weights, maps, (0, 1, 2)),
        }
    payload = {"scene": "Western Berlin, 26 June 2026", "protocol": __doc__, "tasks": results, "settings": SETTINGS,
               "label_convention": "0-based class IDs; -1 unscored in reference", "metric_units": "percent",
               "limitations": "One scene. Reference polygons and land cover contain label and temporal mismatch. Patches overlap by half."
                              " Tree and three-class heads were chosen by the strongest source balanced accuracy among the previously tested"
                              " classical heads. The archived CNN won on the earlier Berlin reference and is displayed as a historical comparator."
                              " Results are descriptive for this scene. Strongest classifiable prior CNN has no saved probability outputs.",
               "runtime_seconds": round(time.perf_counter() - started, 1)}
    (C.RESULTS / "berlin_soft_voting.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(C.RESULTS / "berlin_soft_voting_maps.npz", **maps)


if __name__ == "__main__":
    main()
