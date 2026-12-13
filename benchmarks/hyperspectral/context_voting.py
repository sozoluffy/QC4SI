"""Paired held-out block test of spectral representations and calibrated spatial voting.

Run as ``python benchmarks/hyperspectral/context_voting.py --scene indian_pines``.
The Indian Pines run includes its original and three alternate partitions.
Each representation uses the same group folds and label draws. The result file
holds all representation × voting combinations, including the zero-vote controls.

Calibration. A vote on probabilities needs them calibrated, and a calibration must not
change which class the SVM predicts. The default is one temperature fitted on out-of-fold
scores (Guo et al. 2017). The first version of this script fitted a logistic regression on
those scores instead. Its folds are grouped by block, so a fold model has not seen every
class, and the regression learned from the filler score of the classes it had not seen: on
Kennedy Space Center it changed the class of four pixels in five. ``--calibration logistic``
reproduces that and writes to its own files; ``tests/test_probability_voting.py`` holds the case.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from common import DATA, RESULTS, SCENES, save_json
from bilateral_partitions import PARTITIONS, make_scene
from pavia_bilateral_transfer import block_means
from physics_features import Representation, load_scene
from projected_study import CS, WIDTHS, gamma_base
from qc4eo.probability_voting import VotingGrid, candidate_voters, class_boundaries, map_metrics
from qc4eo.voting import whitened_guide


FAMILIES = {
    "spectra": "Full spectra RBF SVM",
    "context": "Block-contained 3×3 spectra RBF SVM",
    "free_both": "Free mixture + residual RBF SVM",
    "pca_both": "PCA + residual RBF SVM",
    "mixture_residual": "Constrained mixture + residual RBF SVM",
}
COMPONENTS = (8, 16)
RAW, HARD, SOFT = candidate_voters()
CALIBRATED = SOFT[0]
VOTERS = {"hard": HARD, "soft": SOFT}
KSC_SOURCE = "https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes"
KSC_ARCHIVE = "https://zenodo.org/records/22828439"
KSC_LABELS = "https://ntrs.nasa.gov/api/citations/20190001630/downloads/20190001630.pdf"
KSC_CHECKSUMS = {"ksc/KSC.mat": "15c565afa09a817a6ba9ce6923e30316",
                 "ksc/KSC_gt.mat": "9800bae3b8c1e795df7b7b415d54ad02"}
KSC = {
    "title": "Kennedy Space Center", "cube": ("ksc/KSC.mat", "KSC"),
    "labels": ("ksc/KSC_gt.mat", "KSC_gt"), "rgb_bands": (29, 19, 9),
    "blocks": (10, 10), "min_pixels": 60,
    "classes": ["Scrub", "Willow swamp", "Cabbage palm hammock", "Cabbage palm/oak hammock",
                "Slash pine", "Oak/broadleaf hammock", "Hardwood swamp", "Graminoid marsh", "Spartina marsh",
                "Cattail marsh", "Salt marsh", "Mud flats", "Water"],
}
CLASSICAL_ARCHIVES = {
    "indian_pines": ("indian_pines_bilateral_maps.npz", "test", "selected", "Archived Indian Pines spatial SVM + hard vote (draw 0)"),
    "pavia_u": ("pavia_nested_maps.npz", "test", "nested", "Archived Pavia nested CORAL/LDA RBF SVM (draw 0)"),
    "salinas": ("salinas_transfer_maps.npz", "blocks_test", "blocks_voting", "Archived Salinas spatial SVM + hard vote (draw 0)"),
}


def margin(model, x, classes):
    """Place decision scores in the fixed class order even if a fold drops a class."""
    scores = model.decision_function(x)
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))
    out = np.full((len(x), classes), -2.0)
    out[:, model.classes_] = scores
    return out


def fit_head(x, y, width, penalty):
    return SVC(C=penalty, gamma=gamma_base(x) * width).fit(x, y)


def fit_representation(family, size, base, source, y):
    return Representation("spectra" if family == "context" else family, {"components": size}, base[source], y)


class Temperature:
    """Calibrate SVM confidence while preserving its predicted class."""

    def __init__(self, scores, labels):
        self.classes_ = np.arange(scores.shape[1])
        locations = np.arange(len(labels)), labels

        def loss(log_temperature):
            logits = scores / np.exp(log_temperature)
            return np.mean(logsumexp(logits, axis=1) - logits[locations])

        optimum = minimize_scalar(loss, bounds=(-4.0, 4.0), method="bounded")
        self.temperature = np.exp(optimum.x)

    @staticmethod
    def preserve_top(scores, predicted):
        logits = scores.copy()
        logits[np.arange(len(logits)), predicted] = logits.max(1) + 1e-4
        return logits

    def predict_proba(self, scores, predicted):
        return softmax(self.preserve_top(scores, predicted) / self.temperature, axis=1)


def inner_folds(y, groups, seed, splits=3):
    return list(StratifiedGroupKFold(splits, shuffle=True, random_state=seed).split(y, y, groups))


def calibrated_head(family, choice, base, source, y, groups, classes, seed, calibration):
    """Calibrate OOF scores from independent source blocks, then refit the SVM."""
    width, penalty, size = choice["width"], choice["C"], choice["components"]
    oof = np.zeros((len(source), classes))
    used = np.zeros(len(source), dtype=bool)
    for a, b in inner_folds(y, groups, seed):
        if len(np.unique(y[a])) < 2:
            continue
        rep = fit_representation(family, size, base, source[a], y[a])
        model = fit_head(rep(base[source[a]]), y[a], width, penalty)
        features = rep(base[source[b]])
        scores = margin(model, features, classes)
        oof[b] = Temperature.preserve_top(scores, model.predict(features)) if calibration == "temperature" else scores
        used[b] = True
    if len(np.unique(y[used])) < 2:
        raise ValueError("Source blocks do not provide at least two calibration classes")
    calibrator = (Temperature(oof[used], y[used]) if calibration == "temperature"
                  else LogisticRegression(C=1, max_iter=500).fit(oof[used], y[used]))
    rep = fit_representation(family, size, base, source, y)
    model = fit_head(rep(base[source]), y, width, penalty)
    return rep, model, calibrator


def probabilities(rep, head, calibrator, base, support, classes):
    prediction = np.empty(len(support), dtype=int)
    probability = np.zeros((len(support), classes), dtype=np.float32)
    for start in range(0, len(support), 4096):
        span = slice(start, start + 4096)
        features = rep(base[support[span]])
        prediction[span] = head.predict(features)
        scores = margin(head, features, classes)
        out = calibrator.predict_proba(scores, prediction[span]) if isinstance(calibrator, Temperature) else calibrator.predict_proba(scores)
        probability[span, calibrator.classes_] = out
    return prediction, probability


def choose_head(family, base, train, y, folds, classes):
    options = COMPONENTS if family not in ("spectra", "context") else (None,)
    best = None
    for size in options:
        views = []
        for a, b in folds:
            rep = fit_representation(family, size, base, train[a], y[a])
            views.append((rep(base[train[a]]), rep(base[train[b]])))
        for width, penalty in itertools.product(WIDTHS, CS):
            prediction = np.empty_like(y)
            for (a, b), (source, target) in zip(folds, views):
                prediction[b] = fit_head(source, y[a], width, penalty).predict(target)
            accuracy = map_metrics(y, prediction, classes)["macro_f1"]
            if best is None or accuracy > best["validation_macro_f1"]:
                best = {"components": size, "width": width, "C": penalty, "validation_macro_f1": accuracy}
    return best


def make_grid(scene, ix, source, guide_base):
    grid = VotingGrid(ix, (scene.height, scene.width), scene.block_id)
    guide = whitened_guide(guide_base[source], guide_base[grid.support])
    return grid, grid.weights(guide)


def choose_voters(scene, family, choice, base, train, folds, grids, y, seed, calibration):
    predictions = {kind: np.empty((len(settings), len(y)), dtype=int) for kind, settings in VOTERS.items()}
    for (a, b), (grid, weights) in zip(folds, grids):
        rep, head, calibrator = calibrated_head(family, choice, base, train[a], y[a], scene.block_id[train[a]], scene.num_classes, seed, calibration)
        before, probability = probabilities(rep, head, calibrator, base, grid.support, scene.num_classes)
        for kind, settings in VOTERS.items():
            for j, setting in enumerate(settings):
                predictions[kind][j, b] = grid.predict(before, probability, setting, weights, preserve=0.9)
    vote = {}
    for kind, settings in VOTERS.items():
        metrics = [map_metrics(y, pred, scene.num_classes) for pred in predictions[kind]]
        best = max(range(len(settings)), key=lambda j: metrics[j]["macro_f1"])
        vote[kind] = {"setting": settings[best], "validation_macro_f1": metrics[best]["macro_f1"],
                      "no_vote_validation_macro_f1": metrics[0]["macro_f1"]}
    return vote


def evaluate(scene, family, best, base, train, test_grid, test_weights, boundary, y, seed, calibration):
    rep, head, calibrator = calibrated_head(family, best, base, train, y, scene.block_id[train], scene.num_classes, seed, calibration)
    raw, probability = probabilities(rep, head, calibrator, base, test_grid.support, scene.num_classes)
    methods = {"raw": RAW, "calibrated": CALIBRATED, **{kind: v["setting"] for kind, v in best["voting"].items()}}
    predictions = {kind: test_grid.predict(raw, probability, setting, test_weights, preserve=0.9)
                   for kind, setting in methods.items()}
    truth = scene.labels[test_grid.centers] - 1
    metrics = {kind: map_metrics(truth, pred, scene.num_classes, boundary) for kind, pred in predictions.items()}
    return {"choice": best, "scores": metrics}, predictions


def digest(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values)), "values": values}


def summarise(runs):
    keys = ("overall_accuracy", "average_accuracy", "macro_f1", "boundary_accuracy")
    summary = {}
    for family in ("baseline", *FAMILIES):
        summary[family] = {}
        for method in ("raw", "calibrated", "hard", "soft"):
            records = [run["models"][run["baseline_family"] if family == "baseline" else family]["scores"][method] for run in runs]
            summary[family][method] = {key: digest([r[key] for r in records]) for key in keys if all(r[key] is not None for r in records)}
    base = summary["baseline"]
    summary["paired"] = {"soft_minus_raw": {}, "soft_minus_calibrated": {}, "mixture_minus_context": {}}
    for key in keys:
        if key not in base["raw"]:
            continue
        for name, a, b in (("soft_minus_raw", base["soft"], base["raw"]),
                           ("soft_minus_calibrated", base["soft"], base["calibrated"]),
                           ("mixture_minus_context", summary["mixture_residual"]["raw"], summary["context"]["raw"])):
            summary["paired"][name][key] = digest([x - y for x, y in zip(a[key]["values"], b[key]["values"])])
    return summary


def load_classical_reference(name, test):
    """Archived strong classical comparison on exactly the same reference pixels."""
    if name not in CLASSICAL_ARCHIVES:
        return None
    file, test_key, prediction_key, label = CLASSICAL_ARCHIVES[name]
    path = RESULTS / file
    if not path.exists():
        return None
    with np.load(path) as result:
        if not np.array_equal(test, result[test_key]):
            return None
        prediction = result[prediction_key]
        return label, prediction if len(prediction) == len(test) else prediction[test]


def partition_result(scene, part, draws, global_labels, maps, calibration):
    shape = scene.height, scene.width
    test = scene.test_index
    local_to_global = np.array([0] + [global_labels.index(label) + 1 for label in scene.classes], dtype=np.uint8)
    guide_base = block_means(scene)
    bases = {"spectra": scene.cube, **{family: guide_base for family in FAMILIES if family != "spectra"}}
    support = np.zeros(shape, dtype=bool)
    support.ravel()[test] = True
    maps[f"test__{part}"] = support
    scored_truth = np.where(support, scene.labels.reshape(shape), 0)
    boundary = class_boundaries(scored_truth, unknown=0).ravel()[test]
    runs, pending = [], []
    for seed in draws:
        train = scene.sample_training(100, seed)
        y = scene.labels[train] - 1
        folds = inner_folds(y, scene.block_id[train], seed)
        choices = {family: choose_head(family, base, train, y, folds, scene.num_classes) for family, base in bases.items()}
        grids = [make_grid(scene, train[b], train[a], guide_base) for a, b in folds]
        for family, base in bases.items():
            choices[family]["voting"] = choose_voters(scene, family, choices[family], base, train, folds, grids, y, seed, calibration)
        baseline = max((family for family in choices if family != "mixture_residual"), key=lambda key: choices[key]["validation_macro_f1"])
        pending.append((seed, train, y, choices, baseline))
        print(scene.name, part, seed, "selection complete", baseline, flush=True)
    labels = {}
    for seed, train, y, choices, baseline in pending:
        test_grid, weights = make_grid(scene, test, train, guide_base)
        records, predictions = {}, {}
        for family, base in bases.items():
            records[family], predictions[family] = evaluate(scene, family, choices[family], base, train, test_grid, weights, boundary, y, seed, calibration)
        runs.append({"seed": seed, "training_pixels": len(train), "test_pixels": len(test),
                     "baseline_family": baseline, "models": records})
        if seed == draws[0]:
            selected = {"baseline": predictions[baseline]["raw"], "hard": predictions[baseline]["hard"],
                        "soft": predictions[baseline]["soft"], "mixture_residual": predictions["mixture_residual"]["raw"]}
            labels.update({"baseline": FAMILIES[baseline], "hard": "Hard vote on " + FAMILIES[baseline],
                           "soft": "Calibrated soft vote on " + FAMILIES[baseline],
                           "mixture_residual": FAMILIES["mixture_residual"]})
            if not choices[baseline]["voting"]["hard"]["setting"][1]:
                labels["hard"] = "Hard-vote selection kept the raw SVM"
            if not choices[baseline]["voting"]["soft"]["setting"][1]:
                labels["soft"] = "Soft-vote selection kept the calibrated SVM"
            if part == "original":
                archived = load_classical_reference(scene.name, test)
                if archived is not None:
                    labels["classical_reference"], previous = archived
                    selected["classical_reference"] = previous - 1
                    runs[-1]["classical_reference"] = map_metrics(scene.labels[test] - 1, previous - 1, scene.num_classes, boundary)
            for name, row in selected.items():
                plot = np.zeros(shape, dtype=np.uint8)
                plot.ravel()[test] = local_to_global[row + 1]
                maps[f"{name}__{part}"] = plot
        print(scene.name, part, seed, "scored", {key: round(rec["scores"]["raw"]["overall_accuracy"], 2)
                                                for key, rec in records.items()}, flush=True)
    return {"classes": scene.classes, "train_blocks": scene.train_blocks.tolist(), "map_seed": draws[0],
            "map_model_labels": labels, "runs": runs, "summary": summarise(runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", choices=("indian_pines", "pavia_u", "salinas", "ksc"), required=True)
    parser.add_argument("--draws", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--partitions", nargs="+", choices=("original", *map(str, PARTITIONS)))
    parser.add_argument("--calibration", choices=("temperature", "logistic"), default="temperature",
                        help="temperature keeps the SVM's predicted class; logistic is the first version, kept to reproduce its failure")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.scene == "ksc":
        SCENES["ksc"] = KSC
        for file, checksum in KSC_CHECKSUMS.items():
            path = DATA / file
            if not path.is_file():
                parser.error(f"Missing public Kennedy Space Center data: {path}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "md5").hexdigest() != checksum:
                    parser.error(f"Unexpected checksum for {path}")
    first = load_scene(args.scene)
    global_labels = first.classes.copy()
    all_parts = ("original", *map(str, PARTITIONS)) if args.scene == "indian_pines" else ("original",)
    parts = args.partitions or all_parts
    if any(part not in all_parts for part in parts):
        parser.error("The additional partitions only apply to Indian Pines")
    maps = {"truth": first.image(first.labels).astype(np.uint8), "rgb": first.rgb.astype(np.float32)}
    payload = {"scene": first.title, "classes": global_labels, "dropped_classes": first.dropped,
               "label_convention": "1-based; 0 unscored/background",
               "method_labels": FAMILIES, "protocol": __doc__, "partitions": {},
               "limits": "Partition eligibility uses label counts and Indian Pines partitions overlap. The additional KSC scene, when present,"
                         " uses in-scene training blocks and a distinct class taxonomy. Voting uses unlabeled within-block neighbors."
                         " Family and voting choices reuse grouped validation folds. Calibration itself uses separate groups within each fit."
                         " Maps show eligible held-out labeled pixels; labels outside the held-out blocks are not used for training except source draws.",
               "data_source": {"original_distribution": KSC_SOURCE, "archive": KSC_ARCHIVE,
                               "class_names": KSC_LABELS, "md5": KSC_CHECKSUMS}
               if args.scene == "ksc" else "Existing repository benchmark cubes and labels"}
    name = f"{args.scene}_context_voting" + ("_logistic" if args.calibration == "logistic" else "")
    result_path = RESULTS / f"{name}.json"
    map_path = RESULTS / f"{name}_maps.npz"
    if args.partitions and result_path.is_file() and map_path.is_file():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        with np.load(map_path) as archive:
            if previous["classes"] != global_labels or not np.array_equal(archive["truth"], maps["truth"]):
                raise ValueError("Cannot merge partition results with a different reference")
            maps.update({key: archive[key] for key in archive.files if key not in maps})
        payload["partitions"] = previous["partitions"]
    payload["calibration_kind"] = args.calibration
    if args.calibration == "temperature":
        payload["calibration"] = ("One temperature, fitted on out-of-fold scores of the training blocks, divides the SVM's scores before a softmax. "
                                  "It changes how confident a prediction is and never which class is predicted.")
        payload["calibration_source"] = "https://proceedings.mlr.press/v70/guo17a.html"
    else:
        payload["calibration"] = ("A logistic regression on out-of-fold scores. The folds are grouped by block, so a fold model has not seen every "
                                  "class, and the score of a class it has not seen is a filler value. The regression learns from that filler and "
                                  "changes the predicted class. Kept only to reproduce that failure.")
    for part in parts:
        scene = first if part == "original" else make_scene(int(part))[0]
        with threadpool_limits(limits=1):
            payload["partitions"][part] = partition_result(scene, part, args.draws, global_labels, maps, args.calibration)
        payload["runtime_seconds"] = round(time.perf_counter() - started, 1)
        RESULTS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(map_path, **maps)
        save_json(result_path, payload)


if __name__ == "__main__":
    main()
