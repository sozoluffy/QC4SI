"""Do inputs that follow how a spectrum is formed carry over to unseen ground better than the spectrum itself?

    python benchmarks/hyperspectral/physics_features.py --scene indian_pines
    python benchmarks/hyperspectral/physics_features.py --scene pavia_u
    python benchmarks/hyperspectral/physics_features.py --scene salinas

Two physical descriptions of a pixel are tested on the held-out blocks of three scenes
(``qc4eo/mixing.py``):

* **Linear mixing.** The spectrum is written as a mixture ``x = M a`` of component spectra, with
  ``a >= 0`` and ``sum(a) = 1``, and the classifier is given the mixture coefficients ``a``. The
  components are either extreme pixels of the training sample (successive projection) or the
  mean spectra of the training classes.
* **Shape apart from brightness.** Illumination scales a spectrum, so the spectrum is split into
  its direction (unit length) and the logarithm of its length. The classifier gets the shape
  alone, or the shape with the brightness at a weight chosen by validation, because brightness can
  also be information (Pavia University has a class called Shadows).

Eight input representations and one diagnostic, all computed from the same spectra (3 x 3 means
that do not cross block borders) and all fitted on training pixels only:

==================  ==========================================================================
spectra             the bands, standardized (the baseline)
pca                 8 to 64 principal components: a compression without physical meaning
free                least-squares coefficients on 8 to 64 extreme pixels, no constraint: a
                    linear map of the spectrum, the control for the constraints
mixture             the same components with ``a >= 0`` and ``sum(a) = 1``
rebuilt             diagnostic: the spectrum rebuilt from that constrained mixture, ``M a``. It
                    tells a loss of information in the constrained fit from a loss caused by
                    the coordinates. It is not a candidate for "chosen by validation".
class_mixture       constrained coefficients on the mean spectra of the training classes
spectra_mixture     the bands and the constrained coefficients, each block at equal weight
shape               the unit-length spectrum
shape_brightness    the unit-length spectrum and the log length, at a weight of 1%, 10% or 100%
                    of all bands together
==================  ==========================================================================

Three models are run on every representation, on the same training draws and folds:

* an SVM with an RBF kernel;
* the same SVM followed by edge-aware voting (``bilateral_vote.py``), with the voting setting
  chosen on the training folds and the guide always taken from the spectra, so that only the
  classifier's inputs differ between rows;
* a projected quantum kernel (the one-layer chain of ``projected_study.py``, one qubit per
  input, exact closed form), whose classical control is the SVM of the first row: same inputs,
  same folds, same grids of kernel width and C.

Selection. Three folds grouped by block, on the training pixels. Every fitted step (components,
PCA, scaling, class means) is refitted inside each fold. For each representation the variant
(number of components, or brightness weight), the kernel width and C are chosen together by the
SVM's validation accuracy; then the voting setting, and the encoding scale, width and C of the
quantum kernel, on the same folds. The representation with the best validation accuracy is
reported as "chosen by validation". All choices of all training draws are saved before a test
pixel is scored.

What to keep in mind. The folds are reused for these steps, so validation scores are optimistic;
test scores are not touched by any choice. Representations with several variants have three or
four times as many candidates as those with one. All three scenes and their partitions have been scored by
earlier experiments, so this is not a test on unseen scenes. The reconstruction error of the
mixture model is reported as a diagnostic and is never an input. The quantum kernel is evaluated
exactly on a classical computer.

Writes ``<scene>_physics.json``, ``physics_selection_<scene>.json`` and ``<scene>_physics_maps.npz``.
"""
from __future__ import annotations

import argparse
import itertools
import time
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS, Scene, save_json, score
from pavia_bilateral_transfer import SETTINGS, block_means, sparse_votes
from projected_study import CS, SCALES, WIDTHS, gamma_base
from qc4eo.mixing import (extreme_pixels, free_coefficients, nonnegative_coefficients, reconstruction_error, shape_and_brightness,
                          simplex_coefficients)
from qc4eo.projected_kernel import projected_features
from qc4eo.voting import bilateral_votes_many, whitened_guide

warnings.filterwarnings("ignore")

COMPONENTS = (8, 16, 32, 64)  # 64 was added when validation on a first training draw chose 32, then the largest, before any test pixel was scored
BRIGHTNESS = (0.01, 0.1, 1.0)  # weight of the brightness, as a share of the weight of all bands together
COUPLING = 0.5  # the entangling chain of projected_study.py
FAMILIES = {
    "spectra": ("Spectra (baseline)", [{}]),
    "pca": ("Principal components (compression control)", [{"components": p} for p in COMPONENTS]),
    "free": ("Coefficients on extreme pixels, no constraint (control)", [{"components": p} for p in COMPONENTS]),
    "mixture": ("Mixture coefficients on extreme pixels", [{"components": p} for p in COMPONENTS]),
    "rebuilt": ("Spectra rebuilt from the mixture (diagnostic)", [{"components": p} for p in COMPONENTS]),
    "class_mixture": ("Mixture coefficients on class-mean spectra", [{}]),
    "spectra_mixture": ("Spectra and mixture coefficients", [{"components": p} for p in COMPONENTS]),
    "shape": ("Spectral shape (unit length)", [{}]),
    "shape_brightness": ("Spectral shape and brightness", [{"brightness": w} for w in BRIGHTNESS]),
}
DIAGNOSTIC = ("rebuilt",)  # reported, never a candidate for the representation chosen by validation
MODELS = {"svm": "SVM (RBF)", "voting": "SVM (RBF) + edge-aware voting", "pqk": "Projected quantum kernel"}
SALINAS_CLASSES = ["Broccoli green weeds 1", "Broccoli green weeds 2", "Fallow", "Fallow rough plow", "Fallow smooth", "Stubble", "Celery",
                   "Grapes untrained", "Soil vineyard develop", "Corn senesced green weeds", "Lettuce romaine 4 wk", "Lettuce romaine 5 wk",
                   "Lettuce romaine 6 wk", "Lettuce romaine 7 wk", "Vineyard untrained", "Vineyard vertical trellis"]


def load_scene(name):
    if name != "salinas":
        return Scene(name)
    from salinas_transfer import dataset  # registers the scene; its files are checked by salinas_transfer.py

    scene = dataset("blocks")
    scene.classes = [SALINAS_CLASSES[int(c.split()[1]) - 1] for c in scene.classes]
    return scene


class Representation:
    """One input representation, fitted on the spectra (and labels) of the source pixels."""

    def __init__(self, family, variant, spectra, labels):
        spectra = np.asarray(spectra, dtype=np.float64)
        self.family, self.components = family, None
        bands = spectra.shape[1]
        if family in ("pca", "pca_residual", "pca_both"):
            self.scaler = StandardScaler().fit(spectra)
            self.pca = PCA(variant["components"], random_state=0).fit(self.scaler.transform(spectra))
        if family in ("free", "mixture", "rebuilt", "spectra_mixture", "nonneg", "residual", "mixture_residual", "free_residual", "free_both",
                      "guide") and "components" in variant:
            self.components = spectra[extreme_pixels(spectra, variant["components"])]
        if family == "class_mixture":
            self.components = np.stack([spectra[labels == c].mean(0) for c in np.unique(labels)])
        # Blocks of columns: (name, standardized column by column or with one scale for the block, weight).
        self.layout = {
            "spectra": [("spectra", True, 1.0)], "pca": [("pca", False, 1.0)], "free": [("free", False, 1.0)],
            "mixture": [("mixture", False, 1.0)], "class_mixture": [("mixture", False, 1.0)],
            "rebuilt": [("rebuilt", True, 1.0)], "shape": [("shape", True, 1.0)],
        }.get(family)
        if family == "spectra_mixture":  # both blocks carry the same total weight
            self.layout = [("spectra", True, 1.0), ("mixture", False, float(np.sqrt(bands / len(self.components))))]
        if family == "shape_brightness":
            self.layout = [("shape", True, 1.0), ("brightness", False, float(np.sqrt(variant["brightness"] * bands)))]
        # Used by physics_constraints.py: the same components under fewer constraints, and what the mixture leaves out.
        if family == "nonneg":
            self.layout = [("nonneg", False, 1.0)]
        if family == "residual":
            self.layout = [("residual", True, 1.0)]
        if family == "mixture_residual":  # coefficients and residual together determine the spectrum; equal weight for both blocks
            self.layout = [("mixture", False, float(np.sqrt(bands / len(self.components)))), ("residual", True, 1.0)]
        # The same construction without the constraints, and with principal components: linear maps of the spectrum, the controls.
        if family == "free_residual":
            self.layout = [("free_residual", True, 1.0)]
        if family == "free_both":
            self.layout = [("free", False, float(np.sqrt(bands / len(self.components)))), ("free_residual", True, 1.0)]
        if family == "pca_residual":
            self.layout = [("pca_rest", True, 1.0)]
        if family == "pca_both":
            self.layout = [("pca", False, float(np.sqrt(bands / variant["components"]))), ("pca_rest", True, 1.0)]
        if family == "guide":  # the spectrum, with the coefficients beside it at a share of the weight of all bands; a share of 0 is the spectrum
            self.layout = [("spectra", True, 1.0)]
            if variant.get("share", 0) > 0:
                self.layout.append(("mixture", False, float(np.sqrt(variant["share"] * bands / len(self.components)))))
        self.centre, self.scale = [], []
        for (name, by_column, _), block in zip(self.layout, self.blocks(spectra)):
            self.centre.append(block.mean(0))
            spread = block.std(0) if by_column else np.full(block.shape[1], np.sqrt(block.var(0).mean()))
            self.scale.append(np.where(spread > 1e-12, spread, 1.0))

    def blocks(self, spectra):
        out = []
        for name, _, _ in self.layout:
            if name == "spectra":
                out.append(spectra)
            elif name == "pca":
                out.append(self.pca.transform(self.scaler.transform(spectra)))
            elif name == "free":
                out.append(free_coefficients(spectra, self.components))
            elif name == "mixture":
                out.append(simplex_coefficients(spectra, self.components))
            elif name == "rebuilt":
                out.append(simplex_coefficients(spectra, self.components) @ self.components)
            elif name == "nonneg":
                out.append(nonnegative_coefficients(spectra, self.components))
            elif name == "residual":
                out.append(spectra - simplex_coefficients(spectra, self.components) @ self.components)
            elif name == "free_residual":
                out.append(spectra - free_coefficients(spectra, self.components) @ self.components)
            elif name == "pca_rest":
                scaled = self.scaler.transform(spectra)
                out.append(scaled - self.pca.inverse_transform(self.pca.transform(scaled)))
            elif name == "shape":
                out.append(shape_and_brightness(spectra)[0])
            elif name == "brightness":
                out.append(shape_and_brightness(spectra)[1])
        return out

    def __call__(self, spectra):
        spectra = np.asarray(spectra, dtype=np.float64)
        return np.hstack([weight * (block - centre) / scale
                          for (_, _, weight), block, centre, scale in zip(self.layout, self.blocks(spectra), self.centre, self.scale)])

    def error(self, spectra):
        """Relative reconstruction error of the mixture model, for the representations that have one."""
        spectra = np.asarray(spectra, dtype=np.float64)
        return reconstruction_error(spectra, self.components, simplex_coefficients(spectra, self.components))


def grid_counts(train, validation, y_train, y_validation):
    """Correct validation predictions of an RBF SVM for every (width, C)."""
    d_train, d_validation = euclidean_distances(train, squared=True), euclidean_distances(validation, train, squared=True)
    base = gamma_base(train)
    counts = np.zeros((len(WIDTHS), len(CS)))
    for (i, width), (j, C) in itertools.product(enumerate(WIDTHS), enumerate(CS)):
        model = SVC(kernel="precomputed", C=C).fit(np.exp(-base * width * d_train), y_train)
        counts[i, j] = (model.predict(np.exp(-base * width * d_validation)) == y_validation).sum()
    return counts


def fit_predict(train, y, target, width, C, chunk=8192):
    """An RBF SVM fitted on ``train``; its predictions for the rows of ``target``."""
    gamma = gamma_base(train) * width
    model = SVC(kernel="precomputed", C=C).fit(np.exp(-gamma * euclidean_distances(train, squared=True)), y)
    return np.concatenate([model.predict(np.exp(-gamma * euclidean_distances(target[i:i + chunk], train, squared=True)))
                           for i in range(0, len(target), chunk)])


def choose(scene, base, train, seed, log):
    """Every choice of one training draw, made on its training folds."""
    y = scene.labels[train]
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(train, y, scene.block_id[train]))
    assert all(set(scene.block_id[train[a]]).isdisjoint(scene.block_id[train[b]]) for a, b in folds)
    pixels = len(scene.labels)
    prepared = []
    for a, b in folds:  # the pixels a vote can reach: all of the validation blocks; and the guide, from the spectra
        near = np.flatnonzero(np.isin(scene.block_id, np.unique(scene.block_id[train[b]])))
        guide = np.zeros((pixels, 8), dtype=np.float32)
        guide[near] = whitened_guide(base[train[a]], base[near])
        prepared.append((near, guide))
    chosen = {}
    for family, (_, variants) in FAMILIES.items():
        fitted, totals = {}, np.zeros((len(variants), len(WIDTHS), len(CS)))
        for v, variant in enumerate(variants):
            for k, (a, b) in enumerate(folds):
                rep = Representation(family, variant, base[train[a]], y[a])
                fitted[v, k] = (rep, rep(base[train[a]]), rep(base[train[b]]))
                totals[v] += grid_counts(fitted[v, k][1], fitted[v, k][2], y[a], y[b]) / len(y)
        v, i, j = np.unravel_index(int(np.argmax(totals)), totals.shape)
        entry = {"variant": variants[v], "width_multiplier": WIDTHS[i], "C": CS[j], "validation_accuracy": 100.0 * float(totals[v, i, j]),
                 "validation_accuracy_of_each_variant": [100.0 * float(t.max()) for t in totals]}
        # Voting on the SVM just chosen, and the projected quantum kernel on the same inputs.
        vote_scores = np.zeros((len(SETTINGS), len(folds)))
        quantum = np.zeros((len(SCALES), len(WIDTHS), len(CS)))
        for k, (a, b) in enumerate(folds):
            rep, source, validation = fitted[v, k]
            near, guide = prepared[k]
            predictions = np.zeros(pixels, dtype=np.int64)
            predictions[near] = fit_predict(source, y[a], rep(base[near]), WIDTHS[i], CS[j])
            for s, (radius, sigma) in enumerate(SETTINGS):
                vote_scores[s, k] = np.mean(sparse_votes(scene, train[b], predictions, guide, radius, sigma) == y[b])
            for s, scale in enumerate(SCALES):
                quantum[s] += grid_counts(projected_features(source, scale, COUPLING), projected_features(validation, scale, COUPLING), y[a], y[b]) / len(y)
        best = int(np.argmax(vote_scores.mean(1)))
        entry["voting"] = {"radius": int(SETTINGS[best][0]), "range_scale": "inf" if np.isinf(SETTINGS[best][1]) else float(SETTINGS[best][1]),
                           "validation_accuracy": 100.0 * float(vote_scores.mean(1)[best]),
                           "validation_accuracy_without_voting": 100.0 * float(vote_scores.mean(1)[0])}
        s, qi, qj = np.unravel_index(int(np.argmax(quantum)), quantum.shape)
        entry["pqk"] = {"encoding_scale": SCALES[s], "width_multiplier": WIDTHS[qi], "C": CS[qj], "validation_accuracy": 100.0 * float(quantum[s, qi, qj])}
        chosen[family] = entry
        log(f"draw {seed}  {family:17s} {str(variants[v]):22s} cv {entry['validation_accuracy']:5.1f}  voting {entry['voting']['radius']:>2}/"
            f"{entry['voting']['range_scale']} cv {entry['voting']['validation_accuracy']:5.1f}  quantum cv {entry['pqk']['validation_accuracy']:5.1f}")
    return chosen


def evaluate(scene, base, train, seed, chosen, log):
    """Fit every representation on all training pixels of the draw and score the held-out blocks."""
    y, test = scene.labels[train], scene.test_index
    target = np.flatnonzero(~scene.train_region)  # every pixel of the held-out blocks: the unlabelled ones vote too
    at_test = np.searchsorted(target, test)
    truth = scene.labels[test]
    pixels = len(scene.labels)
    guide = np.zeros((pixels, 8), dtype=np.float32)
    guide[target] = whitened_guide(base[train], base[target])
    regions = np.where(~scene.train_region, scene.block_id, -1)
    record = {"seed": seed, "training_pixels": int(len(train)), "test_pixels": int(len(test)), "scores": {}, "inputs": {}}
    own, predictions = {}, {}
    for family in FAMILIES:
        c = chosen[family]
        rep = Representation(family, c["variant"], base[train], y)
        source, everything = rep(base[train]), rep(base[target])
        record["inputs"][family] = int(source.shape[1])
        own[family] = np.zeros(pixels, dtype=np.int64)
        own[family][target] = fit_predict(source, y, everything, c["width_multiplier"], c["C"])
        q = c["pqk"]
        quantum = fit_predict(projected_features(source, q["encoding_scale"], COUPLING), y,
                              projected_features(everything[at_test], q["encoding_scale"], COUPLING), q["width_multiplier"], q["C"])
        predictions[family] = {"svm": own[family][test], "pqk": quantum}
        if family == "mixture":
            record["mixture"] = mixture_report(scene, rep, base, train, test, own[family][test], own["spectra"][test])
            if seed == 0:
                record["error_map"] = rep.error(base).astype(np.float32)
        log(f"draw {seed}  fitted {family}")
    # Votes: maps that share a voting setting are voted together.
    settings = {family: (chosen[family]["voting"]["radius"], float(chosen[family]["voting"]["range_scale"])) for family in FAMILIES}
    for setting in sorted(set(settings.values())):
        group = [family for family in FAMILIES if settings[family] == setting]
        voted = bilateral_votes_many(np.stack([own[family] for family in group]), guide, (scene.height, scene.width), scene.num_classes,
                                     setting[0], setting[1], regions)
        for family, after in zip(group, voted):
            predictions[family]["voting"] = after[test]
    for family in FAMILIES:
        record["scores"][family] = {model: score(truth, predictions[family][model], scene.num_classes) for model in MODELS}
        log(f"draw {seed}  {family:17s} " + "  ".join(f"{model} {record['scores'][family][model]['overall_accuracy']:5.1f}" for model in MODELS))
    return record, predictions


def mixture_report(scene, rep, base, train, test, mixture_prediction, spectra_prediction):
    """Where the mixture model fits: its reconstruction error on training and held-out pixels, and whether it flags mistakes."""
    truth = scene.labels[test]
    on_train, on_test = rep.error(base[train]), rep.error(base[test])
    flags = lambda prediction: (float(roc_auc_score(prediction != truth, on_test)) if 0 < (prediction != truth).sum() < len(truth) else None)
    return {
        "components": int(len(rep.components)),
        "relative_error_on_training_pixels": float(on_train.mean()), "relative_error_on_held_out_pixels": float(on_test.mean()),
        "held_out_pixels_above_the_95th_percentile_of_training_percent": 100.0 * float((on_test > np.percentile(on_train, 95)).mean()),
        "relative_error_by_class_on_held_out_pixels": [float(on_test[truth == c].mean()) for c in range(1, scene.num_classes + 1)],
        "error_where_the_mixture_svm_is_right": float(on_test[mixture_prediction == truth].mean()),
        "error_where_the_mixture_svm_is_wrong": float(on_test[mixture_prediction != truth].mean()),
        "auc_error_flags_mistakes_of_the_mixture_svm": flags(mixture_prediction),
        "auc_error_flags_mistakes_of_the_spectra_svm": flags(spectra_prediction),
    }


def summarize(runs, classes):
    summary = {}
    names = list(FAMILIES) + ["chosen"]
    for name in names:
        summary[name] = {}
        for model in MODELS:
            cells = [r["scores"][r["chosen_family"] if name == "chosen" else name][model] for r in runs]
            reference = [r["scores"]["spectra"][model] for r in runs]
            svm = [r["scores"][r["chosen_family"] if name == "chosen" else name]["svm"] for r in runs]
            value = lambda key, source=cells: np.array([c[key] for c in source])
            oa, delta = value("overall_accuracy"), value("overall_accuracy") - value("overall_accuracy", reference)
            against_svm = oa - value("overall_accuracy", svm)
            summary[name][model] = {
                "mean": float(oa.mean()), "std": float(oa.std()), "values": oa.tolist(),
                "mean_class_accuracy": {"mean": float(value("average_accuracy").mean()), "std": float(value("average_accuracy").std())},
                "per_class_accuracy": np.mean([c["per_class_accuracy"] for c in cells], axis=0).tolist(),
                "gain_over_spectra": {"mean": float(delta.mean()), "std": float(delta.std()), "values": delta.tolist()},
                "gain_over_the_svm_on_the_same_inputs": {"mean": float(against_svm.mean()), "std": float(against_svm.std())},
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="indian_pines", choices=["indian_pines", "pavia_u", "salinas"])
    args = parser.parse_args()
    start = time.time()
    log = lambda text: print(f"{args.scene}  {text}   ({round(time.time() - start)} s)", flush=True)
    scene = load_scene(args.scene)
    base = block_means(scene)
    draws = []
    for seed in range(3):
        train = scene.sample_training(100, seed)
        chosen = choose(scene, base, train, seed, log)
        family = max((name for name in FAMILIES if name not in DIAGNOSTIC),  # the first of equals, so the baseline wins a tie
                     key=lambda name: chosen[name]["validation_accuracy"])
        draws.append((seed, train, chosen, family))
        log(f"draw {seed}  chosen by validation: {family}")
    save_json(RESULTS / f"physics_selection_{args.scene}.json", [{"seed": seed, "chosen_family": family, "choices": chosen} for seed, _, chosen, family in draws])

    runs, maps = [], {}
    for seed, train, chosen, family in draws:  # only now are test pixels scored
        record, predictions = evaluate(scene, base, train, seed, chosen, log)
        record.update({"choices": chosen, "chosen_family": family})
        if seed == 0:
            maps = {"test": scene.test_index, "error_map": record.pop("error_map")}
            maps.update({f"{name}__{model}": predictions[name][model].astype(np.uint8) for name in FAMILIES for model in MODELS})
        runs.append(record)
    mixture = {key: {"mean": float(np.mean([r["mixture"][key] for r in runs])), "std": float(np.std([r["mixture"][key] for r in runs]))}
               for key, value in runs[0]["mixture"].items() if isinstance(value, float)}
    mixture["relative_error_by_class_on_held_out_pixels"] = np.mean([r["mixture"]["relative_error_by_class_on_held_out_pixels"] for r in runs], axis=0).tolist()
    mixture["components"] = [r["mixture"]["components"] for r in runs]
    save_json(RESULTS / f"{args.scene}_physics.json", {
        "design": __doc__, "scene": scene.title, "classes": scene.classes, "bands": int(scene.bands),
        "families": {name: label for name, (label, _) in FAMILIES.items()}, "models": MODELS,
        "grids": {"components": COMPONENTS, "brightness_weights": BRIGHTNESS, "width_multipliers": WIDTHS, "C": CS, "encoding_scales": SCALES,
                  "voting_settings": [[int(r), "inf" if np.isinf(s) else float(s)] for r, s in SETTINGS]},
        "runs": runs, "summary": summarize(runs, scene.classes), "mixture": mixture, "chosen_families": [r["chosen_family"] for r in runs],
        "seconds": round(time.time() - start, 1),
    })
    np.savez_compressed(RESULTS / f"{args.scene}_physics_maps.npz", **maps)
    log(f"wrote {RESULTS / f'{args.scene}_physics.json'}")


if __name__ == "__main__":
    main()
