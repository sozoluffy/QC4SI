"""Capacity, generalization, and the case for a quantum advantage on EuroSAT and the Berlin scene.

    python benchmarks/eo/advantage_check.py

The same study as ``hyperspectral/advantage_check.py``, with the models of ``run.py``: every
number is handed to the L1 learning layer of the ``quantum-advantage-checker`` package
(``qc4eo/advantage.py`` is the bridge), which defines the metrics.

Every model is trained on the same class-balanced draw of the EuroSAT training split, at four
sizes and ten draws, and scored three times: on the images it was trained on, on the EuroSAT
test split, and on the Sentinel-2 scene of Berlin, where the score is the agreement with ESA
WorldCover averaged over land-cover groups. The first to the second is fitting; the second to
the third is a change of sensor product, year, and place.

``run.py`` gives each model its own training size (all 21,600 images for the networks, 200 or
500 per class for the kernels). Here the sizes are equal, because the paired comparison and the
label frontier need them equal. The numbers are therefore not those of ``eurosat.json``.

Two classical controls that ``run.py`` fits inside a quantum model are models of their own here,
so that they have their own seconds: the logistic regression on the 16 bits of the readout
circuit, and the random Fourier features of quantum extreme learning.

Circuits are simulated exactly. The seconds compared are classical seconds; for a quantum model
that is what remains after the simulated circuit work is taken out, and the whole backward pass
of a hybrid network counts as circuit work. Quantum execution time is not estimated.

Results go to ``eurosat_advantage.json``; ``figures_eo.py`` draws them.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import pathlib
import time
import warnings

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler

import common as C
import methods as H  # hyperspectral/methods.py
from qc4eo import advantage as A
from qc4eo import circuits, qsim

_spec = importlib.util.spec_from_file_location("eo_run", pathlib.Path(__file__).with_name("run.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

warnings.filterwarnings("ignore")

SIZES = (20, 50, 100, 200)  # training images per class
SEEDS = tuple(range(10))  # training draws
DIAGNOSTIC_SEEDS = 3
EPSILON = 2.0  # tolerance of the paired comparison, in points of accuracy (or of agreement on the Berlin scene)
EPSILON_STRICT = 1.0
ALPHA = 0.05
TARGETS = (50.0, 60.0, 70.0, 80.0, 90.0)  # accuracy targets on the EuroSAT test split, in percent
MISS_PROBABILITY = 0.25
CONFIDENCE = 0.95
G_SHARE = 0.1
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)

BACKBONE = "512 backbone features, standardized"
REDUCED = "8 PCA features of the backbone features, scaled to [0, pi]"
BITS = "16 bits: signs of 16 PCA features of the backbone features"
IMAGES = "the 64 x 64 image"


class ReadoutControl(R.Head):
    """The logistic regression that ``ReadoutCircuit`` fits on its 16 bits, as a model of its own."""

    key, family = "readout_control", "classical"
    label = "Logistic regression on the same 16 bits"
    note = "The classical control of the readout-qubit circuit: the same bits, a linear classifier."

    def bits(self, x):
        return (self.pca.transform(x.features) > self.median).astype(np.float32)

    def fit(self, x, y, seed):
        self.pca = PCA(16, random_state=0).fit(x.features)
        self.median = np.median(self.pca.transform(x.features), 0)
        self.model = LogisticRegression(C=1.0, max_iter=3000).fit(self.bits(x), y)

    def predict(self, x):
        return self.model.predict(self.bits(x))


def borrowed(build, key, label, family):
    return lambda: R.Borrowed(build, key, label, family, getattr(build(), "papers", ()), getattr(build(), "note", ""))


# ----------------------------------------------------------------------------
# What each model is to the checker
# ----------------------------------------------------------------------------
@torch.no_grad()
def before_head(model, head, x, chunk=500):
    """What a network passes to its last linear layer."""
    kept = getattr(model, head)
    setattr(model, head, torch.nn.Identity())
    try:
        return torch.cat([model(part).cpu() for part in torch.as_tensor(x).split(chunk)]).double().numpy()
    finally:
        setattr(model, head, kept)


def kernel_of(function):
    return lambda head, x: ("kernel", function(head.method, head.feats, x.features))


def features_of(function):
    return lambda head, x: ("features", function(head, x))


def spec(build, kind, evidence, inputs, representation, comparators=(), qubits=None, group=None):
    return {"build": build, "kind": kind, "evidence_type": evidence, "inputs": inputs, "representation": representation,
            "comparators": tuple(comparators), "qubits": qubits, "group": group}


@torch.no_grad()
def readout_outputs(head, x):
    """The expectation value of each class's circuit, which the model only rescales and shifts."""
    return circuits.readout_closed_form(torch.from_numpy(head.bits(x)), head.model.alpha, head.model.beta).double().numpy()


@torch.no_grad()
def penultimate(head, x):
    return head.model[:-1](head.filtered(x.images)).double().numpy()


fidelity = lambda m, f, x: qsim.fidelity_kernel(m.train_states, m.train_states).double().numpy()
MODELS = {
    # classical models
    "logistic": spec(R.Logistic, "classical", "classical_measured", BACKBONE, features_of(lambda h, x: x.features.astype(np.float64))),
    "transfer_control": spec(lambda: R.QuantumTransfer(False), "classical", "classical_measured", BACKBONE,
                             features_of(lambda h, x: before_head(h.model, "post", x.features))),
    "svm_reduced": spec(borrowed(H.SvmReduced, "svm_reduced", "SVM (RBF), 8 PCA features", "classical"), "classical", "classical_measured",
                        REDUCED, kernel_of(lambda m, f, x: rbf_kernel(f.angles(x), gamma=m.model._gamma))),
    "rff_control": spec(borrowed(A.RffControl, "rff_control", A.RffControl.label, "classical"), "classical", "classical_measured", REDUCED,
                        features_of(lambda h, x: h.method.model[0].transform(h.feats.angles(x.features)))),
    "readout_control": spec(ReadoutControl, "classical", "classical_measured", BITS, features_of(lambda h, x: h.bits(x).astype(np.float64))),
    "cnn_control": spec(lambda: R.HybridCnn("classical"), "classical", "classical_measured", IMAGES,
                        features_of(lambda h, x: before_head(h.model, "head", x.images))),
    "random_filter_control": spec(lambda: R.Quanvolution(False), "classical", "classical_measured", IMAGES, features_of(penultimate)),
    "tt_mlp": spec(borrowed(lambda: H.TtMlp(4), "tt_mlp", "Tensor-train MLP on backbone features", "inspired"), "classical",
                   "classical_measured", BACKBONE,
                   features_of(lambda h, x: h.method.model[:2](torch.as_tensor(h.method._pad(h.feats.spectra(x.features)))).detach().double().numpy()),
                   comparators=("logistic",)),
    # gate models, simulated exactly
    "quantum_transfer": spec(lambda: R.QuantumTransfer(True), "qml", "ideal_statevector", BACKBONE,
                             features_of(lambda h, x: before_head(h.model, "post", x.features)),
                             comparators=("transfer_control", "logistic"), qubits=8, group="gate"),
    "quantum_kernel_product": spec(borrowed(lambda: H.QuantumKernelSvm(False), "quantum_kernel_product", "Quantum kernel SVM, no entanglement", "gate"),
                                   "qml", "ideal_statevector", REDUCED, kernel_of(fidelity), comparators=("svm_reduced", "rff_control"),
                                   qubits=8, group="gate"),
    "quantum_kernel_zz": spec(borrowed(lambda: H.QuantumKernelSvm(True), "quantum_kernel_zz", "Quantum kernel SVM, ZZ feature map", "gate"),
                              "qml", "ideal_statevector", REDUCED, kernel_of(fidelity), comparators=("svm_reduced", "rff_control"),
                              qubits=8, group="gate"),
    "quantum_extreme_learning": spec(borrowed(H.QuantumExtremeLearning, "quantum_extreme_learning", "Quantum extreme learning", "gate"),
                                     "qml", "ideal_statevector", REDUCED,
                                     features_of(lambda h, x: h.method.features(h.feats.angles(x.features)).astype(np.float64)),
                                     comparators=("rff_control", "svm_reduced"), qubits=8, group="gate"),
    "readout_circuit": spec(R.ReadoutCircuit, "qml", "ideal_statevector", BITS, features_of(readout_outputs),
                            comparators=("readout_control", "logistic"), qubits=17, group="gate"),
    "hybrid_cnn_product": spec(lambda: R.HybridCnn("product"), "qml", "ideal_statevector", IMAGES,
                               features_of(lambda h, x: before_head(h.model, "head", x.images)), comparators=("cnn_control",), qubits=4, group="gate"),
    "hybrid_cnn_entangled": spec(lambda: R.HybridCnn("entangled"), "qml", "ideal_statevector", IMAGES,
                                 features_of(lambda h, x: before_head(h.model, "head", x.images)), comparators=("cnn_control",), qubits=4, group="gate"),
    "quanvolution": spec(lambda: R.Quanvolution(True), "qml", "ideal_statevector", IMAGES, features_of(penultimate),
                         comparators=("random_filter_control", "cnn_control"), qubits=4, group="gate"),
}
ORDER = ("logistic", "transfer_control", "svm_reduced", "rff_control", "readout_control", "cnn_control", "random_filter_control", "tt_mlp",
         "quantum_transfer", "quantum_kernel_product", "quantum_kernel_zz", "quantum_extreme_learning", "readout_circuit",
         "hybrid_cnn_product", "hybrid_cnn_entangled", "quanvolution")
# The first pass compared quanvolution with its own control only, and the checker called it ahead at two sizes. That control
# is at chance with 20 images per class, so the CNN on the same images was added as a second comparator. Both verdicts are saved.
FIRST_PASS = {"quanvolution": ("random_filter_control",)}
KERNEL_REFERENCES = ("svm_reduced", "logistic")  # an RBF kernel on the eight inputs, and the linear kernel on the backbone features
RUN_FIELDS = ("seeds", "train", "test", "berlin", "berlin_balanced", "fit_s", "predict_s", "quantum_fit_s", "quantum_predict_s")
QUALITIES = {"test": "accuracy on the EuroSAT test split, in percent",
             "berlin_balanced": "agreement with ESA WorldCover on the Berlin scene, averaged over land-cover groups, in percent"}


def model_inputs(key, head, x):
    """The inputs a model is given, for the checker's default RBF reference."""
    kind = MODELS[key]["inputs"]
    if kind == BACKBONE:
        return x.features
    if kind == REDUCED:
        return head.feats.angles(x.features)
    if kind == BITS:
        return head.bits(x)
    return x.images.reshape(len(x.images), -1).astype(np.float64) / 255.0


def diagnostics(key, head, x, targets, seed):
    """The checker's record of one fitted model on its training images, and the features it was computed from."""
    kind, value = MODELS[key]["representation"](head, x)
    features = A.trace_normalized(A.kernel_features(value) if kind == "kernel" else value)
    rec = A.record(key, MODELS[key]["kind"], features, model_inputs(key, head, x), targets, seed)
    out = A.scalars(rec, features, targets)
    out["representation"] = kind
    l1 = A.checker().l1
    index = np.sort(np.random.default_rng(seed).choice(len(features), min(A.SUBSET_ROWS, len(features)), replace=False))
    kernel = features[index] @ features[index].T
    curve = [l1.model_complexity(kernel, targets[index], lam) for lam in LAMBDAS]
    out["complexity_curve"] = {"regularization": list(LAMBDAS), "s_k_share": [float(np.mean(c["s_k"]) / len(index)) for c in curve],
                               "training_share": [float(np.mean(c["training_error_term"]) / len(index)) for c in curve]}
    return out, {"features": features, "record": rec}


def contract(metric, classes, test_count):
    return A.checker().l1.learning_service_contract(
        task=f"classify a 64 x 64 Sentinel-2 patch into {classes} land-cover classes",
        accuracy_metric=metric,
        accuracy_estimator={"estimator": "share of correct patches (EuroSAT) or mean recall of the land-cover groups (Berlin)",
                            "test_patches": int(test_count), "confidence": "paired one-sided t tests over training draws, Holm-adjusted over training sizes"},
        accuracy_epsilon=EPSILON, quality_direction="higher",
        data_protocol={"split": "the 80/20 stratified split of run.py; training draws are class-balanced subsets of the training split",
                       "preprocessing": "backbone features standardized on the whole training split, as in run.py"},
        size_axis="training images per class", tuning_budget={"search": "each model's own settings and grids of run.py"}, seeds=list(SEEDS))


def comparisons(runs, labels, quality, metric, classes, test_count, comparators=None):
    """The checker's paired comparison of every model with its comparators, or of the models and comparators given."""
    declared = contract(metric, classes, test_count)
    today = datetime.date.today().isoformat()
    out = {}
    for key in ORDER:
        s = MODELS[key]
        against = s["comparators"] if comparators is None else comparators.get(key, ())
        if not against:
            continue
        resources = {"qubits": s["qubits"], "evidence_type": s["evidence_type"]} if s["kind"] == "qml" else None
        reference = A.evidence(labels[key], runs[key], quality, resources)
        others = [A.evidence(labels[c], runs[c], quality) for c in against]
        entry = A.quality_comparison(declared, reference, others, ALPHA, today)
        entry["reference_key"], entry["comparator_keys"] = key, list(against)
        strict = dict(declared, fields=dict(declared["fields"], accuracy_epsilon=EPSILON_STRICT))
        entry["at_strict_tolerance"] = {k: v for k, v in A.quality_comparison(strict, reference, others, ALPHA, today).items()
                                        if k in ("status", "accuracy_epsilon", "size_status")}
        out[key] = entry
    return out


def frontiers(runs, labels, classes, test_count):
    """Fewest training images at which a classical model and a gate model reach each accuracy target on the EuroSAT test split."""
    scaling = A.checker().scaling
    resource = {"name": "training_images", "unit": "labelled images", "scope": "images drawn from the EuroSAT training split, all classes together"}
    scale = {"test_patches": int(test_count)}
    models = [{"name": labels[key], "kind": MODELS[key]["kind"], "evidence_type": MODELS[key]["evidence_type"],
               "cells": [{"configuration": f"{size} images per class", "scale": scale, "seeds": list(runs[key][size]["seeds"]),
                          "quality": [float(v) for v in runs[key][size]["test"]], "resource": dict(resource, value=int(size) * classes)}
                         for size in runs[key]]} for key in ORDER]
    out = []
    for target in TARGETS:
        declared = scaling.learning_scaling_contract(
            task="classify the EuroSAT test split", quality_metric=QUALITIES["test"], quality_target=target, quality_direction="higher",
            max_failure_probability=MISS_PROBABILITY, confidence=CONFIDENCE, size_axes=["test_patches"], scales=[scale], seeds=list(SEEDS),
            data_protocol={"split": "80/20 stratified", "training_draws": len(SEEDS)}, tuning_budget={"search": "each model's settings of run.py"},
            resource=resource)
        out.append(A.frontier(declared, models))
    return {"gate": out}


class Data:
    """EuroSAT, its split, the backbone features, and the Berlin scene with its reference: what every draw shares."""

    def __init__(self):
        self.images, self.labels, self.classes = C.load_eurosat()
        self.train, self.test = C.stratified_split(self.labels)
        self.to_coarse = np.array([C.EUROSAT_TO_COARSE[c] for c in self.classes])
        self.features = C.cached_features("eurosat", self.images)
        self.scaler = StandardScaler().fit(self.features[self.train])
        scene, cover = C.load_scene()
        patches, _ = C.cut_patches(C.match_statistics(scene, self.images[self.train]))
        cache = C.DATA / "eurosat" / "features_berlin.npy"
        if cache.exists() and len(np.load(cache, mmap_mode="r")) == len(patches):
            scene_features = np.load(cache)
        else:
            scene_features = C.backbone_features(patches)
            np.save(cache, scene_features)
        self.x_test = R.Inputs(self.scaler.transform(self.features[self.test]), self.images[self.test])
        self.x_scene = R.Inputs(self.scaler.transform(scene_features), patches)
        self.reference = C.reference_patches(cover, purity=0.9)
        self.known = self.reference >= 0
        self.groups = [g for g in range(len(C.COARSE)) if (self.reference == g).any()]

    def berlin(self, prediction):
        """Agreement with WorldCover on the scored patches, and its mean over the land-cover groups."""
        coarse = self.to_coarse[prediction]
        return (100.0 * float((coarse[self.known] == self.reference[self.known]).mean()),
                100.0 * float(np.mean([(coarse[self.reference == g] == g).mean() for g in self.groups])))


def collect(data, draws, sizes, log):
    """Train and score every model on the given training draws, and run the checker's diagnostics on the first of them."""
    labels, classes, train = data.labels, data.classes, data.train
    runs = {key: {size: {field: [] for field in RUN_FIELDS} for size in sizes} for key in ORDER}
    criteria = {key: {size: [] for size in sizes} for key in ORDER}
    geometry = {size: [] for size in sizes}
    names, details = {}, {}
    for seed in draws:
        for size in sizes:
            rng = np.random.default_rng(seed)
            index = np.sort(np.concatenate([rng.choice(train[labels[train] == c], size, replace=False) for c in range(len(classes))]))
            x_train, y_train = R.Inputs(data.scaler.transform(data.features[index]), data.images[index]), labels[index]
            targets = A.one_vs_rest(y_train, np.arange(len(classes)))
            fitted = {}
            for key in ORDER:
                head = MODELS[key]["build"]()
                _, fit_s, quantum_fit = A.timed(head.fit, x_train, y_train, seed)
                (on_test, on_scene), predict_s, quantum_predict = A.timed(lambda: (head.predict(data.x_test), head.predict(data.x_scene)))
                if key == "quantum_extreme_learning":  # its fit also trains the control, which is timed as a model of its own
                    fit_s = max(quantum_fit, fit_s - runs["rff_control"][size]["fit_s"][-1])
                if key == "readout_circuit":  # likewise for the logistic regression on its bits
                    fit_s = max(quantum_fit, fit_s - runs["readout_control"][size]["fit_s"][-1])
                agreement, balanced = data.berlin(on_scene)
                run = runs[key][size]
                for field, value in (("seeds", seed), ("fit_s", fit_s), ("predict_s", predict_s), ("quantum_fit_s", quantum_fit),
                                     ("quantum_predict_s", quantum_predict), ("train", 100.0 * float((head.predict(x_train) == y_train).mean())),
                                     ("test", 100.0 * float((on_test == labels[data.test]).mean())), ("berlin", agreement), ("berlin_balanced", balanced)):
                    run[field].append(value)
                names[key] = head.label
                details[key] = {"family": head.family, "note": head.note, "papers": list(head.papers), "parameters": head.extra.get("parameters")}
                if seed < DIAGNOSTIC_SEEDS:
                    values, fitted[key] = diagnostics(key, head, x_train, targets, seed)
                    criteria[key][size].append(values)
            if fitted:
                gate = [key for key in ORDER if MODELS[key]["group"] == "gate"]
                geometry[size].append(A.geometry(fitted, KERNEL_REFERENCES, gate, G_SHARE, seed, paper_rule=("svm_reduced",)))
            log(f"draw {seed}, {size} per class: " + ", ".join(f"{key[:4]}{key.split('_')[-1][:3]} {runs[key][size]['test'][-1]:.0f}/{runs[key][size]['berlin_balanced'][-1]:.0f}" for key in ORDER))
    return {"per_draw": {"runs": runs}, "per_diagnostic_draw": {"criteria": criteria, "geometry": geometry},
            "static": {"labels": names, "details": details}}


def finish(data, payload):
    """The result file: the measurements of every draw, and what the checker concludes from them."""
    runs = payload["per_draw"]["runs"]
    criteria, geometry = payload["per_diagnostic_draw"]["criteria"], payload["per_diagnostic_draw"]["geometry"]
    names, details = payload["static"]["labels"], payload["static"]["details"]
    sizes = sorted(runs[ORDER[0]], key=int)
    classes, test, known, reference = data.classes, data.test, data.known, data.reference
    result = {
        "checker": A.provenance(),
        "protocol": {
            "eurosat": "27,000 patches, the 80/20 stratified split of run.py; every model is trained on the same class-balanced draw of the training split",
            "scene": "Sentinel-2 L2A true colour, western Berlin, 26 June 2026, 3,969 patches of 64 pixels with stride 32; each colour channel "
                     "shifted and scaled to the mean and standard deviation of the EuroSAT training images",
            "reference": "ESA WorldCover 2021; only patches where one land-cover group covers at least 90% are compared",
            "reference_patches": {C.COARSE[g]: int((reference == g).sum()) for g in range(len(C.COARSE))},
            "classes": classes, "test_images": int(len(test)), "training_images_per_class": [int(size) for size in sizes], "training_draws": len(SEEDS),
            "diagnostic_draws": min(DIAGNOSTIC_SEEDS, len(SEEDS)),
            "declared": {"accuracy_epsilon": EPSILON, "accuracy_epsilon_strict": EPSILON_STRICT, "alpha": ALPHA, "accuracy_targets": list(TARGETS),
                         "max_failure_probability": MISS_PROBABILITY, "confidence": CONFIDENCE, "g_threshold_share_of_sqrt_rows": G_SHARE,
                         "regularization": A.REGULARIZATION, "ridge_alpha": A.RIDGE_ALPHA, "max_training_error": A.MAX_TRAINING_ERROR,
                         "when": "fixed in advantage_check.py before this study was run; the accuracies of the earlier studies were known"},
            "targets_coding": "one column per class, +1 for the class and -1 otherwise",
            "kernel_machines": "a kernel machine enters as the N-column feature matrix whose Gram matrix is its kernel, so its "
                               "read-out has as many parameters as training images",
            "geometry_rows": f"kernel geometry and model complexity use a random subset of at most {A.SUBSET_ROWS} training images",
            "trace": "every feature matrix is scaled to a Gram matrix of trace N before the diagnostics",
            "seconds": "wall-clock seconds on one machine, measured while other draws ran beside it, for the fit and for classifying the test split "
                       "and the scene. A quantum model's classical seconds are its total minus the simulated circuit work, and the whole backward "
                       "pass of a hybrid network counts as circuit work; quantum execution time is not estimated",
            "simulation": "Exact state-vector simulation without noise or shot sampling; the readout circuit is evaluated in closed form.",
            "differs_from_run_py": "run.py trains each model on its own number of images; here all models get the same draws",
            "processes": payload["processes"],
        },
        "qualities": QUALITIES,
        "models": {key: dict(details[key], label=names[key], kind=MODELS[key]["kind"], evidence_type=MODELS[key]["evidence_type"],
                             inputs=MODELS[key]["inputs"], group=MODELS[key]["group"], comparators=list(MODELS[key]["comparators"]),
                             qubits=MODELS[key]["qubits"]) for key in ORDER},
        "runs": runs, "criteria": criteria, "geometry": geometry,
        "quality_comparisons": {quality: comparisons(runs, names, quality, metric, len(classes), len(test) if quality == "test" else int(known.sum()))
                                for quality, metric in QUALITIES.items()},
        "first_pass_comparisons": {
            "note": "The comparison as first run, with a single comparator; superseded by quality_comparisons, which adds a second one.",
            **{quality: comparisons(runs, names, quality, metric, len(classes), len(test) if quality == "test" else int(known.sum()), FIRST_PASS)
               for quality, metric in QUALITIES.items()}},
        "frontiers": frontiers(runs, names, len(classes), len(test)),
    }
    top = sizes[-1]
    mean = lambda key, field: float(np.mean([c[field] for c in criteria[key][top]]))
    scores = {where: [float(np.mean(runs[key][top][where])) for key in ORDER] for where in ("test", "berlin_balanced")}
    result["diagnostic_rank_correlation"] = {
        "models": list(ORDER), "training_images_per_class": int(top),
        **{field: {where: A.rank_correlation([mean(key, field) for key in ORDER], values) for where, values in scores.items()}
           for field in ("kernel_target_alignment", "effective_dimension", "normalized_effective_dimension", "effective_degrees_of_freedom",
                         "model_complexity_share")},
        "cumulative_power_top_10": {where: A.rank_correlation([float(np.mean([c["cumulative_power_top"]["10"] for c in criteria[key][top]]))
                                                               for key in ORDER], values) for where, values in scores.items()},
    }
    result["runtime_seconds"] = round(payload["seconds"], 1)
    return result


def main():
    global SEEDS
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="training draws (fewer only for a trial run; the contract declares ten)")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--out", default="", help="suffix of the result file, for a trial run")
    parser.add_argument("--draws", type=int, nargs="+", help="run only these draws and save them as a part, so that draws can run in parallel")
    parser.add_argument("--parts", default="", help="folder of the parts written with --draws")
    parser.add_argument("--merge", action="store_true", help="combine the parts of all draws into the result file")
    args = parser.parse_args()
    SEEDS = tuple(range(args.seeds))
    start = time.time()
    log = lambda text: print(f"eurosat  {text}   ({round(time.time() - start)} s)", flush=True)
    A.checker()
    data = Data()
    log(f"data ready: {len(data.train)} training images, {len(data.test)} test images, {len(data.reference)} Berlin patches ({int(data.known.sum())} scored)")
    if args.merge:
        payload = A.merge_parts(A.load_parts(args.parts, "eurosat"), SEEDS)
    else:
        draws = args.draws or list(SEEDS)
        part = dict(collect(data, draws, args.sizes, log), seconds=time.time() - start)
        diagnostic = [seed for seed in draws if seed < DIAGNOSTIC_SEEDS]
        if args.draws:
            log(f"wrote {A.save_part(args.parts, 'eurosat', draws, diagnostic, part)}")
            return
        payload = A.merge_parts([dict(part, draws=draws, diagnostic_draws=diagnostic)], SEEDS)
    path = C.RESULTS / f"eurosat_advantage{args.out}.json"
    path.write_text(json.dumps(A.rounded(finish(data, payload)), indent=2) + "\n", encoding="utf-8")
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
