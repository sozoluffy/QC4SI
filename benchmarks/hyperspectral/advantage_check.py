"""Capacity, generalization, and the case for a quantum advantage, measured with quantum-advantage-checker.

    python benchmarks/hyperspectral/advantage_check.py --scene pavia_u
    python benchmarks/hyperspectral/advantage_check.py --scene indian_pines
    python benchmarks/hyperspectral/advantage_check.py --scene salinas

The 13 methods of ``run.py`` and one more classical control are trained on the held-out-block
protocol at four training sizes and ten training draws, and every number is handed to the L1
learning layer of the ``quantum-advantage-checker`` package (``qc4eo/advantage.py`` is the
bridge). The checker defines the metrics; this script only supplies models and data.

capacity          For each model with a feature map or a kernel: numerical rank, ridge effective
                  degrees of freedom, and the effective dimension of Abbas et al. (2021) of its
                  linear read-out. For the circuit classifier and the MLP of equal parameter
                  count: the effective dimension from Fisher matrices at uniform parameter draws.
generalization    Accuracy on the training pixels, on unseen pixels of the training blocks, and
                  on the held-out blocks; kernel-target alignment and cumulative target power;
                  the model complexity s_K of Huang et al. (2021) over a range of regularization.
quantum advantage The geometric difference of Huang et al. from two classical kernels to each
                  gate model; paired tests of held-out accuracy against classical comparators on
                  the same inputs, at a tolerance declared below; and the fewest training pixels
                  at which a classical and a quantum model reach a declared accuracy.

Every constant below was fixed before this study was run. The accuracies of the earlier studies
were known by then, so the tolerance and the targets are not blind choices; the paired
differences and every per-draw score are saved so that another tolerance can be applied.

Circuits are simulated exactly and QUBOs are solved by simulated annealing. The seconds compared
are classical seconds: for a quantum model, what remains after the simulated circuit work is
taken out. Quantum execution time is not estimated, and the checker reports
``practical_quantum_advantage: NOT_EVALUATED``.

Results go to ``<scene>_advantage.json``; ``figures.py`` draws them.
"""
from __future__ import annotations

import argparse
import datetime
import math
import time
import warnings

import numpy as np
import torch
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

from common import RESULTS, Features, save_json, score
import methods as M
from physics_features import load_scene
from qc4eo import advantage as A
from qc4eo import qsim

warnings.filterwarnings("ignore")

SIZES = (10, 20, 50, 100)  # training pixels per class
SEEDS = tuple(range(10))  # training draws
DIAGNOSTIC_SEEDS = 3  # draws on which the feature diagnostics are computed (they need no test pixel)
EPSILON = 2.0  # tolerance of the paired comparison, in points of overall accuracy on the held-out blocks
EPSILON_STRICT = 1.0  # the same comparison at half the tolerance, saved as a sensitivity check
ALPHA = 0.05
TARGETS = (40.0, 50.0, 60.0, 70.0, 80.0)  # accuracy targets of the label-frontier, in percent
MISS_PROBABILITY = 0.25  # a configuration meets a target when at most this share of its draws miss it
CONFIDENCE = 0.95
G_SHARE = 0.1  # the declared threshold on the geometric difference, as a share of sqrt(N)
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)  # regularization values of the model-complexity curve
FISHER_DRAWS, FISHER_ROWS = 100, 100
FISHER_COUNTS = (1_000, 3_000, 10_000, 30_000, 100_000, 1_000_000)

GATE_INPUTS = "8 PCA features, scaled to [0, pi]"
ALL_BANDS = "all bands, standardized"


RffControl = A.RffControl  # the control of quantum extreme learning, as a model of its own


class ExactSvmEnsemble(M.QuboSvmEnsemble):
    """The QUBO SVM ensemble with an exact solver in place of each QUBO: the control ``QuboSvmEnsemble`` fits beside itself.

    The subsets are drawn exactly as there, so the two ensembles differ only in how each small SVM is solved.
    """

    key, family, papers = "svm_ensemble_exact", "classical", ()
    label = "SVM ensemble, exact solver"
    note = "The subsets, kernel, and box constraint of the QUBO SVM ensemble, each small SVM solved exactly."

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        self.gamma = 1.0 / (x.shape[1] * x.var())
        rng = np.random.default_rng(seed)
        self.controls = []
        for c in range(1, int(y.max()) + 1):
            positive, negative = np.flatnonzero(y == c), np.flatnonzero(y != c)
            for _ in range(self.members):
                half = min(self.subset // 2, len(positive))
                index = np.concatenate([rng.choice(positive, half, replace=False), rng.choice(negative, half, replace=False)])
                self.controls.append((c, SVC(kernel="rbf", C=3.0, gamma=self.gamma).fit(x[index], np.where(y[index] == c, 1.0, -1.0))))
        self.extra = {"machines": len(self.controls), "gamma": float(self.gamma)}

    def predict(self, feats, cube):
        return self.predict_control(feats, cube)


class ExactCoresetSvm(M.CoresetQuboSvm):
    """The coreset SVM with an exact solver in place of the QUBO: the same coreset, weights, kernel, and box constraint.

    In the QUBO a dual coefficient is at most three times the weight of its point; ``C=3`` with the weights as sample
    weights is that constraint.
    """

    key, family, papers = "coreset_exact_svm", "classical", ()
    label = "Coreset + weighted SVM, exact solver"
    note = "The coreset and weights of the coreset QUBO SVM, each one-vs-rest SVM solved exactly."

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        self.gamma = 1.0 / (x.shape[1] * x.var())
        rng = np.random.default_rng(seed)
        index, weight = [], []
        for c in range(1, int(y.max()) + 1):
            members = np.flatnonzero(y == c)
            local, w = M.lightweight_coreset(x[members], self.size_per_class, rng)
            index.append(members[local])
            weight.append(w)
        index, weight = np.concatenate(index), np.concatenate(weight)
        weight = weight / weight.mean()
        self.support = x[index]
        self.models = [SVC(kernel="rbf", C=3.0, gamma=self.gamma).fit(self.support, np.where(y[index] == c, 1.0, -1.0), sample_weight=weight)
                       for c in range(1, int(y.max()) + 1)]
        self.extra = {"coreset_size": len(index)}

    def predict(self, feats, cube):
        x = feats.spectra(cube)
        return np.stack([model.decision_function(x) for model in self.models], 1).argmax(1) + 1


class GreedyBandSelection(M.BandSelectionSvm):
    """Band selection by the greedy form of the same criterion, then the same SVM: the control of the band-selection QUBO."""

    key, family, papers = "greedy_band_selection", "classical", ()
    label = "Greedy band selection (12 bands) + SVM"
    note = "The relevance and redundancy of the band-selection QUBO, maximized greedily, then the same SVM on the chosen bands."

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        relevance, redundancy = M.mutual_information(x, y)
        self.bands = M.greedy_mrmr(relevance, redundancy, self.k)
        self.model = SVC(kernel="rbf", C=100, gamma="scale").fit(x[:, self.bands], y)
        self.extra = {"selected_bands": self.bands.tolist()}


# ----------------------------------------------------------------------------
# What each model is to the checker
# ----------------------------------------------------------------------------
def _kernel(function):
    return lambda method, feats, x: ("kernel", function(method, feats, x))


def _features(function):
    return lambda method, feats, x: ("features", function(method, feats, x))


@torch.no_grad()
def _before_head(model, head, x):
    """What a network passes to its last linear layer."""
    kept = getattr(model, head)
    setattr(model, head, torch.nn.Identity())
    try:
        return model(torch.as_tensor(x)).double().numpy()
    finally:
        setattr(model, head, kept)


@torch.no_grad()
def _mps_features(method, feats, x):
    """The two half-chain vectors of the matrix product state; the class tensor is a linear read-out of their product."""
    model, x = method.model, torch.as_tensor(feats.unit_spectra(x))
    site = (1 - x)[:, :, None, None] * model.cores[:, 0] + x[:, :, None, None] * model.cores[:, 1]
    left = torch.einsum("i,bij->bj", model.left, M._chain(site[:, : model.middle]))
    right = torch.einsum("bij,j->bi", M._chain(site[:, model.middle:]), model.right)
    return torch.einsum("bi,bj->bij", left, right).reshape(len(x), -1).double().numpy()


def _spec(build, kind, evidence, inputs, representation=None, comparators=(), qubits=None, group=None):
    return {"build": build, "kind": kind, "evidence_type": evidence, "inputs": inputs, "representation": representation,
            "comparators": tuple(comparators), "qubits": qubits, "group": group}


SAME_INPUTS = ("svm_reduced", "mlp_reduced", "rff_control")  # the classical models that get the same eight inputs
MODELS = {
    # classical models
    "svm_all_bands": _spec(M.SvmAllBands, "classical", "classical_measured", ALL_BANDS,
                           _kernel(lambda m, f, x: rbf_kernel(f.spectra(x), gamma=m.model._gamma))),
    "svm_reduced": _spec(M.SvmReduced, "classical", "classical_measured", GATE_INPUTS,
                         _kernel(lambda m, f, x: rbf_kernel(f.angles(x), gamma=m.model._gamma))),
    "mlp_reduced": _spec(M.MlpReduced, "classical", "classical_measured", GATE_INPUTS,
                         _features(lambda m, f, x: m.model[:2](torch.as_tensor(f.angles(x))).detach().double().numpy())),
    "rff_control": _spec(RffControl, "classical", "classical_measured", GATE_INPUTS,
                         _features(lambda m, f, x: m.model[0].transform(f.angles(x)))),
    # the like-for-like classical controls of the tensor networks and of the annealing formulations
    "mlp_dense": _spec(lambda: M.TtMlp(None, 64), "classical", "classical_measured", ALL_BANDS),
    "svm_ensemble_exact": _spec(ExactSvmEnsemble, "classical", "classical_measured", ALL_BANDS),
    "coreset_exact_svm": _spec(ExactCoresetSvm, "classical", "classical_measured", ALL_BANDS),
    "greedy_band_selection": _spec(GreedyBandSelection, "classical", "classical_measured", ALL_BANDS),
    # tensor networks: classical models by construction
    "tt_mlp_rank4": _spec(lambda: M.TtMlp(4), "classical", "classical_measured", ALL_BANDS,
                          _features(lambda m, f, x: m.model[:2](torch.as_tensor(m._pad(f.spectra(x)))).detach().double().numpy()),
                          comparators=("mlp_dense", "svm_all_bands")),
    "mps_classifier": _spec(M.MpsClassifier, "classical", "classical_measured", "all bands, scaled to [0, 1]", _features(_mps_features),
                            comparators=("mlp_dense", "svm_all_bands")),
    # gate models, simulated exactly
    "quantum_kernel_product": _spec(lambda: M.QuantumKernelSvm(False), "qml", "ideal_statevector", GATE_INPUTS,
                                    _kernel(lambda m, f, x: qsim.fidelity_kernel(m.train_states, m.train_states).double().numpy()),
                                    comparators=SAME_INPUTS, qubits=8, group="gate"),
    "quantum_kernel_zz": _spec(lambda: M.QuantumKernelSvm(True), "qml", "ideal_statevector", GATE_INPUTS,
                               _kernel(lambda m, f, x: qsim.fidelity_kernel(m.train_states, m.train_states).double().numpy()),
                               comparators=SAME_INPUTS, qubits=8, group="gate"),
    "quantum_extreme_learning": _spec(M.QuantumExtremeLearning, "qml", "ideal_statevector", GATE_INPUTS,
                                      _features(lambda m, f, x: m.features(f.angles(x)).astype(np.float64)),
                                      comparators=("rff_control", "svm_reduced", "mlp_reduced"), qubits=8, group="gate"),
    "circuit_classifier": _spec(M.CircuitClassifier, "qml", "ideal_statevector", GATE_INPUTS,
                                _features(lambda m, f, x: _before_head(m.model, "head", f.angles(x))),
                                comparators=("mlp_reduced", "svm_reduced", "rff_control"), qubits=8, group="gate"),
    # annealing formulations: QUBOs solved by classical simulated annealing
    "qubo_svm_ensemble": _spec(M.QuboSvmEnsemble, "qml", "sampled_simulation", ALL_BANDS,
                               _kernel(lambda m, f, x: rbf_kernel(f.spectra(x), gamma=m.gamma)),
                               comparators=("svm_ensemble_exact", "svm_all_bands"), group="annealing"),
    "coreset_qubo_svm": _spec(M.CoresetQuboSvm, "qml", "sampled_simulation", ALL_BANDS,
                              _kernel(lambda m, f, x: rbf_kernel(f.spectra(x), gamma=m.gamma)),
                              comparators=("coreset_exact_svm", "svm_all_bands"), group="annealing"),
    "qubo_band_selection": _spec(M.BandSelectionSvm, "qml", "sampled_simulation", ALL_BANDS,
                                 _kernel(lambda m, f, x: rbf_kernel(f.spectra(x)[:, m.bands], gamma=m.model._gamma)),
                                 comparators=("greedy_band_selection", "svm_all_bands"), group="annealing"),
    "qboost": _spec(M.QBoost, "qml", "sampled_simulation", ALL_BANDS, None, comparators=("svm_all_bands",), group="annealing"),
}
EXTRA = ("mlp_dense", "svm_ensemble_exact", "coreset_exact_svm", "greedy_band_selection")  # the controls added after the first pass
ORDER = ("svm_all_bands", "svm_reduced", "mlp_reduced", "rff_control", *EXTRA, "tt_mlp_rank4", "mps_classifier", "quantum_kernel_product",
         "quantum_kernel_zz", "quantum_extreme_learning", "circuit_classifier", "qubo_svm_ensemble", "coreset_qubo_svm",
         "qubo_band_selection", "qboost")
# The first pass compared the tensor networks and the annealing formulations with the SVM on all bands only. The checker then
# called the tensor-train MLP and the coreset QUBO SVM ahead at some sizes on Pavia University. Their like-for-like controls
# (the uncompressed MLP; exact solvers; greedy selection) were added before the result was used. Both verdicts are saved.
FIRST_PASS = {key: ("svm_all_bands",) for key in ("tt_mlp_rank4", "mps_classifier", "qubo_svm_ensemble", "coreset_qubo_svm", "qubo_band_selection")}
KERNEL_REFERENCES = ("svm_reduced", "svm_all_bands")  # classical kernels the gate models are compared with geometrically
RUN_FIELDS = ("seeds", "train", "in_region", "in_region_average", "held_out", "held_out_average", "fit_s", "predict_s", "quantum_fit_s",
              "quantum_predict_s")


def model_inputs(key, feats, x):
    """The inputs a model is given, for the checker's default RBF reference."""
    kind = MODELS[key]["inputs"]
    return feats.angles(x) if kind == GATE_INPUTS else feats.unit_spectra(x) if "[0, 1]" in kind else feats.spectra(x)


def diagnostics(key, method, feats, x, targets, seed):
    """The checker's record of one fitted model on its training pixels, and the features it was computed from."""
    kind, value = MODELS[key]["representation"](method, feats, x)
    features = A.trace_normalized(A.kernel_features(value) if kind == "kernel" else value)
    rec = A.record(key, MODELS[key]["kind"], features, model_inputs(key, feats, x), targets, seed)
    out = A.scalars(rec, features, targets)
    out["representation"] = kind
    l1 = A.checker().l1
    curve = [l1.model_complexity(features @ features.T, targets, lam) for lam in LAMBDAS]
    out["complexity_curve"] = {"regularization": list(LAMBDAS), "s_k_share": [float(np.mean(c["s_k"]) / len(features)) for c in curve],
                               "training_share": [float(np.mean(c["training_error_term"]) / len(features)) for c in curve]}
    return out, {"features": features, "record": rec}


def fisher(scene, feats, x, seed=0):
    """Effective dimension of the circuit classifier and of the MLP with the same number of parameters."""
    classes = scene.num_classes
    hidden = max(2, round((M.CircuitClassifier.parameter_count(8, classes) - classes) / (9 + classes)))
    rows = feats.angles(x)[np.random.default_rng(seed).choice(len(x), min(FISHER_ROWS, len(x)), replace=False)]
    torch.manual_seed(seed)
    models = {"circuit_classifier": M._PixelCircuit(8, M.CircuitClassifier.layers, classes),
              "mlp_reduced": torch.nn.Sequential(torch.nn.Linear(8, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, classes))}
    out = {"source": "Abbas et al. 2021, The power of quantum neural networks, Def. 3.1 and Eq. 3", "rows": int(len(rows)),
           "parameter_space": "uniform on [-1, 1]^d", "interval": "pointwise 95% bootstrap over the parameter draws", "models": {}}
    for key, model in models.items():
        matrices = A.fisher_matrices(model, rows, FISHER_DRAWS, seed)
        out["models"][key] = A.effective_dimensions(matrices, FISHER_COUNTS, seed=seed)
        spectrum = np.sort(np.linalg.eigvalsh(matrices.mean(0)))[::-1]
        out["models"][key]["mean_fisher_spectrum"] = (spectrum / spectrum.sum()).tolist()
    return out


def contract(scene, title):
    """The service that every model is asked to provide, in the checker's words."""
    grids = "each model's own grid of run.py, searched by 3-fold cross-validation on the training pixels"
    return A.checker().l1.learning_service_contract(
        task=f"{title}: classify a pixel of the held-out blocks into {scene.num_classes} land-cover classes",
        accuracy_metric="overall accuracy on the labelled pixels of the held-out blocks, in percent",
        accuracy_estimator={"estimator": "share of correctly classified held-out pixels", "test_pixels": int(len(scene.test_index)),
                            "confidence": "paired one-sided t tests over training draws, Holm-adjusted over training sizes"},
        accuracy_epsilon=EPSILON, quality_direction="higher",
        data_protocol={"partition": "blocks; 30% of the blocks supply every training pixel", "training_blocks": scene.train_blocks.tolist(),
                       "preprocessing": "standardization and PCA fitted on the training pixels of the draw"},
        size_axis="training pixels per class", tuning_budget={"search": grids}, seeds=list(SEEDS))


def comparisons(scene, title, runs, labels, comparators=None):
    """The checker's paired comparison of every model with its classical comparators (or with those given), at both tolerances."""
    declared = contract(scene, title)
    today = datetime.date.today().isoformat()
    out = {}
    for key in ORDER:
        spec = MODELS[key]
        against = spec["comparators"] if comparators is None else comparators.get(key, ())
        if not against:
            continue
        resources = {"qubits": spec["qubits"], "evidence_type": spec["evidence_type"]} if spec["kind"] == "qml" else None
        reference = A.evidence(labels[key], runs[key], "held_out", resources)
        others = [A.evidence(labels[c], runs[c], "held_out") for c in against]
        entry = A.quality_comparison(declared, reference, others, ALPHA, today)
        entry["reference_key"], entry["comparator_keys"] = key, list(against)
        strict = dict(declared, fields=dict(declared["fields"], accuracy_epsilon=EPSILON_STRICT))
        entry["at_strict_tolerance"] = {k: v for k, v in A.quality_comparison(strict, reference, others, ALPHA, today).items()
                                        if k in ("status", "accuracy_epsilon", "size_status")}
        out[key] = entry
    return out


def frontiers(scene, title, runs, labels):
    """Fewest training pixels at which a classical model and a quantum model reach each accuracy target."""
    scaling = A.checker().scaling
    classical = [key for key in ORDER if MODELS[key]["kind"] == "classical"]
    resource = {"name": "training_pixels", "unit": "labelled pixels", "scope": "pixels drawn from the training blocks, all classes together"}
    scale = {"held_out_pixels": int(len(scene.test_index))}
    out = {}
    for group in ("gate", "annealing"):
        members = classical + [key for key in ORDER if MODELS[key]["group"] == group]
        models = [{"name": labels[key], "kind": MODELS[key]["kind"], "evidence_type": MODELS[key]["evidence_type"],
                   "cells": [{"configuration": f"{size} pixels per class", "scale": scale, "seeds": list(runs[key][size]["seeds"]),
                              "quality": [float(v) for v in runs[key][size]["held_out"]],
                              "resource": dict(resource, value=int(size) * scene.num_classes)} for size in runs[key]]} for key in members]
        out[group] = []
        for target in TARGETS:
            declared = scaling.learning_scaling_contract(
                task=f"{title}: classify the held-out blocks", quality_metric="overall accuracy on the held-out blocks, in percent",
                quality_target=target, quality_direction="higher", max_failure_probability=MISS_PROBABILITY, confidence=CONFIDENCE,
                size_axes=["held_out_pixels"], scales=[scale], seeds=list(SEEDS),
                data_protocol={"partition": "blocks", "training_draws": len(SEEDS)}, tuning_budget={"search": "each model's grid of run.py"},
                resource=resource)
            out[group].append(A.frontier(declared, models))
    return out


def collect(scene, draws, sizes, log, keys=ORDER):
    """Train and score the models on the given training draws, and run the checker's diagnostics on the first of them."""
    labelled = np.flatnonzero(scene.labels > 0)
    held_out = ~scene.train_region[labelled]
    y = scene.labels[labelled]
    classes = np.arange(1, scene.num_classes + 1)
    runs = {key: {size: {field: [] for field in RUN_FIELDS} for size in sizes} for key in keys}
    criteria = {key: {size: [] for size in sizes} for key in keys if MODELS[key]["representation"]}
    geometry = {size: [] for size in sizes}
    embedded = {key: {size: [] for size in sizes} for key in ("quantum_extreme_learning", "qubo_svm_ensemble", "qboost") if key in keys}
    labels, details = {}, {}
    for seed in draws:
        for size in sizes:
            train = scene.sample_training(size, seed)
            feats = Features(scene, train)
            x, y_train = scene.cube[train], scene.labels[train]
            is_train = np.isin(labelled, train)
            targets = A.one_vs_rest(y_train, classes)
            fitted = {}
            for key in keys:
                method = MODELS[key]["build"]()
                _, fit_s, quantum_fit = A.timed(method.fit, feats, x, y_train, seed)
                prediction, predict_s, quantum_predict = A.timed(method.predict, feats, scene.cube[labelled])
                if key == "quantum_extreme_learning":  # its fit also trains the control, which is timed as a model of its own
                    fit_s = max(quantum_fit, fit_s - runs["rff_control"][size]["fit_s"][-1])
                run = runs[key][size]
                for field, value in (("seeds", seed), ("fit_s", fit_s), ("predict_s", predict_s), ("quantum_fit_s", quantum_fit),
                                     ("quantum_predict_s", quantum_predict),
                                     ("train", 100.0 * float((prediction[is_train] == y[is_train]).mean()))):
                    run[field].append(value)
                near = score(y[~held_out & ~is_train], prediction[~held_out & ~is_train], scene.num_classes)
                far = score(y[held_out], prediction[held_out], scene.num_classes)
                run["in_region"].append(near["overall_accuracy"])
                run["in_region_average"].append(near["average_accuracy"])
                run["held_out"].append(far["overall_accuracy"])
                run["held_out_average"].append(far["average_accuracy"])
                if key in embedded:
                    control = method.predict_control(feats, scene.cube[labelled])
                    embedded[key][size].append(score(y[held_out], control[held_out], scene.num_classes)["overall_accuracy"])
                labels[key], details[key] = method.label, {"family": method.family, "note": method.note, "papers": list(method.papers),
                                                           "parameters": method.extra.get("parameters")}
                if seed < DIAGNOSTIC_SEEDS and MODELS[key]["representation"]:
                    values, fitted[key] = diagnostics(key, method, feats, x, targets, seed)
                    criteria[key][size].append(values)
            if fitted:
                gate = [key for key in ORDER if MODELS[key]["group"] == "gate"]
                geometry[size].append(A.geometry(fitted, KERNEL_REFERENCES, gate, G_SHARE, seed))
            log(f"draw {seed}, {size} per class: " + ", ".join(f"{key.split('_')[0][:4]}{key.split('_')[-1][:3]} {runs[key][size]['held_out'][-1]:.0f}" for key in keys))
    return {"per_draw": {"runs": runs, "embedded": embedded}, "per_diagnostic_draw": {"criteria": criteria, "geometry": geometry},
            "static": {"labels": labels, "details": details}}


def finish(scene, payload):
    """The result file: the measurements of every draw, and what the checker concludes from them."""
    runs, embedded = payload["per_draw"]["runs"], payload["per_draw"]["embedded"]
    criteria, geometry = payload["per_diagnostic_draw"]["criteria"], payload["per_diagnostic_draw"]["geometry"]
    labels, details = payload["static"]["labels"], payload["static"]["details"]
    sizes = sorted(runs[ORDER[0]], key=int)
    title = scene.title
    train = scene.sample_training(int(sizes[-1]), 0)
    result = {
        "scene": title, "checker": A.provenance(),
        "protocol": {
            "partition": "held-out blocks, as in run.py", "training_blocks": scene.train_blocks.tolist(), "held_out_pixels": int(len(scene.test_index)),
            "labelled_pixels": int((scene.labels > 0).sum()), "classes": scene.classes, "training_pixels_per_class": [int(size) for size in sizes], "training_draws": len(SEEDS),
            "diagnostic_draws": min(DIAGNOSTIC_SEEDS, len(SEEDS)),
            "declared": {"accuracy_epsilon": EPSILON, "accuracy_epsilon_strict": EPSILON_STRICT, "alpha": ALPHA, "accuracy_targets": list(TARGETS),
                         "max_failure_probability": MISS_PROBABILITY, "confidence": CONFIDENCE, "g_threshold_share_of_sqrt_rows": G_SHARE,
                         "regularization": A.REGULARIZATION, "ridge_alpha": A.RIDGE_ALPHA, "max_training_error": A.MAX_TRAINING_ERROR,
                         "when": "fixed in advantage_check.py before this study was run; the accuracies of the earlier studies were known"},
            "targets_coding": "one column per class, +1 for the class and -1 otherwise",
            "accuracies": "train: on the training pixels, which are class-balanced, so overall and class-averaged accuracy coincide; "
                          "in_region: unseen labelled pixels of the training blocks; held_out: the held-out blocks. The _average fields are the "
                          "mean of the class accuracies, which is what compares with the training pixels",
            "kernel_machines": "a kernel machine enters as the N-column feature matrix whose Gram matrix is its kernel, so its "
                               "read-out has as many parameters as training pixels",
            "trace": "every feature matrix is scaled to a Gram matrix of trace N before the diagnostics",
            "seconds": "wall-clock seconds on one machine, measured while other draws ran beside it. A quantum model's classical seconds are its "
                       "total minus the simulated circuit work (and minus simulated annealing for the QUBO formulations); quantum execution time "
                       "is not estimated. The QUBO SVM ensemble and QBoost fit their exact-solver control inside their own fit, and that time "
                       "stays in their classical part",
            "second_pass": "the four controls " + ", ".join(EXTRA) + " were run after the others, on a less loaded machine, so their seconds "
                           "are low next to the other models'",
            "simulation": "Exact state-vector simulation without noise or shot sampling; QUBOs solved by simulated annealing.",
            "processes": payload["processes"],
        },
        "models": {key: dict(details[key], label=labels[key], kind=MODELS[key]["kind"], evidence_type=MODELS[key]["evidence_type"],
                             inputs=MODELS[key]["inputs"], group=MODELS[key]["group"], comparators=list(MODELS[key]["comparators"]),
                             qubits=MODELS[key]["qubits"]) for key in ORDER},
        "runs": runs, "embedded_control_held_out": embedded, "criteria": criteria, "geometry": geometry,
        "fisher": fisher(scene, Features(scene, train), scene.cube[train]),
        "quality_comparisons": comparisons(scene, title, runs, labels),
        "first_pass_comparisons": {
            "note": "The comparison as first run, with the SVM on all bands as the only comparator; superseded by quality_comparisons.",
            "held_out": comparisons(scene, title, runs, labels, FIRST_PASS)},
        "frontiers": frontiers(scene, title, runs, labels),
    }
    # Do the checker's training-only diagnostics order the models as their accuracy on unseen pixels does?
    top = sizes[-1]
    with_criteria = [key for key in criteria if criteria[key][top]]
    mean = lambda key, field: float(np.mean([c[field] for c in criteria[key][top]]))
    scores = {"in_region": [float(np.mean(runs[key][top]["in_region"])) for key in with_criteria],
              "held_out": [float(np.mean(runs[key][top]["held_out"])) for key in with_criteria]}
    result["diagnostic_rank_correlation"] = {
        "models": with_criteria, "training_pixels_per_class": int(top),
        **{field: {where: A.rank_correlation([mean(key, field) for key in with_criteria], values) for where, values in scores.items()}
           for field in ("kernel_target_alignment", "effective_dimension", "normalized_effective_dimension", "effective_degrees_of_freedom",
                         "model_complexity_share")},
        "cumulative_power_top_10": {where: A.rank_correlation([float(np.mean([c["cumulative_power_top"]["10"] for c in criteria[key][top]]))
                                                               for key in with_criteria], values) for where, values in scores.items()},
    }
    result["runtime_seconds"] = round(payload["seconds"], 1)
    return result


def main():
    global SEEDS
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="indian_pines", choices=["indian_pines", "pavia_u", "salinas"])
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="training draws (fewer only for a trial run; the contract declares ten)")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--out", default="", help="suffix of the result file, for a trial run")
    parser.add_argument("--draws", type=int, nargs="+", help="run only these draws and save them as a part, so that draws can run in parallel")
    parser.add_argument("--parts", default="", help="folder of the parts written with --draws")
    parser.add_argument("--merge", action="store_true", help="combine the parts of all draws into the result file")
    parser.add_argument("--models", nargs="+", choices=ORDER, help="with --draws: run only these models, saved as a part of their own")
    args = parser.parse_args()
    SEEDS = tuple(range(args.seeds))
    start = time.time()
    log = lambda text: print(f"{args.scene}  {text}   ({round(time.time() - start)} s)", flush=True)
    A.checker()
    scene = load_scene(args.scene)
    if args.merge:
        payload = A.merge_parts(A.load_parts(args.parts, args.scene), SEEDS)
        missing = [key for key in ORDER if key not in payload["per_draw"]["runs"]]
        if missing:  # models that were run as parts of their own
            extra = A.merge_parts(A.load_parts(args.parts, args.scene + "_models"), SEEDS)
            payload["per_draw"]["runs"].update(extra["per_draw"]["runs"])
            payload["static"]["labels"].update(extra["static"]["labels"])
            payload["static"]["details"].update(extra["static"]["details"])
            payload["seconds"] += extra["seconds"]
    else:
        draws = args.draws or list(SEEDS)
        part = dict(collect(scene, draws, args.sizes, log, tuple(args.models or ORDER)), seconds=time.time() - start)
        diagnostic = [seed for seed in draws if seed < DIAGNOSTIC_SEEDS]
        if args.draws:
            name = args.scene + ("_models" if args.models else "")
            log(f"wrote {A.save_part(args.parts, name, draws, diagnostic, part)}")
            return
        payload = A.merge_parts([dict(part, draws=draws, diagnostic_draws=diagnostic)], SEEDS)
    path = RESULTS / f"{args.scene}_advantage{args.out}.json"
    save_json(path, A.rounded(finish(scene, payload)))
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
