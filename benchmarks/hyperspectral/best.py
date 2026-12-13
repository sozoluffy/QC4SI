"""Push for the best result, guided by theory, and compare with published numbers.

    python benchmarks/hyperspectral/best.py --scene pavia_u [--only accuracy|theory|low_data]

The results go to ``<scene>_best.json``; ``figures.py`` draws them.

Three parts.

accuracy   Every model on three feature sets (spectra; illumination-normalized
           spectra; spatial-spectral features) under two protocols: the
           random-pixel split the literature uses, and held-out blocks.
theory     What theory predicts before any test label is seen: kernel-target
           alignment, the model complexity and geometric difference of Huang
           et al. (2021), and a small demonstration on labels engineered so that
           a quantum kernel provably separates from a classical one.
low_data   Learning curves from 5 to 100 training pixels per class, where
           generalization bounds favour models with few parameters.
"""
from __future__ import annotations

import argparse
import json
import types
import warnings

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.ndimage import uniform_filter
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS, Features, Scene, save_json, score
import methods as M
from qc4eo import qsim

warnings.filterwarnings("ignore")

# Published accuracies, for reference. Source: Roy et al., "HybridSN", arXiv:1902.06701v3,
# Tables II (30% random training pixels) and V (10%), read from the arXiv HTML rendering.
PUBLISHED = {
    "source": "Roy et al. 2020, HybridSN, arXiv:1902.06701v3, Tables II and V",
    "pavia_u": {"SVM, 30% training": 94.34, "2D-CNN, 10% training": 96.63, "3D-CNN, 10% training": 96.34,
                "SSRN, 10% training": 99.62, "HybridSN, 10% training": 99.72},
    "indian_pines": {"SVM, 30% training": 85.30, "2D-CNN, 10% training": 80.27, "3D-CNN, 10% training": 82.62,
                     "SSRN, 10% training": 98.45, "HybridSN, 10% training": 98.39},
}
VARIANTS = {"spectral": "Spectra", "normalized": "Unit-norm spectra", "spatial": "Spatial-spectral"}
MODELS = {
    "svm": ("SVM (RBF), all features", "classical", lambda: M.SvmAllBands()),
    "tt": ("Tensor-train MLP (rank 4)", "inspired", lambda: M.TtMlp(4)),
    "rbf8": ("SVM (RBF), 8 PCA features", "classical", lambda: M.SvmReduced()),
    "product": ("Quantum kernel, no entanglement", "gate", lambda: M.QuantumKernelSvm(False)),
    "zz": ("Quantum kernel, ZZ feature map", "gate", lambda: M.QuantumKernelSvm(True)),
}


# ----------------------------------------------------------------------------
# Feature sets
# ----------------------------------------------------------------------------
def feature_matrix(scene, variant, train, region_aware):
    """Per-pixel features for the whole scene, fitted on the training pixels only."""
    if variant == "spectral":
        return scene.cube
    if variant == "normalized":
        # Dividing each spectrum by its norm removes overall brightness, the main effect of
        # illumination and shading, and keeps spectral shape (the spectral-angle idea).
        return scene.cube / np.linalg.norm(scene.cube, axis=1, keepdims=True)
    scaler = StandardScaler().fit(scene.cube[train])
    pca = PCA(15, random_state=0).fit(scaler.transform(scene.cube[train]))
    components = pca.transform(scaler.transform(scene.cube)).reshape(scene.height, scene.width, -1)
    region = scene.image(scene.train_region)
    # With held-out blocks, a window never mixes pixels from the training and the held-out side.
    masks = [region, ~region] if region_aware else [np.ones_like(region)]
    parts = [components]
    for window in (5, 9):
        mean = np.zeros_like(components)
        for mask in masks:
            total = uniform_filter(components * mask[..., None], size=(window, window, 1), mode="constant")
            weight = uniform_filter(mask.astype(float), size=window, mode="constant")[..., None]
            mean += np.where(mask[..., None], total / np.maximum(weight, 1e-9), 0.0)
        parts.append(mean)
    return np.concatenate(parts, -1).reshape(scene.height * scene.width, -1).astype(np.float32)


def features_for(matrix, train):
    return Features(types.SimpleNamespace(cube=matrix), train, components=8)


def random_split(scene, fraction, seed):
    """Stratified random pixels: the protocol behind most published hyperspectral accuracies."""
    rng = np.random.default_rng(seed)
    train = []
    for c in range(1, scene.num_classes + 1):
        members = np.flatnonzero(scene.labels == c)
        train.append(rng.choice(members, max(5, round(fraction * len(members))), replace=False))
    train = np.sort(np.concatenate(train))
    return train, np.setdiff1d(np.flatnonzero(scene.labels > 0), train)


# ----------------------------------------------------------------------------
# Part 1: accuracy under both protocols
# ----------------------------------------------------------------------------
def accuracy(name, seeds):
    blocks, everything = Scene(name), Scene(name, min_pixels=0)
    out = {"published": PUBLISHED[name], "published_source": PUBLISHED["source"], "variants": VARIANTS,
           "models": {k: v[0] for k, v in MODELS.items()}}
    table = {"blocks": {}, "random_10": {}}
    for protocol, scene, runs in (("blocks", blocks, seeds), ("random_10", everything, max(1, seeds - 1))):
        for seed in range(runs):
            if protocol == "blocks":
                train, test = scene.sample_training(100, seed), scene.test_index
            else:
                train, test = random_split(scene, 0.10, seed)
            for variant in VARIANTS:
                matrix = feature_matrix(scene, variant, train, region_aware=protocol == "blocks")
                feats = features_for(matrix, train)
                for key, (label, family, build) in MODELS.items():
                    method = build()
                    method.fit(feats, matrix[train], scene.labels[train], seed)
                    result = score(scene.labels[test], method.predict(feats, matrix[test]), scene.num_classes)
                    table[protocol].setdefault(variant, {}).setdefault(key, []).append(result["overall_accuracy"])
                    print(f"{protocol:9s} seed {seed} {variant:10s} {label:34s} {result['overall_accuracy']:5.1f}", flush=True)
    # Calibration against the one published SVM row: 30% random training pixels, raw spectra.
    calibration = []
    for seed in range(2):
        train, test = random_split(everything, 0.30, seed)
        feats = features_for(everything.cube, train)
        method = M.SvmAllBands()
        method.fit(feats, everything.cube[train], everything.labels[train], seed)
        calibration.append(score(everything.labels[test], method.predict(feats, everything.cube[test]), everything.num_classes)["overall_accuracy"])
    out["svm_30_percent_random"] = {"mean": float(np.mean(calibration)), "std": float(np.std(calibration)),
                                    "published": PUBLISHED[name]["SVM, 30% training"]}
    out["overall_accuracy"] = {p: {v: {k: {"mean": float(np.mean(a)), "std": float(np.std(a))} for k, a in models.items()}
                                   for v, models in variants.items()} for p, variants in table.items()}
    out["classes"] = {"blocks": blocks.num_classes, "random_10": everything.num_classes}

    return out


# ----------------------------------------------------------------------------
# Part 2: theory
# ----------------------------------------------------------------------------
def centred_alignment(kernel, labels):
    """Kernel-target alignment (Cristianini et al.) with the kernel centred, against the one-hot label kernel."""
    target = (labels[:, None] == labels[None, :]).astype(float)
    centre = np.eye(len(kernel)) - 1.0 / len(kernel)
    a, b = centre @ kernel @ centre, centre @ target @ centre
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def normalized(kernel):
    return kernel * len(kernel) / np.trace(kernel)


def matrix_sqrt(kernel):
    values, vectors = eigh(kernel)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


def geometric_difference(classical, quantum, ridge=1e-2):
    """g(K_C || K_Q) of Huang et al. and the direction along which the two kernels differ most."""
    root = matrix_sqrt(normalized(quantum))
    middle = root @ np.linalg.inv(normalized(classical) + ridge * np.eye(len(classical))) @ root
    values, vectors = eigh((middle + middle.T) / 2)
    return float(np.sqrt(values[-1])), root @ vectors[:, -1]


def kernel_accuracy(kernel, y, splits=5):
    """Test accuracy of a precomputed-kernel SVM over random 2:1 splits, C chosen on the training part."""
    scores = []
    for seed in range(splits):
        order = np.random.default_rng(seed).permutation(len(y))
        train, test = order[: 2 * len(y) // 3], order[2 * len(y) // 3:]
        search = GridSearchCV(SVC(kernel="precomputed"), {"C": [0.1, 1, 10, 100, 1000]}, cv=3)
        search.fit(kernel[np.ix_(train, train)], y[train])
        scores.append(100.0 * search.score(kernel[np.ix_(test, train)], y[test]))
    return float(np.mean(scores)), float(np.std(scores))


def theory(name, seeds):
    scene = Scene(name)
    train = scene.sample_training(100, 0)
    y = scene.labels[train]
    unseen = np.setdiff1d(scene.train_pool, train)
    rows = []
    kernels_by_variant = {}
    for variant in ("spectral", "spatial"):
        matrix = feature_matrix(scene, variant, train, region_aware=True)
        feats = features_for(matrix, train)
        angles = feats.angles(matrix[train])
        fitted = {}
        for key in ("rbf8", "product", "zz"):
            method = MODELS[key][2]()
            method.fit(feats, matrix[train], y, 0)
            if key == "rbf8":
                gamma = method.model._gamma
                kernel = rbf_kernel(angles, gamma=gamma)
            else:
                kernel = qsim.fidelity_kernel(method.train_states, method.train_states).double().numpy()
            fitted[key] = kernel
            held = score(scene.labels[scene.test_index], method.predict(feats, matrix[scene.test_index]), scene.num_classes)["overall_accuracy"]
            near = score(scene.labels[unseen], method.predict(feats, matrix[unseen]), scene.num_classes)["overall_accuracy"]
            rows.append({"variant": variant, "kernel": key, "label": MODELS[key][0], "alignment": centred_alignment(kernel, y),
                         "held_out_accuracy": held, "in_region_accuracy": near})
        for key in ("product", "zz"):
            g, _ = geometric_difference(fitted["rbf8"], fitted[key])
            next(r for r in rows if r["variant"] == variant and r["kernel"] == key)["geometric_difference_vs_rbf"] = g
        kernels_by_variant[variant] = (fitted, angles)

    # Engineered labels (Huang et al., Sec. "dataset engineering"): keep the real pixels, replace the labels by the
    # direction along which the unscaled ZZ kernel and the RBF kernel differ most. Theory then guarantees a gap.
    fitted, angles = kernels_by_variant["spectral"]
    subset = np.random.default_rng(0).choice(len(angles), 600, replace=False)
    x = torch.from_numpy(angles[subset])
    quantum = qsim.fidelity_kernel(*(qsim.zz_feature_map(x, 2, True),) * 2).double().numpy()
    classical = fitted["rbf8"][np.ix_(subset, subset)]
    engineered = {}
    for favoured, (a, b) in (("quantum", (classical, quantum)), ("classical", (quantum, classical))):
        g, direction = geometric_difference(a, b)
        labels = (direction > np.median(direction)).astype(int)
        q_mean, q_std = kernel_accuracy(quantum, labels)
        c_mean, c_std = kernel_accuracy(classical, labels)
        engineered[favoured] = {"geometric_difference": g, "sqrt_n": float(np.sqrt(len(subset))),
                                "quantum_kernel_accuracy": {"mean": q_mean, "std": q_std},
                                "classical_kernel_accuracy": {"mean": c_mean, "std": c_std}}
    real = {"quantum_kernel_accuracy": dict(zip(("mean", "std"), kernel_accuracy(quantum, y[subset]))),
            "classical_kernel_accuracy": dict(zip(("mean", "std"), kernel_accuracy(classical, y[subset])))}

    from scipy.stats import spearmanr
    rank = spearmanr([r["alignment"] for r in rows], [r["in_region_accuracy"] for r in rows]).statistic
    return {"papers": ["Cristianini et al. 2001, On kernel-target alignment", "Huang et al. 2021, Power of data in quantum machine learning"],
            "kernels": rows, "alignment_accuracy_rank_correlation": float(rank), "sqrt_training_size": float(np.sqrt(len(y))), "engineered_labels": engineered, "real_labels_same_600_pixels": real,
            "note": "Kernels are normalized to trace N and regularized with ridge 0.01 before inversion."}


# ----------------------------------------------------------------------------
# Part 3: few labels
# ----------------------------------------------------------------------------
def low_data(name, seeds):
    scene = Scene(name)
    sizes = [5, 10, 20, 50, 100]
    models = {
        "SVM (RBF), all bands": lambda: M.SvmAllBands(),
        "Dense MLP, 64 hidden units": lambda: M.TtMlp(None, 64),
        "Tensor-train MLP, rank 1": lambda: M.TtMlp(1),
        "Quantum kernel, no entanglement": lambda: M.QuantumKernelSvm(False),
        "Circuit classifier": lambda: M.CircuitClassifier(),
    }
    held = {m: [] for m in models}
    gap = {m: [] for m in models}
    parameters = {}
    for seed in range(seeds):
        rows_held, rows_gap = {m: [] for m in models}, {m: [] for m in models}
        for size in sizes:
            train = scene.sample_training(size, seed)
            feats = Features(scene, train)
            unseen = np.setdiff1d(scene.train_pool, train)
            y = scene.labels
            for label, build in models.items():
                if label == "Circuit classifier" and size > 50:
                    rows_held[label].append(np.nan)
                    rows_gap[label].append(np.nan)
                    continue
                method = build()
                method.fit(feats, scene.cube[train], y[train], seed)
                on = lambda index: score(y[index], method.predict(feats, scene.cube[index]), scene.num_classes)["overall_accuracy"]
                rows_held[label].append(on(scene.test_index))
                rows_gap[label].append(on(train) - on(unseen))
                parameters[label] = method.extra.get("parameters")
            print(f"seed {seed} size {size} done", flush=True)
        for label in models:
            held[label].append(rows_held[label])
            gap[label].append(rows_gap[label])

    def mean(source, function=np.nanmean):
        return {m: [None if np.isnan(v) else round(float(v), 2) for v in function(source[m], 0)] for m in models}

    return {"papers": ["Caro et al. 2022, Generalization in quantum machine learning from few training data"],
            "pixels_per_class": sizes, "held_out_accuracy": mean(held), "generalization_gap": mean(gap),
            "held_out_accuracy_std": mean(held, np.nanstd), "generalization_gap_std": mean(gap, np.nanstd), "parameters": parameters}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="pavia_u", choices=["pavia_u", "indian_pines"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--only", choices=["accuracy", "theory", "low_data"])
    args = parser.parse_args()
    path = RESULTS / f"{args.scene}_best.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for part, function in (("theory", theory), ("accuracy", accuracy), ("low_data", low_data)):
        if args.only in (None, part):
            results[part] = function(args.scene, args.seeds)
            save_json(path, results)
            print("done", part, flush=True)


if __name__ == "__main__":
    main()
