"""How far feature engineering takes classical and quantum models on a hyperspectral scene.

    python benchmarks/hyperspectral/features_study.py --scene pavia_u

Five levers, each applied to the same models under the literature's protocol
(10% random training pixels) and under held-out blocks:

1. Multi-scale spatial context: window means and standard deviations up to 27 x 27 pixels.
2. Morphological profiles: openings and closings of the leading principal components.
3. Supervised reduction to eight inputs (linear discriminant analysis instead of PCA),
   so that an eight-qubit model receives the eight most class-separating directions.
4. Spatial smoothing of the class scores before the decision.
5. For held-out blocks only: aligning the feature statistics of the unseen region to
   those of the training region (CORAL), which uses no labels from the unseen region.

One lever is specific to the quantum kernel: its input scales are trained by maximizing
kernel-target alignment (Miroszewski et al. 2023).

The accuracies go to ``<scene>_features.json`` and the predictions of four key configurations
for training draw 0 to ``<scene>_features_maps.npz`` (held-out blocks) and
``<scene>_random_maps.npz`` (random 10% split); ``figures.py`` draws them.
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from best import PUBLISHED, random_split
from common import RESULTS, Scene, save_json, score
import methods as M
from qc4eo import qsim

warnings.filterwarnings("ignore")

FEATURE_SETS = {
    "spectra": "Spectra",
    "context": "+ context,\n5 and 9 px",
    "multiscale": "+ mean and std,\n5 to 27 px",
    "morphology": "+ morphological\nprofiles",
}
MODELS = {
    "svm": "SVM (RBF), all features",
    "tt": "Tensor-train MLP (rank 4), all features",
    "rbf_pca": "SVM (RBF), 8 inputs by PCA",
    "zz_pca": "Quantum kernel (ZZ), 8 inputs by PCA",
    "rbf_lda": "SVM (RBF), 8 inputs by discriminant analysis",
    "zz_lda": "Quantum kernel (ZZ), 8 inputs by discriminant analysis",
    "zz_aligned": "Quantum kernel (ZZ), alignment-trained scales",
}
EIGHT_INPUT_SETS = ("spectra", "morphology")  # the two ends of the ladder, to keep the run short


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def _per_region(function, values, masks):
    """Apply a filter separately inside each region, so no window mixes the two sides of a block boundary."""
    out = np.zeros_like(values)
    for mask in masks:
        out += np.where(mask[..., None], function(values, mask), 0.0)
    return out


def _mean(values, mask, window):
    total = uniform_filter(values * mask[..., None], size=(window, window, 1), mode="constant")
    weight = uniform_filter(mask.astype(np.float32), size=window, mode="constant")[..., None]
    return total / np.maximum(weight, 1e-9)


def _opening(values, mask, size, closing=False):
    """Grey opening (or closing) that ignores pixels outside the region."""
    first, second = (maximum_filter, minimum_filter) if closing else (minimum_filter, maximum_filter)
    fill = -np.inf if closing else np.inf
    step = first(np.where(mask[..., None], values, fill), size=(size, size, 1), mode="nearest")
    return second(np.where(mask[..., None], step, -fill), size=(size, size, 1), mode="nearest")


def build_features(scene, kind, train, region_aware, region_masks=None):
    """Per-pixel feature matrix for the whole scene; everything is fitted on the training pixels."""
    if kind == "spectra":
        return scene.cube
    scaler = StandardScaler().fit(scene.cube[train])
    pca = PCA(15, random_state=0).fit(scaler.transform(scene.cube[train]))
    pcs = pca.transform(scaler.transform(scene.cube)).reshape(scene.height, scene.width, -1).astype(np.float32)
    region = scene.image(scene.train_region)
    masks = region_masks if region_masks is not None else ([region, ~region] if region_aware else [np.ones_like(region)])
    parts = [pcs]
    windows = (5, 9) if kind == "context" else (5, 9, 15, 21, 27)
    for window in windows:
        mean = _per_region(lambda v, m: _mean(v, m, window), pcs, masks)
        parts.append(mean)
        if kind != "context":
            square = _per_region(lambda v, m: _mean(v, m, window), pcs**2, masks)
            parts.append(np.sqrt(np.clip(square - mean**2, 0, None)))
    if kind == "morphology":
        lead = pcs[..., :4]
        for size in (3, 7, 11, 15):
            parts.append(_per_region(lambda v, m: _opening(v, m, size), lead, masks))
            parts.append(_per_region(lambda v, m: _opening(v, m, size, closing=True), lead, masks))
    return np.concatenate(parts, -1).reshape(scene.height * scene.width, -1).astype(np.float32)


def coral(matrix, source):
    """CORrelation ALignment (Sun et al. 2016): give the other region the mean and covariance of the training region."""
    def power(cov, exponent):
        values, vectors = eigh(cov)
        return (vectors * np.clip(values, 1e-6, None) ** exponent) @ vectors.T

    src, tgt = matrix[source].astype(np.float64), matrix[~source].astype(np.float64)
    ridge = 1e-3 * np.eye(matrix.shape[1])
    transform = power(np.cov(tgt, rowvar=False) + ridge, -0.5) @ power(np.cov(src, rowvar=False) + ridge, 0.5)
    out = matrix.astype(np.float32).copy()
    out[~source] = ((tgt - tgt.mean(0)) @ transform + src.mean(0)).astype(np.float32)
    return out


class Reduced:
    """Standardized features, and eight inputs in [0, pi] obtained by PCA or by discriminant analysis."""

    def __init__(self, matrix, train, labels, reduction):
        self.scaler = StandardScaler().fit(matrix[train])
        z = self.scaler.transform(matrix[train])
        if reduction == "lda":
            classes = len(np.unique(labels[train]))
            self.reducer = LinearDiscriminantAnalysis(n_components=min(8, classes - 1), solver="eigen", shrinkage="auto").fit(z, labels[train])
        else:
            self.reducer = PCA(8, random_state=0).fit(z)
        reduced = self.reducer.transform(z)
        self.low, self.high = np.percentile(reduced, 1, axis=0), np.percentile(reduced, 99, axis=0)

    def spectra(self, matrix):
        return self.scaler.transform(matrix).astype(np.float32)

    def angles(self, matrix, components=None):
        reduced = self.reducer.transform(self.scaler.transform(matrix))
        return (np.clip((reduced - self.low) / (self.high - self.low), 0, 1) * np.pi).astype(np.float32)


# ----------------------------------------------------------------------------
# A quantum kernel whose input scales are trained on kernel-target alignment
# ----------------------------------------------------------------------------
class AlignedKernelSvm(M.QuantumKernelSvm):
    def __init__(self):
        super().__init__(True)
        self.key, self.label = "quantum_kernel_zz_aligned", "Quantum kernel SVM, ZZ feature map, alignment-trained scales"

    def fit(self, feats, cube, y, seed):
        super().fit(feats, cube, y, seed)  # start from the cross-validated common scale
        angles = torch.from_numpy(feats.angles(cube))
        subset = np.random.default_rng(seed).permutation(len(y))[:800]
        x, labels = angles[subset], torch.from_numpy(y[subset])
        target = (labels[:, None] == labels[None, :]).double()
        centre = torch.eye(len(x), dtype=torch.float64) - 1.0 / len(x)
        target = centre @ target @ centre
        scale = torch.full((angles.shape[1],), float(self.scale), requires_grad=True)
        optimizer = torch.optim.Adam([scale], lr=0.02)
        for _ in range(60):
            optimizer.zero_grad()
            states = qsim.zz_feature_map(x * scale, 2, True)
            kernel = centre @ qsim.fidelity_kernel(states, states).double() @ centre
            alignment = (kernel * target).sum() / torch.sqrt((kernel * kernel).sum() * (target * target).sum())
            (-alignment).backward()
            optimizer.step()
        self.scale = scale.detach()
        self.train_states = self.states(feats.angles(cube), self.scale)
        kernel = qsim.fidelity_kernel(self.train_states, self.train_states).double().numpy()
        best = max((cross_val_score(SVC(kernel="precomputed", C=C), kernel, y, cv=3).mean(), C) for C in (1, 10, 100, 1000))
        self.model = SVC(kernel="precomputed", C=best[1]).fit(kernel, y)
        self.extra = {"input_scales": [round(float(s), 3) for s in self.scale], "alignment": float(alignment), "C": best[1]}


def build(model):
    return {"svm": M.SvmAllBands, "tt": lambda: M.TtMlp(4), "rbf_pca": M.SvmReduced, "rbf_lda": M.SvmReduced,
            "zz_pca": lambda: M.QuantumKernelSvm(True), "zz_lda": lambda: M.QuantumKernelSvm(True), "zz_aligned": AlignedKernelSvm}[model]()


def class_scores(method, feats, matrix):
    """Per-class decision scores for every pixel, for the models that have them."""
    if isinstance(method, M.SvmAllBands):
        return method.model.decision_function(feats.spectra(matrix))
    if isinstance(method, M.SvmReduced):
        return method.model.decision_function(feats.angles(matrix))
    out = []
    for chunk in np.array_split(feats.angles(matrix), max(1, len(matrix) // 4096)):
        kernel = qsim.fidelity_kernel(method.states(chunk, method.scale), method.train_states)
        out.append(method.model.decision_function(kernel.double().numpy()))
    return np.concatenate(out)


def smoothed(scene, values, window=7):
    image = uniform_filter(values.reshape(scene.height, scene.width, -1), size=(window, window, 1), mode="nearest")
    return image.reshape(len(values), -1).argmax(1) + 1


# ----------------------------------------------------------------------------
# The study
# ----------------------------------------------------------------------------
def study(name, seeds):
    scenes = {"blocks": Scene(name), "random_10": Scene(name, min_pixels=0)}
    ladder = {p: {} for p in scenes}
    extras = {p: {} for p in scenes}

    def add(store, key, value):
        store.setdefault(key, []).append(value)

    for protocol, scene in scenes.items():
        for seed in range(seeds if protocol == "blocks" else max(1, seeds - 1)):
            train, test = (scene.sample_training(100, seed), scene.test_index) if protocol == "blocks" else random_split(scene, 0.10, seed)
            y = scene.labels
            for kind in FEATURE_SETS:
                matrix = build_features(scene, kind, train, region_aware=protocol == "blocks")
                models = list(MODELS) if kind in EIGHT_INPUT_SETS else ["svm", "tt"]
                fitted = {}
                for model in models:
                    feats = Reduced(matrix, train, y, "lda" if model.endswith(("lda", "aligned")) else "pca")
                    method = build(model)
                    method.fit(feats, matrix[train], y[train], seed)
                    result = score(y[test], method.predict(feats, matrix[test]), scene.num_classes)["overall_accuracy"]
                    add(ladder[protocol], f"{kind}/{model}", result)
                    fitted[model] = (method, feats)
                    print(f"{protocol:9s} seed {seed} {kind:10s} {MODELS[model]:52s} {result:5.1f}", flush=True)
                if kind != "morphology":
                    continue
                # Lever 4: smooth the class scores over a 7 x 7 window before deciding.
                for model in ("svm", "rbf_lda", "zz_lda"):
                    method, feats = fitted[model]
                    values = class_scores(method, feats, matrix)
                    prediction = smoothed(scene, values)
                    add(extras[protocol], f"smoothing/{model}", score(y[test], prediction[test], scene.num_classes)["overall_accuracy"])
                if protocol != "blocks":
                    continue
                # Lever 5: align the unseen region's feature statistics to the training region's.
                aligned = coral(matrix, scene.train_region)
                for model in ("svm", "rbf_lda", "zz_lda"):
                    feats = Reduced(aligned, train, y, "lda" if model.endswith("lda") else "pca")
                    method = build(model)
                    method.fit(feats, aligned[train], y[train], seed)
                    add(extras[protocol], f"coral/{model}", score(y[test], method.predict(feats, aligned[test]), scene.num_classes)["overall_accuracy"])
                    values = class_scores(method, feats, aligned)
                    prediction = smoothed(scene, values)
                    add(extras[protocol], f"coral+smoothing/{model}", score(y[test], prediction[test], scene.num_classes)["overall_accuracy"])

    summary = lambda store: {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in store.items()}
    out = {"feature_sets": FEATURE_SETS, "models": MODELS, "published": PUBLISHED[name], "published_source": PUBLISHED["source"],
           "classes": {p: s.num_classes for p, s in scenes.items()},
           "ladder": {p: summary(ladder[p]) for p in scenes}, "levers": {p: summary(extras[p]) for p in scenes}}
    return out


def key_maps(name):
    """Held-out blocks, training draw 0: predictions of four key configurations on every labelled pixel."""
    scene = Scene(name)
    train, y = scene.sample_training(100, 0), scene.labels
    labelled = np.flatnonzero(y > 0)
    spectra, engineered = scene.cube, build_features(scene, "morphology", train, region_aware=True)
    cases = {"svm_spectra": ("svm", spectra), "svm_all": ("svm", engineered),
             "rbf_lda_coral": ("rbf_lda", coral(engineered, scene.train_region)), "zz_aligned": ("zz_aligned", engineered)}
    maps = {}
    for tag, (model, matrix) in cases.items():
        feats = Reduced(matrix, train, y, "lda" if model.endswith(("lda", "aligned")) else "pca")
        method = build(model)
        method.fit(feats, matrix[train], y[train], 0)
        full = np.zeros(len(y), dtype=np.uint8)
        full[labelled] = np.concatenate([method.predict(feats, matrix[chunk]) for chunk in np.array_split(labelled, max(1, len(labelled) // 4096))])
        maps[tag] = full
        print(f"map {tag:14s} held-out {score(y[scene.test_index], full[scene.test_index], scene.num_classes)['overall_accuracy']:5.1f}", flush=True)
    np.savez_compressed(RESULTS / f"{name}_features_maps.npz", **maps)


def random_maps(name):
    """Random 10% training pixels, split 0: predictions of four configurations on every labelled pixel.

    This is the protocol of the published HybridSN numbers. The four configurations are fixed in
    advance, as on the standard sets: the SVM on spectra, the SVM on all engineered features, and
    the eight-input RBF and quantum kernels on all engineered features.
    """
    scene = Scene(name, min_pixels=0)
    train, test = random_split(scene, 0.10, 0)
    y = scene.labels
    labelled = np.flatnonzero(y > 0)
    spectra, engineered = scene.cube, build_features(scene, "morphology", train, region_aware=False)
    cases = {"svm_spectra": ("svm", spectra), "svm_all": ("svm", engineered), "rbf8_all": ("rbf_pca", engineered), "zz8_all": ("zz_pca", engineered)}
    maps = {}
    for tag, (model, matrix) in cases.items():
        feats = Reduced(matrix, train, y, "pca")
        method = build(model)
        method.fit(feats, matrix[train], y[train], 0)
        full = np.zeros(len(y), dtype=np.uint8)
        full[labelled] = np.concatenate([method.predict(feats, matrix[chunk]) for chunk in np.array_split(labelled, max(1, len(labelled) // 4096))])
        maps[tag] = full
        print(f"random map {tag:12s} test {score(y[test], full[test], scene.num_classes)['overall_accuracy']:5.1f}", flush=True)
    np.savez_compressed(RESULTS / f"{name}_random_maps.npz", train=train, test=test, **maps)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="pavia_u", choices=["pavia_u", "indian_pines"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--maps-only", action="store_true", help="only save the predictions of the key configurations")
    parser.add_argument("--random-maps-only", action="store_true", help="only save the predictions under the random 10% split")
    args = parser.parse_args()
    if args.random_maps_only:
        random_maps(args.scene)
        return
    if not args.maps_only:
        save_json(RESULTS / f"{args.scene}_features.json", study(args.scene, args.seeds))
    key_maps(args.scene)
    random_maps(args.scene)
    print("done", flush=True)


if __name__ == "__main__":
    main()
