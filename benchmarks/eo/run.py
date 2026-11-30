"""Train every method on EuroSAT and test it on a Sentinel-2 scene of Berlin that is in no training set.

    python benchmarks/eo/get_data.py
    python benchmarks/eo/run.py
    python benchmarks/eo/run.py --task three

Each method is scored on the EuroSAT test split (20% of the patches, held out at random,
as in the literature) and then applied to 3,969 overlapping 640 m patches of a 2026
Sentinel-2 image of western Berlin. There the result is shown as a map and compared, on
patches that ESA WorldCover assigns almost entirely to one land-cover group, with that
independent product.

``--task three`` asks a narrower question with the same split and the same models: industrial,
residential, or anything else. The other eight classes are merged into "rest", the boosting
ensembles of ``hyperspectral/methods.py`` are added, and results go to ``eurosat_three.json``
and ``berlin_three_maps.npz``. "Rest" is 80% of the patches, and on the unbalanced training
split the CNNs trained from scratch predicted it for nearly every patch, so every model is
trained on a class-balanced draw: all industrial and residential training patches, and as many
"rest" patches taken evenly from its eight classes. The test split is left as it is. WorldCover has one built-up class, so on the Berlin scene only
"built-up or not" can be scored; the split into industrial and residential is shown as a map.

The figures are drawn from the saved files by ``figures_eo.py``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from torch import nn

import common as C
import methods as H  # hyperspectral/methods.py: model code shared with the hyperspectral track
from qc4eo import anneal, circuits, qsim

warnings.filterwarnings("ignore")
torch.set_num_threads(4)


class Inputs:
    """What a method may use: backbone features (standardized) and the image patches."""

    def __init__(self, features, images):
        self.features, self.images = features.astype(np.float32), images


class Head:
    key = label = family = ""
    papers: tuple = ()
    note = ""

    def __init__(self):
        self.extra = {}

    def fit(self, x: Inputs, y, seed):
        raise NotImplementedError

    def predict(self, x: Inputs):
        raise NotImplementedError


def fit_torch(model, x, y, epochs, lr, batch=256, seed=0):
    return H.train_network(model, x, y, epochs=epochs, lr=lr, batch=batch, seed=seed)


def predict_torch(model, x, batch=1024):
    return H.predict_network(model, x, batch=batch) - 1


# ----------------------------------------------------------------------------
# Classical reference
# ----------------------------------------------------------------------------
class Logistic(Head):
    key, family = "logistic", "classical"
    label = "Logistic regression on backbone features"
    note = "Frozen ImageNet ResNet18, 512 features, linear classifier: the transfer-learning baseline."

    def fit(self, x, y, seed):
        self.model = LogisticRegression(C=1.0, max_iter=3000).fit(x.features, y)

    def predict(self, x):
        return self.model.predict(x.features)


# ----------------------------------------------------------------------------
# Quantum transfer learning (Mari et al. 2020; Otgonbaatar et al. 2023)
# ----------------------------------------------------------------------------
class _Dressed(nn.Module):
    def __init__(self, inputs, qubits, depth, classes, quantum):
        super().__init__()
        self.pre, self.post, self.quantum = nn.Linear(inputs, qubits), nn.Linear(qubits, classes), quantum
        if quantum:
            self.theta = nn.Parameter(0.1 * torch.randn(depth, qubits))
        else:
            self.middle = nn.Sequential(nn.Linear(qubits, qubits), nn.Tanh(), nn.Linear(qubits, qubits), nn.Tanh())

    def forward(self, x):
        squeezed = torch.tanh(self.pre(x))
        if not self.quantum:
            return self.post(self.middle(squeezed))
        state = qsim.hadamard_all(qsim.zero_state(x.shape[0], squeezed.shape[1]))
        state = qsim.apply_all(state, qsim.ry(squeezed * (math.pi / 2)))
        for theta in self.theta:
            state = qsim.entangle(state, "ring")
            state = qsim.apply_all(state, qsim.ry(theta))
        return self.post(qsim.expval_z(state))


class QuantumTransfer(Head):
    family = "gate"
    papers = (
        "Mari et al. 2020, Transfer learning in hybrid classical-quantum neural networks",
        "Otgonbaatar et al. 2023, Quantum transfer learning for real-world, small, and high-dimensional remotely sensed datasets",
    )

    def __init__(self, quantum=True):
        super().__init__()
        self.quantum = quantum
        self.key = "quantum_transfer" if quantum else "transfer_control"
        self.label = "Quantum transfer learning (8 qubits)" if quantum else "Transfer learning, classical bottleneck of 8"
        self.note = ("Frozen backbone, a linear layer to eight qubits, six layers of CNOT ring and trainable rotations, linear read-out."
                     if quantum else "The same network with the circuit replaced by two eight-unit tanh layers.")
        if not quantum:
            self.family, self.papers = "classical", ()

    def fit(self, x, y, seed):
        torch.manual_seed(seed)
        self.model = _Dressed(x.features.shape[1], 8, 6, int(y.max()) + 1, self.quantum)
        fit_torch(self.model, x.features, y, epochs=20, lr=0.01, seed=seed)
        self.extra = {"parameters": H.count_parameters(self.model)}

    def predict(self, x):
        return predict_torch(self.model, x.features)


# ----------------------------------------------------------------------------
# Readout-qubit circuit on 16 bits (Farhi & Neven 2018; Otgonbaatar & Datcu 2022)
# ----------------------------------------------------------------------------
class _Readout(nn.Module):
    def __init__(self, bits, classes):
        super().__init__()
        self.alpha = nn.Parameter(torch.rand(classes, bits) * math.pi)
        self.beta = nn.Parameter(0.3 * torch.randn(classes, bits))
        self.scale = nn.Parameter(torch.full((classes,), 4.0))
        self.bias = nn.Parameter(torch.zeros(classes))

    def forward(self, bits):
        return self.scale * circuits.readout_closed_form(bits, self.alpha, self.beta) + self.bias


class ReadoutCircuit(Head):
    key, family = "readout_circuit", "gate"
    label = "Readout-qubit circuit on 16 bits (17 qubits)"
    papers = (
        "Farhi & Neven 2018, Classification with quantum neural networks on near term processors",
        "Otgonbaatar & Datcu 2022, Classification of remote sensing images with parameterized quantum gates",
    )
    note = ("Each image is reduced to 16 bits (sign of 16 principal components of the backbone features). One 17-qubit "
            "circuit per class with an XX and a ZZ layer; evaluated in closed form, which equals full simulation.")

    def bits(self, x):
        return (self.pca.transform(x.features) > self.median).astype(np.float32)

    def fit(self, x, y, seed):
        torch.manual_seed(seed)
        self.pca = PCA(16, random_state=0).fit(x.features)
        self.median = np.median(self.pca.transform(x.features), 0)
        bits = self.bits(x)
        self.model = _Readout(16, int(y.max()) + 1)
        fit_torch(self.model, bits, y, epochs=40, lr=0.05, seed=seed)
        self.control = LogisticRegression(C=1.0, max_iter=3000).fit(bits, y)
        self.extra = {"parameters": H.count_parameters(self.model), "qubits": 17}

    def predict(self, x):
        return predict_torch(self.model, self.bits(x))

    def predict_control(self, x):
        return self.control.predict(self.bits(x))


# ----------------------------------------------------------------------------
# Quantum layer inside a convolutional network (Sebastianelli et al. 2022)
# ----------------------------------------------------------------------------
class _HybridCnn(nn.Module):
    def __init__(self, mode, classes, mean, std):
        super().__init__()
        self.mode, self.dev = mode, C.device()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 4),
        ).to(self.dev)
        self.theta = nn.Parameter(0.1 * torch.randn(2, 4))
        self.head = nn.Linear(4, classes)
        self.mean, self.std = mean.to(self.dev), std.to(self.dev)

    def forward(self, images):
        x = (images.to(self.dev).float().permute(0, 3, 1, 2) - self.mean) / self.std
        squeezed = torch.tanh(self.conv(x)).cpu()
        if self.mode == "classical":
            return self.head(squeezed)
        state = qsim.hadamard_all(qsim.zero_state(squeezed.shape[0], 4))
        state = qsim.apply_all(state, qsim.ry(squeezed * (math.pi / 2)))
        for theta in self.theta:
            if self.mode == "entangled":
                state = qsim.entangle(state, "ring")
            state = qsim.apply_all(state, qsim.ry(theta))
        return self.head(qsim.expval_z(state))


class HybridCnn(Head):
    seeds = 3  # trained from scratch, so repeated to show the spread
    papers = ("Sebastianelli et al. 2022, On circuit-based hybrid quantum neural networks for remote sensing imagery classification",)

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.key = {"entangled": "hybrid_cnn_entangled", "product": "hybrid_cnn_product", "classical": "cnn_control"}[mode]
        self.label = {"entangled": "CNN with a 4-qubit entangling layer", "product": "CNN with a 4-qubit layer, no entanglement",
                      "classical": "CNN with a classical 4-unit layer"}[mode]
        self.family = "classical" if mode == "classical" else "gate"
        self.note = "A small CNN trained from scratch on the 64 x 64 images; four features pass through the circuit before the classifier."
        if mode == "classical":
            self.papers = ()

    def fit(self, x, y, seed):
        torch.manual_seed(seed)
        pixels = torch.from_numpy(x.images[::20].reshape(-1, 3).astype(np.float32))
        self.model = _HybridCnn(self.mode, int(y.max()) + 1, pixels.mean(0).view(1, 3, 1, 1), pixels.std(0).view(1, 3, 1, 1))
        fit_torch(self.model, torch.from_numpy(x.images), y, epochs=12, lr=2e-3, batch=256, seed=seed)
        self.extra = {"parameters": H.count_parameters(self.model)}

    def predict(self, x):
        return predict_torch(self.model, torch.from_numpy(x.images), batch=512)


# ----------------------------------------------------------------------------
# Quanvolution (Henderson et al. 2020, 2021)
# ----------------------------------------------------------------------------
def two_by_two(images):
    """Grey-level 2 x 2 windows of the image at half resolution: ``(N, 16, 16, 4)`` in [0, 1]."""
    grey = torch.from_numpy(images).float().mean(-1) / 255.0
    grey = torch.nn.functional.avg_pool2d(grey[:, None], 2)[:, 0]
    windows = grey.unfold(1, 2, 2).unfold(2, 2, 2)
    return windows.reshape(len(images), 16, 16, 4)


class Quanvolution(Head):
    papers = (
        "Henderson et al. 2020, Quanvolutional neural networks: Powering image recognition with quantum circuits",
        "Henderson et al. 2021, Methods for accelerating geospatial data processing using quantum computers",
    )

    def __init__(self, quantum=True):
        super().__init__()
        self.quantum = quantum
        self.key = "quanvolution" if quantum else "random_filter_control"
        self.label = "Quanvolution: random 4-qubit filters + CNN" if quantum else "Random classical filters + CNN"
        self.family = "gate" if quantum else "classical"
        self.note = ("A fixed random four-qubit circuit acts on every 2 x 2 window of the grey image; a small CNN is trained on its four output channels."
                     if quantum else "The same pipeline with the circuit replaced by four fixed random 2 x 2 filters and a tanh.")
        if not quantum:
            self.papers = ()

    def filtered(self, images):
        windows = two_by_two(images).reshape(-1, 4)
        if not self.quantum:
            out = torch.tanh(windows @ self.weights)
        else:
            parts = []
            for chunk in windows.split(200_000):
                state = qsim.angle_state(chunk * math.pi)
                for layer in self.angles:
                    state = qsim.apply_all(state, qsim.rx(layer[:, 0]))
                    state = qsim.apply_all(state, qsim.rz(layer[:, 1]))
                    state = qsim.entangle(state, "ring", qsim.CZ)
                parts.append(qsim.expval_z(state))
            out = torch.cat(parts)
        return out.reshape(len(images), 16, 16, 4).permute(0, 3, 1, 2).contiguous()

    def fit(self, x, y, seed):
        generator = torch.Generator().manual_seed(2000 + seed)
        self.angles = 2 * math.pi * torch.rand(2, 4, 2, generator=generator)
        self.weights = torch.randn(4, 4, generator=generator)
        torch.manual_seed(seed)
        self.model = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(), nn.Linear(64, int(y.max()) + 1))
        fit_torch(self.model, self.filtered(x.images), y, epochs=15, lr=1e-3, batch=128, seed=seed)
        self.extra = {"parameters": H.count_parameters(self.model)}

    def predict(self, x):
        return predict_torch(self.model, self.filtered(x.images))


# ----------------------------------------------------------------------------
# Methods shared with the hyperspectral track, applied to eight principal components of the backbone features
# ----------------------------------------------------------------------------
class Borrowed(Head):
    """Wraps a pixel classifier from ``hyperspectral/methods.py`` around backbone features."""

    def __init__(self, build, key, label, family, papers, note, subset=None):
        super().__init__()
        self.build, self.key, self.label, self.family, self.papers, self.note, self.subset = build, key, label, family, papers, note, subset

    def fit(self, x, y, seed):
        index = np.arange(len(y))
        if self.subset:
            rng = np.random.default_rng(seed)
            index = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), self.subset, replace=False) for c in np.unique(y)]))
        self.feats = Reduced(x.features[index])
        self.method = self.build()
        self.method.fit(self.feats, x.features[index], y[index] + 1, seed)
        self.extra = dict(self.method.extra, training_images=len(index))

    def predict(self, x):
        return self.method.predict(self.feats, x.features) - 1

    def __getattr__(self, name):
        # Expose a classical control only when the wrapped method has one.
        if name == "predict_control" and hasattr(self.__dict__.get("method"), "predict_control"):
            return lambda x: self.method.predict_control(self.feats, x.features) - 1
        raise AttributeError(name)


class Reduced:
    """The feature interface the hyperspectral methods expect: standardized inputs and eight PCA angles in [0, pi]."""

    def __init__(self, matrix, components=8):
        self.scaler = StandardScaler().fit(matrix)
        self.pca = PCA(components, random_state=0).fit(self.scaler.transform(matrix))
        reduced = self.pca.transform(self.scaler.transform(matrix))
        self.low, self.high = np.percentile(reduced, 1, axis=0), np.percentile(reduced, 99, axis=0)

    def spectra(self, matrix):
        return self.scaler.transform(matrix).astype(np.float32)

    def angles(self, matrix):
        reduced = self.pca.transform(self.scaler.transform(matrix))
        return (np.clip((reduced - self.low) / (self.high - self.low), 0, 1) * np.pi).astype(np.float32)


# ----------------------------------------------------------------------------
# Tree cover with QBoost (Neven et al. 2008; Boyda et al. 2017)
# ----------------------------------------------------------------------------
class TreeCoverQBoost:
    papers = (
        "Neven et al. 2008, Training a binary classifier with the quantum adiabatic algorithm",
        "Boyda et al. 2017, Deploying a quantum annealing processor to detect tree cover in aerial imagery of California",
    )

    def fit(self, x, forest, seed):
        self.pca = PCA(16, random_state=0).fit(x.features)
        z = self.pca.transform(x.features)
        self.cuts = np.quantile(z, np.linspace(0.1, 0.9, 9), axis=0).T
        h = self.stumps(z)
        t = np.where(forest, 1.0, -1.0)
        s = np.where(t > 0, 0.5 / (t > 0).sum(), 0.5 / (t < 0).sum())
        correlation = h.T @ (s * t)
        count = h.shape[1]
        Q = (h.T * s) @ h / count**2
        Q[np.diag_indices_from(Q)] += (correlation.max() - 2.0 * correlation) / count
        w, _, _, _ = anneal.solve_qubo(Q, num_reads=16, num_sweeps=200, seed=seed)
        self.selected = w.astype(bool)
        votes = h[:, self.selected].mean(1)
        self.threshold = 0.5 * (votes[t > 0].mean() + votes[t < 0].mean())
        self.control = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=int(self.selected.sum()), random_state=seed).fit(z, forest)
        return int(self.selected.sum()), count

    def stumps(self, z):
        raw = np.sign(z[:, :, None] - self.cuts[None] + 1e-12).reshape(len(z), -1)
        return np.concatenate([raw, -raw], 1)

    def predict(self, x):
        return self.stumps(self.pca.transform(x.features))[:, self.selected].mean(1) > self.threshold

    def predict_control(self, x):
        return self.control.predict(self.pca.transform(x.features))


THREE_CLASSES = ["Industrial", "Residential", "Rest"]


def boosting_heads():
    """Boosting ensembles for the three-class task, each trained on 500 images per class."""
    names = {"all_inputs": "512 backbone features", "few_inputs": "8 PCA features"}
    builders = [lambda: H.Boosted("tree", "all", **names), lambda: H.GradientBoosted("all", **names),
                lambda: H.Boosted("mlp", "angles", **names), lambda: H.Boosted("mlp4", "angles", **names),
                lambda: H.Boosted("circuit", "angles", **names), lambda: H.Boosted("mlp", "angles", bagged=True, **names),
                lambda: H.Boosted("mlp4", "angles", bagged=True, **names), lambda: H.Boosted("circuit", "angles", bagged=True, **names)]
    heads = []
    for build in builders:
        model = build()
        heads.append(Borrowed(build, model.key, model.label, model.family, model.papers, model.note + " 500 training images per class.", subset=500))
    heads.append(Borrowed(H.QBoost, "qboost", "QBoost (QUBO) on 12 selected backbone features", "annealing", H.QBoost.papers,
                          "One-vs-rest; for each class a QUBO picks a subset of 216 decision stumps on 12 backbone features chosen by a "
                          "mutual-information QUBO. Control: one-vs-rest AdaBoost with as many stumps. 500 training images per class.", subset=500))
    return heads


def all_heads():
    kernel_papers = (
        "Havlíček et al. 2019, Supervised learning with quantum-enhanced feature spaces",
        "Delilbasic et al. 2021, Quantum support vector machine algorithms for remote sensing data classification",
    )
    return [
        Logistic(), QuantumTransfer(True), QuantumTransfer(False), ReadoutCircuit(),
        HybridCnn("entangled"), HybridCnn("product"), HybridCnn("classical"),
        Quanvolution(True), Quanvolution(False),
        Borrowed(lambda: H.QuantumKernelSvm(False), "quantum_kernel_product", "Quantum kernel SVM, no entanglement", "gate", kernel_papers,
                 "Fidelity kernel on eight principal components of the backbone features; 200 training images per class.", subset=200),
        Borrowed(lambda: H.QuantumKernelSvm(True), "quantum_kernel_zz", "Quantum kernel SVM, ZZ feature map", "gate", kernel_papers,
                 "The entangling feature map of Havlíček et al. on the same inputs.", subset=200),
        Borrowed(lambda: H.SvmReduced(), "svm_reduced", "SVM (RBF), 8 PCA features", "classical", (),
                 "Classical kernel on the same eight inputs and the same 200 images per class.", subset=200),
        Borrowed(lambda: H.QuantumExtremeLearning(), "quantum_extreme_learning", "Quantum extreme learning", "gate",
                 ("Dao et al. 2026, Breaking concentration barriers for quantum extreme learning on digital quantum processors",),
                 "Fixed random eight-qubit circuit, linear read-out of 52 expectation values; 500 training images per class.", subset=500),
        Borrowed(lambda: H.TtMlp(4), "tt_mlp", "Tensor-train MLP on backbone features", "inspired",
                 ("Novikov et al. 2015, Tensorizing neural networks", "Otgonbaatar & Kranzlmüller 2023, Quantum-inspired tensor network for Earth science"),
                 "A 64-unit hidden layer on the 512 backbone features, stored as a rank-4 tensor train."),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", default="ten", choices=["ten", "three"], help="all ten EuroSAT classes, or industrial / residential / rest")
    parser.add_argument("--redo", default="", help="comma-separated keys of models to train again; all others are kept from the saved results")
    args = parser.parse_args()
    three = args.task == "three"
    suffix = "_three" if three else ""
    start = time.time()
    images, labels, classes = C.load_eurosat()
    train, test = C.stratified_split(labels)  # the same split for both tasks: stratified on the ten classes
    to_coarse = np.array([C.EUROSAT_TO_COARSE[c] for c in classes])
    features = C.cached_features("eurosat", images)
    scaler = StandardScaler().fit(features[train])  # scaling and scene adjustment use the whole training split in both tasks
    scene, cover = C.load_scene()
    matched = C.match_statistics(scene, images[train])
    patches, grid = C.cut_patches(matched)
    if three:
        original, merged = labels, [c for c in classes if c not in THREE_CLASSES]
        labels = np.array([THREE_CLASSES.index(c) if c in THREE_CLASSES else THREE_CLASSES.index("Rest") for c in classes])[labels]
        named = train[labels[train] != THREE_CLASSES.index("Rest")]
        per_class = round(max(np.bincount(labels[named])) / len(merged))
        rng = np.random.default_rng(0)
        rest = [rng.choice(train[original[train] == classes.index(c)], per_class, replace=False) for c in merged]
        train = np.sort(np.concatenate([named] + rest))  # class-balanced: see the module docstring
        classes = THREE_CLASSES
    x_train = Inputs(scaler.transform(features[train]), images[train])
    x_test = Inputs(scaler.transform(features[test]), images[test])
    x_scene = Inputs(scaler.transform(C.backbone_features(patches)), patches)

    if three:
        # WorldCover has a single built-up class. A patch counts as built-up when that class covers at least 60% of it
        # and as other land cover when it covers at most 10%; patches in between are not scored.
        lookup = np.zeros(256)
        lookup[50] = 1.0
        built_fraction = C.cut_patches(lookup[cover])[0].mean((1, 2))
        reference = np.where(built_fraction >= 0.6, 1, np.where(built_fraction <= 0.1, 0, -1))
        rest = classes.index("Rest")

        def berlin(prediction):
            built = prediction != rest
            found, kept = float(built[reference == 1].mean()), float((~built)[reference == 0].mean())
            known = reference >= 0
            return {"agreement": 100.0 * float((built[known] == (reference[known] == 1)).mean()), "balanced_agreement": 50.0 * (found + kept),
                    "built_up_found": 100.0 * found, "other_cover_kept": 100.0 * kept,
                    "industrial_share_of_built_up": 100.0 * float((prediction[reference == 1] == classes.index("Industrial")).mean()),
                    "industrial_share_of_scene": 100.0 * float((prediction == classes.index("Industrial")).mean()),
                    "residential_share_of_scene": 100.0 * float((prediction == classes.index("Residential")).mean())}
    else:
        reference = C.reference_patches(cover, purity=0.9)
        known = reference >= 0

        def berlin(prediction):
            coarse = to_coarse[prediction]
            recall = [float((coarse[reference == g] == g).mean()) for g in range(len(C.COARSE)) if (reference == g).any()]
            return {"agreement": 100.0 * float((coarse[known] == reference[known]).mean()), "balanced_agreement": 100.0 * float(np.mean(recall))}

    def eurosat(prediction):
        """Accuracy on the test split, and the recall of each class."""
        recall = [100.0 * float((prediction[labels[test] == c] == c).mean()) for c in range(len(classes))]
        return 100.0 * float((prediction == labels[test]).mean()), recall

    out = C.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"checkpoint{suffix}.npz"
    final, final_maps = out / f"eurosat{suffix}.json", out / f"berlin{suffix}_maps.npz"
    records, maps = {}, {}
    if checkpoint.exists():  # finished models from an interrupted run
        saved = np.load(checkpoint, allow_pickle=False)
        records = json.loads(str(saved["records"]))
        maps = {key: saved[key] for key in saved.files if key.split("__")[0] in records}
    elif args.redo and final.exists():  # keep every saved model except the ones named
        saved, redo = np.load(final_maps), set(args.redo.split(","))
        records = {key: record for key, record in json.loads(final.read_text())["methods"].items() if key not in redo}
        maps = {key: saved[key] for key in saved.files if key.split("__")[0] in records}
    for head in all_heads() + (boosting_heads() if three else []):
        if head.key in records:
            continue
        tick = time.time()
        runs, scene_runs = [], []
        for seed in range(getattr(head, "seeds", 1)):
            head.fit(x_train, labels[train], seed)
            prediction = head.predict(x_scene)
            runs.append((*eurosat(head.predict(x_test)), berlin(prediction)))
            scene_runs.append(prediction.astype(np.uint8))
            if seed == 0:
                maps[head.key] = prediction.astype(np.uint8)
                control = None
                if hasattr(head, "predict_control"):
                    accuracy, recall = eurosat(head.predict_control(x_test))
                    control = {"eurosat_test_accuracy": accuracy, "eurosat_balanced_accuracy": float(np.mean(recall)),
                               "berlin": berlin(head.predict_control(x_scene))}
        balanced = [float(np.mean(r[1])) for r in runs]
        records[head.key] = {
            "label": head.label, "family": head.family, "papers": list(head.papers), "note": head.note,
            "eurosat_test_accuracy": float(np.mean([r[0] for r in runs])), "eurosat_test_accuracy_std": float(np.std([r[0] for r in runs])),
            "eurosat_balanced_accuracy": float(np.mean(balanced)), "eurosat_balanced_accuracy_std": float(np.std(balanced)),
            "eurosat_recall": np.mean([r[1] for r in runs], 0).tolist(),
            "berlin": {k: float(np.mean([r[2][k] for r in runs])) for k in runs[0][2]},
            "berlin_balanced_agreement_std": float(np.std([r[2]["balanced_agreement"] for r in runs])),
            "training_runs": len(runs), "seconds": round(time.time() - tick, 1), "details": head.extra,
        }
        if control:
            records[head.key]["classical_control"] = control
        if len(scene_runs) > 1:  # the scene predictions of every training run, so that later scoring can report a spread
            maps[f"{head.key}__runs"] = np.stack(scene_runs)
        np.savez_compressed(checkpoint, records=json.dumps(records), **maps)
        r = records[head.key]
        print(f"{head.label:50s} EuroSAT {r['eurosat_test_accuracy']:5.1f} (balanced {r['eurosat_balanced_accuracy']:5.1f})  "
              f"Berlin {r['berlin']['agreement']:5.1f} (balanced {r['berlin']['balanced_agreement']:5.1f})  {r['seconds']:6.1f}s", flush=True)

    protocol = {
        "eurosat": "27,000 patches, 80% for training and 20% for testing, stratified at random on the ten classes (one split)",
        "scene": "Sentinel-2 L2A true colour, western Berlin, 26 June 2026, 2048 x 2048 pixels of 10 m, cut into 3,969 patches of 64 pixels with stride 32",
        "scene_adjustment": "each colour channel shifted and scaled to the mean and standard deviation of the EuroSAT training images",
        "simulation": "Exact state-vector simulation without noise or shot sampling; the QUBO is solved by simulated annealing.",
    }
    if three:
        protocol.update({
            "task": "Industrial, Residential, or Rest (the other eight EuroSAT classes merged)",
            "training": "class-balanced: every industrial and residential patch of the training split, and as many Rest patches, taken evenly "
                        "from its eight classes. On the unbalanced split the CNNs trained from scratch predicted Rest for nearly every patch.",
            "training_images": {c: int((labels[train] == k).sum()) for k, c in enumerate(classes)},
            "test_images": {c: int((labels[test] == k).sum()) for k, c in enumerate(classes)},
            "balanced_accuracy": "mean of the three class recalls; overall accuracy is dominated by Rest, which is 80% of the patches",
            "reference": "ESA WorldCover 2021 built-up class: a patch is built-up at 60% cover or more, other land cover at 10% or less; "
                         "these thresholds were fixed before any model was scored. WorldCover does not separate industrial from residential.",
            "reference_patches": {"Built-up": int((reference == 1).sum()), "Other land cover": int((reference == 0).sum()),
                                  "Not scored": int((reference < 0).sum())},
        })
        (out / "eurosat_three.json").write_text(json.dumps({"protocol": protocol, "classes": classes, "methods": records,
                                                           "runtime_seconds": round(time.time() - start, 1)}, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(out / "berlin_three_maps.npz", grid=np.array(grid), reference=reference, built_fraction=built_fraction, **maps)
        checkpoint.unlink(missing_ok=True)
        return

    # Tree cover: a binary task, compared with WorldCover's tree-cover fraction per patch.
    tree = TreeCoverQBoost()
    selected, pool = tree.fit(x_train, labels[train] == classes.index("Forest"), 0)
    lookup = np.zeros(256)
    lookup[10] = 1.0
    fraction = C.cut_patches(lookup[cover])[0].mean((1, 2))
    clear = (fraction > 0.9) | (fraction < 0.1)
    truth = fraction > 0.5
    tree_cover = {
        "papers": list(tree.papers), "weak_classifiers_selected": selected, "weak_classifiers_available": pool,
        "eurosat_test_accuracy": 100.0 * float((tree.predict(x_test) == (labels[test] == classes.index("Forest"))).mean()),
        "eurosat_test_accuracy_adaboost": 100.0 * float((tree.predict_control(x_test) == (labels[test] == classes.index("Forest"))).mean()),
        "berlin_agreement": 100.0 * float((tree.predict(x_scene)[clear] == truth[clear]).mean()),
        "berlin_agreement_adaboost": 100.0 * float((tree.predict_control(x_scene)[clear] == truth[clear]).mean()),
        "berlin_patches_compared": int(clear.sum()),
    }
    print("tree cover:", tree_cover, flush=True)

    protocol.update({"reference": "ESA WorldCover 2021; only patches where one land-cover group covers at least 90% are compared",
                     "reference_patches": {C.COARSE[g]: int((reference == g).sum()) for g in range(len(C.COARSE))}})
    (out / "eurosat.json").write_text(json.dumps({"protocol": protocol, "classes": classes, "methods": records, "tree_cover": tree_cover,
                                                  "runtime_seconds": round(time.time() - start, 1)}, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out / "berlin_maps.npz", grid=np.array(grid), reference=reference, tree_fraction=fraction,
                        tree_qboost=tree.predict(x_scene), **maps)
    checkpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
