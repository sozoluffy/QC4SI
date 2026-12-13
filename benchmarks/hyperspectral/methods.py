"""Pixel classifiers for hyperspectral scenes, each following a paper from the reading list.

Every method has the same interface: ``fit(feats, cube, y, seed)`` on training
spectra and ``predict(feats, cube)`` on any other spectra. Labels are 1..C.

Circuits are simulated exactly (state vector, no noise, no shot sampling), and
QUBO problems are solved by simulated annealing instead of a quantum annealer.
The numbers therefore describe the formulations, not the hardware.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from qc4eo import anneal, qsim

torch.set_num_threads(3)


class Method:
    key = label = family = ""
    papers: tuple = ()
    note = ""

    def __init__(self):
        self.extra = {}

    def fit(self, feats, cube, y, seed):
        raise NotImplementedError

    def predict(self, feats, cube):
        raise NotImplementedError


def train_network(model, x, y, epochs, lr, batch=128, weight_decay=0.0, seed=0, sample_weight=None):
    """Minibatch Adam on cross-entropy. ``y`` holds classes 0..C-1.

    ``sample_weight`` (mean 1) weights each sample's loss, which is how a boosting round
    passes its distribution over the training set to a network.
    """
    torch.manual_seed(seed)
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    weight = None if sample_weight is None else torch.as_tensor(sample_weight, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        for index in torch.randperm(len(x)).split(batch):
            optimizer.zero_grad()
            if weight is None:
                loss = nn.functional.cross_entropy(model(x[index]), y[index])
            else:
                loss = (nn.functional.cross_entropy(model(x[index]), y[index], reduction="none") * weight[index]).mean()
            loss.backward()
            optimizer.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def predict_network(model, x, batch=4096):
    x = torch.as_tensor(x)
    return torch.cat([model(chunk).argmax(1) for chunk in x.split(batch)]).numpy() + 1


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# Classical baselines
# ----------------------------------------------------------------------------
class SvmAllBands(Method):
    key, family = "svm_all_bands", "classical"
    label = "SVM (RBF), all bands"
    note = "The standard strong baseline for pixel-wise hyperspectral classification."

    def fit(self, feats, cube, y, seed):
        grid = {"C": [1, 10, 100, 1000], "gamma": ["scale", 1e-3, 1e-2, 1e-1]}
        search = GridSearchCV(SVC(kernel="rbf"), grid, cv=3).fit(feats.spectra(cube), y)
        self.model = search.best_estimator_
        self.extra = {"C": search.best_params_["C"], "gamma": str(search.best_params_["gamma"])}

    def predict(self, feats, cube):
        return self.model.predict(feats.spectra(cube))


class SvmReduced(Method):
    key, family = "svm_reduced", "classical"
    label = "SVM (RBF), 8 PCA features"
    note = "Same eight inputs the circuits receive: the like-for-like classical reference."

    def fit(self, feats, cube, y, seed):
        grid = {"C": [1, 10, 100, 1000], "gamma": ["scale", 0.1, 1.0, 10.0]}
        search = GridSearchCV(SVC(kernel="rbf"), grid, cv=3).fit(feats.angles(cube), y)
        self.model = search.best_estimator_
        self.extra = {"C": search.best_params_["C"], "gamma": str(search.best_params_["gamma"])}

    def predict(self, feats, cube):
        return self.model.predict(feats.angles(cube))


class MlpReduced(Method):
    key, family = "mlp_reduced", "classical"
    label = "MLP, 8 PCA features, equal parameters"
    note = "A one-hidden-layer network sized to the circuit classifier's parameter count."

    def fit(self, feats, cube, y, seed):
        classes = int(y.max())
        hidden = max(2, round((CircuitClassifier.parameter_count(8, classes) - classes) / (9 + classes)))
        torch.manual_seed(seed)
        self.model = nn.Sequential(nn.Linear(8, hidden), nn.Tanh(), nn.Linear(hidden, classes))
        train_network(self.model, feats.angles(cube), y - 1, epochs=150, lr=0.02, seed=seed)
        self.extra = {"parameters": count_parameters(self.model), "hidden_units": hidden}

    def predict(self, feats, cube):
        return predict_network(self.model, feats.angles(cube))


# ----------------------------------------------------------------------------
# Gate-based models
# ----------------------------------------------------------------------------
class QuantumKernelSvm(Method):
    """Fidelity-kernel SVM with the feature map of Havlíček et al."""

    family = "gate"
    papers = (
        "Havlíček et al. 2019, Supervised learning with quantum-enhanced feature spaces",
        "Delilbasic et al. 2021, Quantum support vector machine algorithms for remote sensing data classification",
        "Miroszewski et al. 2023, Detecting clouds in multispectral satellite images using quantum-kernel SVMs",
    )

    def __init__(self, entangling: bool):
        super().__init__()
        self.entangling = entangling
        self.key = "quantum_kernel_zz" if entangling else "quantum_kernel_product"
        self.label = "Quantum kernel SVM, ZZ feature map" if entangling else "Quantum kernel SVM, no entanglement"
        self.note = (
            "Eight qubits, two repetitions. Feature scale and C chosen by cross-validation on the training pixels."
            if entangling
            else "The same map with the two-qubit term removed, so every state is a product state."
        )

    def states(self, angles, scale):
        x = torch.from_numpy(angles) * scale
        return torch.cat([qsim.zz_feature_map(c, 2, self.entangling) for c in x.split(4096)])

    def fit(self, feats, cube, y, seed):
        angles = feats.angles(cube)
        best = (-1.0, None, None)
        for scale in (0.1, 0.25, 0.5, 1.0):
            states = self.states(angles, scale)
            kernel = qsim.fidelity_kernel(states, states).double().numpy()
            for C in (1, 10, 100, 1000):
                accuracy = cross_val_score(SVC(kernel="precomputed", C=C), kernel, y, cv=3).mean()
                if accuracy > best[0]:
                    best = (accuracy, scale, C)
        _, self.scale, C = best
        self.train_states = self.states(angles, self.scale)
        kernel = qsim.fidelity_kernel(self.train_states, self.train_states).double().numpy()
        self.model = SVC(kernel="precomputed", C=C).fit(kernel, y)
        off = kernel[~np.eye(len(kernel), dtype=bool)]
        self.extra = {
            "feature_scale": self.scale, "C": C, "cv_accuracy": round(100 * best[0], 2),
            "kernel_off_diagonal_mean": float(off.mean()), "kernel_off_diagonal_std": float(off.std()),
        }

    def predict(self, feats, cube):
        out = []
        for chunk in np.array_split(feats.angles(cube), max(1, len(cube) // 4096)):
            kernel = qsim.fidelity_kernel(self.states(chunk, self.scale), self.train_states)
            out.append(self.model.predict(kernel.double().numpy()))
        return np.concatenate(out)


class _PixelCircuit(nn.Module):
    def __init__(self, qubits, layers, classes):
        super().__init__()
        self.theta = nn.Parameter(0.3 * torch.randn(layers, qubits, 2))
        self.scale = nn.Parameter(torch.ones(layers, qubits))
        self.head = nn.Linear(qubits, classes)

    def forward(self, x):
        state = qsim.zero_state(x.shape[0], x.shape[1])
        for theta, scale in zip(self.theta, self.scale):
            state = qsim.apply_all(state, qsim.ry(scale * x))  # data re-uploading with a trainable input scale
            state = qsim.apply_all(state, qsim.ry(theta[:, 0]))
            state = qsim.apply_all(state, qsim.rz(theta[:, 1]))
            state = qsim.entangle(state, "ring")
        return self.head(qsim.expval_z(state))


class CircuitClassifier(Method):
    key, family = "circuit_classifier", "gate"
    label = "Circuit classifier (QNN)"
    papers = (
        "Gawron & Lewiński 2020, Multi-spectral image classification with quantum neural network",
        "Pérez-Salinas et al. 2020, Data re-uploading for a universal quantum classifier",
    )
    note = "Eight qubits, three layers of angle encoding with a trainable input scale, trainable rotations, and a CNOT ring; <Z> on each qubit feeds a linear read-out."
    layers = 3

    @classmethod
    def parameter_count(cls, qubits, classes):
        return cls.layers * qubits * 3 + qubits * classes + classes

    def fit(self, feats, cube, y, seed):
        torch.manual_seed(seed)
        self.model = _PixelCircuit(8, self.layers, int(y.max()))
        train_network(self.model, feats.angles(cube), y - 1, epochs=100, lr=0.1, batch=256, seed=seed)
        self.extra = {"parameters": count_parameters(self.model), "qubits": 8, "layers": self.layers}

    def predict(self, feats, cube):
        return predict_network(self.model, feats.angles(cube))


class QuantumExtremeLearning(Method):
    key, family = "quantum_extreme_learning", "gate"
    label = "Quantum extreme learning"
    papers = (
        "Fujii & Nakajima 2017, Harnessing disordered-ensemble quantum dynamics for machine learning",
        "Dao et al. 2026, Breaking concentration barriers for quantum extreme learning on digital quantum processors",
    )
    note = "A fixed random eight-qubit circuit with the data encoded twice; only a linear read-out of 52 Pauli expectation values is trained."

    def features(self, angles):
        out = []
        pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
        for x in torch.from_numpy(angles).split(4096):
            state = qsim.angle_state(x)
            for block in range(2):
                if block:
                    state = qsim.apply_all(state, qsim.ry(x))
                for depth in range(2):
                    state = qsim.apply_all(state, qsim.rx(self.random_angles[block, depth, :, 0]))
                    state = qsim.apply_all(state, qsim.rz(self.random_angles[block, depth, :, 1]))
                    state = qsim.entangle(state, "ring", qsim.CZ)
            out.append(torch.cat([qsim.expval_z(state), qsim.expval_x(state), qsim.expval_y(state), qsim.expval_zz(state, pairs)], 1))
        return torch.cat(out).numpy()

    def fit(self, feats, cube, y, seed):
        generator = torch.Generator().manual_seed(1000 + seed)
        self.random_angles = 2 * math.pi * torch.rand(2, 2, 8, 2, generator=generator)
        observed = self.features(feats.angles(cube))
        readout = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        search = GridSearchCV(readout, {"logisticregression__C": [0.1, 1, 10, 100]}, cv=3).fit(observed, y)
        self.model = search.best_estimator_
        # Classical control: random Fourier features of the same width and the same read-out.
        control = make_pipeline(RBFSampler(n_components=observed.shape[1], random_state=seed), StandardScaler(), LogisticRegression(max_iter=3000))
        grid = {"rbfsampler__gamma": [0.05, 0.2, 1.0], "logisticregression__C": [0.1, 1, 10, 100]}
        self.control = GridSearchCV(control, grid, cv=3).fit(feats.angles(cube), y).best_estimator_
        self.extra = {"readout_features": observed.shape[1]}

    def predict(self, feats, cube):
        return self.model.predict(self.features(feats.angles(cube)))

    def predict_control(self, feats, cube):
        return self.control.predict(feats.angles(cube))


# ----------------------------------------------------------------------------
# Annealing formulations (QUBO, solved by simulated annealing)
# ----------------------------------------------------------------------------
def qubo_svm(kernel, t, weights=None, base=2, bits=2, xi=1.0, seed=0, reads=16, sweeps=150, top=5):
    """Train a kernel SVM as a QUBO, following Willsch et al. (2020).

    Each dual coefficient is encoded as ``alpha_n = w_n * sum_k base**k a_{n,k}`` with
    binary ``a``. The energy is the SVM dual plus the squared equality constraint
    weighted by ``xi``. The coefficients returned are the average over the ``top``
    lowest-energy samples, as the paper combines several annealer solutions.
    """
    n = len(t)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    powers = float(base) ** np.arange(bits)
    coef = (w[:, None] * powers[None, :]).ravel()
    signed = coef * np.repeat(t, bits)
    Q = 0.5 * np.outer(signed, signed) * np.repeat(np.repeat(kernel + xi, bits, 0), bits, 1)
    Q[np.diag_indices_from(Q)] -= coef
    _, _, samples, _ = anneal.solve_qubo(Q, num_reads=reads, num_sweeps=sweeps, seed=seed)
    alpha = (samples[:top].mean(0) * coef).reshape(n, bits).sum(1)
    cap = w * powers.sum()
    decision = (alpha * t) @ kernel
    margin = alpha * (cap - alpha)
    bias = ((t - decision) * margin).sum() / margin.sum() if margin.sum() > 1e-9 else (t - decision).mean()
    return alpha, bias


class QuboSvmEnsemble(Method):
    key, family = "qubo_svm_ensemble", "annealing"
    label = "QUBO SVM ensemble"
    papers = (
        "Willsch et al. 2020, Support vector machines on the D-Wave quantum annealer",
        "Cavallaro et al. 2020, Approaching remote sensing image classification with ensembles of SVMs on the D-Wave quantum annealer",
    )
    note = "One-vs-rest; each class uses 10 SVMs trained on balanced 40-pixel subsets (80-variable QUBOs), whose decision values are averaged."
    members, subset = 10, 40

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        self.gamma = 1.0 / (x.shape[1] * x.var())
        rng = np.random.default_rng(seed)
        self.machines, self.controls = [], []
        for c in range(1, int(y.max()) + 1):
            positive, negative = np.flatnonzero(y == c), np.flatnonzero(y != c)
            for member in range(self.members):
                half = min(self.subset // 2, len(positive))
                index = np.concatenate([rng.choice(positive, half, replace=False), rng.choice(negative, half, replace=False)])
                t = np.where(y[index] == c, 1.0, -1.0)
                kernel = rbf_kernel(x[index], gamma=self.gamma)
                alpha, bias = qubo_svm(kernel, t, seed=seed * 1000 + c * 31 + member)
                self.machines.append((c, x[index], alpha * t, bias))
                self.controls.append((c, SVC(kernel="rbf", C=3.0, gamma=self.gamma).fit(x[index], t)))
        self.extra = {"qubo_variables": 2 * self.subset, "machines": len(self.machines), "gamma": float(self.gamma)}

    def _vote(self, x, decisions):
        classes = max(c for c, _ in decisions)
        total = np.zeros((len(x), classes))
        for c, value in decisions:
            total[:, c - 1] += value
        return total.argmax(1) + 1

    def predict(self, feats, cube):
        x = feats.spectra(cube)
        return self._vote(x, [(c, rbf_kernel(x, support, gamma=self.gamma) @ coef + bias) for c, support, coef, bias in self.machines])

    def predict_control(self, feats, cube):
        x = feats.spectra(cube)
        return self._vote(x, [(c, model.decision_function(x)) for c, model in self.controls])


def lightweight_coreset(x, size, rng):
    """Importance sampling of Bachem, Lucic & Krause (2018): points far from the mean are kept more often and weighted less."""
    distance = ((x - x.mean(0)) ** 2).sum(1)
    q = 0.5 / len(x) + 0.5 * distance / max(distance.sum(), 1e-12)
    index = rng.choice(len(x), min(size, len(x)), replace=False, p=q)
    return index, 1.0 / (len(index) * q[index])


class CoresetQuboSvm(Method):
    key, family = "coreset_qubo_svm", "annealing"
    label = "Coreset + weighted QUBO SVM"
    papers = (
        "Otgonbaatar & Datcu 2021, Assembly of a coreset of Earth observation images on a small quantum computer",
        "Otgonbaatar, Datcu & Demir 2022, Coreset of hyperspectral images on a small quantum computer",
    )
    note = "The training set is reduced to a weighted coreset; one-vs-rest SVMs are trained on it as QUBOs with weighted box constraints."

    def __init__(self, size_per_class: int = 10, weighted: bool = True):
        super().__init__()
        self.size_per_class, self.weighted = size_per_class, weighted

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        self.gamma = 1.0 / (x.shape[1] * x.var())
        rng = np.random.default_rng(seed)
        index, weight = [], []
        for c in range(1, int(y.max()) + 1):
            members = np.flatnonzero(y == c)
            if self.weighted:
                local, w = lightweight_coreset(x[members], self.size_per_class, rng)
            else:
                local = rng.choice(len(members), min(self.size_per_class, len(members)), replace=False)
                w = np.full(len(local), len(members) / len(local))
            index.append(members[local])
            weight.append(w)
        index, weight = np.concatenate(index), np.concatenate(weight)
        weight = weight / weight.mean()
        self.support = x[index]
        kernel = rbf_kernel(self.support, gamma=self.gamma)
        self.machines = []
        for c in range(1, int(y.max()) + 1):
            t = np.where(y[index] == c, 1.0, -1.0)
            alpha, bias = qubo_svm(kernel, t, weights=weight, seed=seed * 1000 + c)
            self.machines.append((alpha * t, bias))
        self.extra = {"coreset_size": len(index), "qubo_variables": 2 * len(index)}

    def predict(self, feats, cube):
        kernel = rbf_kernel(feats.spectra(cube), self.support, gamma=self.gamma)
        return np.stack([kernel @ coef + bias for coef, bias in self.machines], 1).argmax(1) + 1


def mutual_information(x, y, bins=12):
    """Relevance I(band; label) and redundancy I(band_i; band_j) from quantile-binned spectra."""
    n, bands = x.shape
    edges = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1], axis=0)
    codes = (x[None, :, :] > edges[:, None, :]).sum(0)
    onehot = np.eye(bins, dtype=np.float32)[codes]  # (n, bands, bins)
    flat = onehot.reshape(n, bands * bins)
    joint = (flat.T @ flat / n).reshape(bands, bins, bands, bins).transpose(0, 2, 1, 3)
    marginal = onehot.mean(0)
    outer = marginal[:, None, :, None] * marginal[None, :, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        redundancy = np.where(joint > 0, joint * np.log(joint / outer), 0.0).sum((2, 3))
    labels = np.eye(int(y.max()) + 1, dtype=np.float32)[y][:, 1:]
    joint_y = np.einsum("nba,nc->bac", onehot, labels) / n
    outer_y = marginal[:, :, None] * labels.mean(0)[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        relevance = np.where(joint_y > 0, joint_y * np.log(joint_y / outer_y), 0.0).sum((1, 2))
    return relevance, redundancy


def band_selection_qubo(relevance, redundancy, k):
    """Choose k bands that maximize relevance and minimize mutual redundancy (mRMR as a QUBO)."""
    r = relevance / relevance.max()
    R = redundancy / redundancy.max()
    np.fill_diagonal(R, 0.0)
    penalty = 2.0
    n = len(r)
    return -np.diag(r) + R / k + penalty * (np.ones((n, n)) - 2 * k * np.eye(n)), r, R


def select_bands(relevance, redundancy, k, seed=0):
    Q, r, R = band_selection_qubo(relevance, redundancy, k)
    x, _, _, _ = anneal.solve_qubo(Q, num_reads=32, num_sweeps=300, seed=seed)
    chosen = list(np.flatnonzero(x))
    # The cardinality penalty is soft; repair the rare solution that is off by a band or two.
    while len(chosen) > k:
        chosen.remove(min(chosen, key=lambda b: r[b] - R[b, chosen].sum() / k))
    while len(chosen) < k:
        rest = [b for b in range(len(r)) if b not in chosen]
        chosen.append(max(rest, key=lambda b: r[b] - R[b, chosen].sum() / k))
    return np.sort(np.array(chosen))


def greedy_mrmr(relevance, redundancy, k):
    r, R = relevance / relevance.max(), redundancy / redundancy.max()
    chosen = [int(r.argmax())]
    while len(chosen) < k:
        rest = [b for b in range(len(r)) if b not in chosen]
        chosen.append(max(rest, key=lambda b: r[b] - R[b, chosen].mean()))
    return np.sort(np.array(chosen))


class BandSelectionSvm(Method):
    key, family = "qubo_band_selection", "annealing"
    label = "QUBO band selection (12 bands) + SVM"
    papers = ("Otgonbaatar & Datcu 2021, A quantum annealer for subset feature selection and the classification of hyperspectral images",)
    note = "Twelve bands chosen by a mutual-information QUBO (one variable per band), then a classical RBF SVM on those bands."
    k = 12

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        self.relevance, self.redundancy = mutual_information(x, y)
        self.bands = select_bands(self.relevance, self.redundancy, self.k, seed)
        self.model = SVC(kernel="rbf", C=100, gamma="scale").fit(x[:, self.bands], y)
        self.extra = {"selected_bands": self.bands.tolist(), "qubo_variables": x.shape[1]}

    def predict(self, feats, cube):
        return self.model.predict(feats.spectra(cube)[:, self.bands])


class QBoost(Method):
    key, family = "qboost", "annealing"
    label = "QBoost on selected bands"
    papers = (
        "Neven et al. 2008, Training a binary classifier with the quantum adiabatic algorithm",
        "Boyda et al. 2017, Deploying a quantum annealing processor to detect tree cover in aerial imagery of California",
        "Otgonbaatar & Datcu 2021, A quantum annealer for subset feature selection and the classification of hyperspectral images",
    )
    note = "One-vs-rest. For each class a QUBO picks a subset of 216 decision stumps on the 12 QUBO-selected bands; classes are compared by mean vote, standardized on the training pixels. Control: one-vs-rest AdaBoost with as many stumps."
    k, thresholds, keep = 12, 9, 0.5

    def stumps(self, x):
        """Outputs in {-1, +1} of every stump: one per band, threshold, and polarity."""
        raw = np.sign(x[:, self.bands][:, :, None] - self.cuts[None, :, :] + 1e-12).reshape(len(x), -1)
        return np.concatenate([raw, -raw], 1)

    def fit(self, feats, cube, y, seed):
        x = feats.spectra(cube)
        relevance, redundancy = mutual_information(x, y)
        self.bands = select_bands(relevance, redundancy, self.k, seed)
        self.cuts = np.quantile(x[:, self.bands], np.linspace(0.1, 0.9, self.thresholds), axis=0).T
        h = self.stumps(x)
        count = h.shape[1]
        self.selected = []
        for c in range(1, int(y.max()) + 1):
            t = np.where(y == c, 1.0, -1.0)
            # Positives and negatives each carry half of the loss, so a rare class is not ignored.
            s = np.where(t > 0, 0.5 / (t > 0).sum(), 0.5 / (t < 0).sum())
            correlation = h.T @ (s * t)
            # Neven et al.: minimize sum_s (mean_i w_i h_i(x_s) - t_s)^2 + lambda * |w|.
            # A stump enters only if its correlation with the label exceeds lambda / 2.
            sparsity = 2.0 * self.keep * correlation.max()
            Q = (h.T * s) @ h / count**2
            Q[np.diag_indices_from(Q)] += (sparsity - 2.0 * correlation) / count
            w, _, _, _ = anneal.solve_qubo(Q, num_reads=16, num_sweeps=200, seed=seed * 100 + c)
            self.selected.append(w.astype(bool))
        votes = self._votes(h)
        self.vote_mean, self.vote_std = votes.mean(0), votes.std(0) + 1e-9
        chosen = [int(w.sum()) for w in self.selected]
        stump = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=max(10, int(np.mean(chosen))), random_state=seed)
        self.control = OneVsRestClassifier(stump).fit(x[:, self.bands], y)
        self.extra = {"weak_classifiers": count, "selected_per_class": chosen, "qubo_variables": count}

    def _votes(self, h):
        return np.stack([h[:, w].sum(1) / max(1, w.sum()) for w in self.selected], 1)

    def predict(self, feats, cube):
        votes = self._votes(self.stumps(feats.spectra(cube)))
        return ((votes - self.vote_mean) / self.vote_std).argmax(1) + 1

    def predict_control(self, feats, cube):
        return self.control.predict(feats.spectra(cube)[:, self.bands])


# ----------------------------------------------------------------------------
# Boosting: the conventional algorithms, and AdaBoost with small circuits as weak learners
# ----------------------------------------------------------------------------
class _WeakCircuit(nn.Module):
    """A four-qubit circuit meant to be weak on its own.

    Each layer encodes a different group of four inputs as RY angles (with a trainable scale), then
    applies trainable RY and RZ rotations and a CNOT ring; <Z> on each qubit feeds a linear read-out.
    With eight inputs that is two layers, so the second group of inputs acts on an entangled state.
    The RZ angles of the last layer are followed only by CNOTs and the Z measurement and cannot change
    the output (``tests/test_boosting.py`` checks this); they are kept so that all layers are alike.
    """

    qubits = 4

    def __init__(self, inputs, classes):
        super().__init__()
        self.layers = inputs // self.qubits
        self.theta = nn.Parameter(0.3 * torch.randn(self.layers, self.qubits, 2))
        self.scale = nn.Parameter(torch.ones(self.layers, self.qubits))
        self.head = nn.Linear(self.qubits, classes)

    def forward(self, x):
        state = qsim.zero_state(x.shape[0], self.qubits)
        for k, (theta, scale) in enumerate(zip(self.theta, self.scale)):
            state = qsim.apply_all(state, qsim.ry(scale * x[:, k * self.qubits:(k + 1) * self.qubits]))
            state = qsim.apply_all(state, qsim.ry(theta[:, 0]))
            state = qsim.apply_all(state, qsim.rz(theta[:, 1]))
            state = qsim.entangle(state, "ring")
        return self.head(qsim.expval_z(state))


def _weak_mlp(inputs, classes):
    """A one-hidden-layer network with as many parameters as ``_WeakCircuit`` (to the nearest hidden unit)."""
    target = count_parameters(_WeakCircuit(inputs, classes))
    hidden = max(1, round((target - classes) / (inputs + 1 + classes)))
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, classes))


def _weak_mlp_wide(inputs, classes):
    """A second control: as many hidden units as the circuit has read-out values, which gives it more parameters."""
    return nn.Sequential(nn.Linear(inputs, _WeakCircuit.qubits), nn.Tanh(), nn.Linear(_WeakCircuit.qubits, classes))


class _TreeLearner:
    def __init__(self, depth):
        self.depth = depth

    def fit(self, x, y, weight, seed):
        self.model = DecisionTreeClassifier(max_depth=self.depth, random_state=seed).fit(x, y, sample_weight=weight)
        return self

    def predict(self, x):
        return self.model.predict(x)


class _NetworkLearner:
    """A small network (circuit or MLP) trained on the weighted cross-entropy of one boosting round."""

    def __init__(self, build, epochs, lr):
        self.build, self.epochs, self.lr = build, epochs, lr

    def fit(self, x, y, weight, seed):
        torch.manual_seed(seed)
        self.model = self.build(x.shape[1], int(y.max()) + 1)
        train_network(self.model, x, y, epochs=self.epochs, lr=self.lr, batch=256, seed=seed, sample_weight=weight * len(weight))
        return self

    def predict(self, x):
        return predict_network(self.model, x) - 1


def weak_learner(kind, lr=0.05):
    """A factory for one kind of weak learner. Networks train for 30 epochs at learning rate ``lr``."""
    return {"stump": lambda: _TreeLearner(1), "tree": lambda: _TreeLearner(3),
            "mlp": lambda: _NetworkLearner(_weak_mlp, 30, lr), "mlp4": lambda: _NetworkLearner(_weak_mlp_wide, 30, lr),
            "circuit": lambda: _NetworkLearner(_WeakCircuit, 30, lr)}[kind]


def samme(make_learner, x, y, rounds, seed):
    """Multi-class AdaBoost (SAMME; Zhu et al. 2009). ``y`` holds classes 0..C-1.

    Returns the weak learners and the weight of each one's vote. As in scikit-learn, boosting stops
    at a learner that is perfect on the weighted sample or no better than chance on it.
    """
    classes = int(y.max()) + 1
    weight = np.full(len(y), 1.0 / len(y))
    learners, alphas = [], []
    for t in range(rounds):
        learner = make_learner().fit(x, y, weight, 1000 * seed + t)
        wrong = learner.predict(x) != y
        error = float(weight[wrong].sum())
        if error <= 0.0:
            learners.append(learner)
            alphas.append(1.0)
            break
        if error >= 1.0 - 1.0 / classes:
            break
        alpha = np.log((1.0 - error) / error) + np.log(classes - 1.0)
        learners.append(learner)
        alphas.append(alpha)
        weight = weight * np.exp(alpha * wrong)
        weight = weight / weight.sum()
    return learners, np.array(alphas)


def bagging(make_learner, x, y, rounds, seed):
    """The control for the reweighting step: the same learners on bootstrap samples, with equal votes."""
    rng = np.random.default_rng(seed)
    learners = []
    for t in range(rounds):
        counts = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
        learners.append(make_learner().fit(x, y, counts / counts.sum(), 1000 * seed + t))
    return learners, np.ones(rounds)


class Boosted(Method):
    """AdaBoost (or bagging) over one kind of weak learner, on all inputs or on the eight angle-encoded ones."""

    papers = ("Freund & Schapire 1997, A decision-theoretic generalization of on-line learning and an application to boosting",
              "Zhu et al. 2009, Multi-class AdaBoost")
    names = {"stump": "decision stumps", "tree": "depth-3 trees", "mlp": "MLPs of equal parameter count", "mlp4": "MLPs of equal read-out width",
             "circuit": "4-qubit circuits"}
    default_rounds = {"stump": 200, "tree": 200, "mlp": 30, "mlp4": 30, "circuit": 30}
    networks = ("mlp", "mlp4", "circuit")
    learning_rates = (0.03, 0.1, 0.3, 1.0)  # for the network learners, chosen by cross-validation on the training data
    groups = None  # set to the block of each training pixel to validate on blocks the fold has not seen

    def __init__(self, learner, inputs="angles", bagged=False, rounds=None, all_inputs="all bands", few_inputs="8 PCA features"):
        super().__init__()
        self.learner, self.inputs, self.bagged = learner, inputs, bagged
        self.rounds = rounds or self.default_rounds[learner]
        self.key = f"{'bagged' if bagged else 'adaboost'}_{learner}_{inputs}"
        self.label = f"{'Bagging' if bagged else 'AdaBoost'}, {self.names[learner]}, {all_inputs if inputs == 'all' else few_inputs}"
        self.family = "gate" if learner == "circuit" else "classical"
        if learner == "circuit":
            self.papers = self.papers + ("Schuld & Petruccione 2018, Quantum ensembles of quantum classifiers",
                                         "Wang et al. 2024, Supervised learning guarantee for quantum AdaBoost")
            self.note = ("Each weak learner is a four-qubit, two-layer circuit trained for 30 epochs on the weighted training set; "
                         "the ensemble votes with the AdaBoost weights. The learning rate is chosen by cross-validation on the training data."
                         if not bagged else
                         "The same circuits trained on bootstrap samples and given equal votes: what an ensemble gains without boosting.")
        elif learner in ("mlp", "mlp4"):
            size = ("sized to the circuit's parameter count" if learner == "mlp" else
                    "with four hidden units, as many as the circuit has read-out values, which gives them more parameters than the circuit")
            self.note = (f"The same {'bagging' if bagged else 'boosting'} with one-hidden-layer networks {size}, their learning rate "
                         "chosen the same way: a classical control for the circuits.")
        else:
            self.note = f"{self.rounds} rounds of the standard algorithm."

    def _x(self, feats, cube):
        return feats.spectra(cube) if self.inputs == "all" else feats.angles(cube)

    def _choose_rate(self, x, y, seed):
        """Learning rate of the network learners with the best three-fold accuracy of the whole ensemble."""
        if self.groups is not None:
            folds = list(GroupKFold(3).split(x, y, self.groups))
        else:
            folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))
        ensemble = bagging if self.bagged else samme
        scores = {}
        for lr in self.learning_rates:
            hits = []
            for inner, held in folds:
                learners, alphas = ensemble(weak_learner(self.learner, lr), x[inner], y[inner], self.rounds, seed)
                votes = np.zeros((len(held), self.classes))
                for learner, alpha in zip(learners, alphas):
                    votes[np.arange(len(held)), learner.predict(x[held])] += alpha
                hits.append(float((votes.argmax(1) == y[held]).mean()))
            scores[lr] = float(np.mean(hits))
        return max(scores, key=scores.get), scores

    def fit(self, feats, cube, y, seed):
        x = self._x(feats, cube)
        self.classes = int(y.max())
        self.extra = {}
        lr = 0.05
        if self.learner in self.networks:
            lr, scores = self._choose_rate(x, y - 1, seed)
            self.extra = {"learning_rate": lr, "validation_accuracy": {str(k): round(100 * v, 2) for k, v in scores.items()}}
        ensemble = bagging if self.bagged else samme
        self.learners, self.alphas = ensemble(weak_learner(self.learner, lr), x, y - 1, self.rounds, seed)
        self.extra.update(rounds_requested=self.rounds, rounds_used=len(self.learners))
        if self.learner in self.networks:
            self.extra["parameters_per_learner"] = count_parameters(self.learners[0].model)

    def staged_predict(self, feats, cube, checkpoints):
        """Predictions of the ensemble after each of the listed numbers of rounds."""
        x = self._x(feats, cube)
        votes, out = np.zeros((len(x), self.classes)), {}
        for t, (learner, alpha) in enumerate(zip(self.learners, self.alphas), start=1):
            votes[np.arange(len(x)), learner.predict(x)] += alpha
            if t in checkpoints or t == len(self.learners):
                out[t] = votes.argmax(1) + 1
        return out

    def predict(self, feats, cube):
        staged = self.staged_predict(feats, cube, ())
        return staged[max(staged)]


class GradientBoosted(Method):
    """Gradient boosting of regression trees: Friedman's algorithm, or its histogram-based variant."""

    family = "classical"
    papers = ("Friedman 2001, Greedy function approximation: A gradient boosting machine",)

    def __init__(self, inputs="all", histogram=False, rounds=200, all_inputs="all bands", few_inputs="8 PCA features"):
        super().__init__()
        self.inputs, self.histogram, self.rounds = inputs, histogram, rounds
        self.key = f"{'hist_' if histogram else ''}gradient_boosting_{inputs}"
        self.label = f"{'Histogram gradient' if histogram else 'Gradient'} boosting, {all_inputs if inputs == 'all' else few_inputs}"
        self.note = (f"{rounds} rounds, learning rate 0.1, " + ("histogram-binned trees with up to 31 leaves (the LightGBM design), as in scikit-learn."
                                                                 if histogram else "depth-3 trees, as in scikit-learn."))

    def _x(self, feats, cube):
        return feats.spectra(cube) if self.inputs == "all" else feats.angles(cube)

    def fit(self, feats, cube, y, seed):
        if self.histogram:
            model = HistGradientBoostingClassifier(max_iter=self.rounds, learning_rate=0.1, early_stopping=False, random_state=seed)
        else:
            model = GradientBoostingClassifier(n_estimators=self.rounds, learning_rate=0.1, max_depth=3, random_state=seed)
        self.model = model.fit(self._x(feats, cube), y)
        self.extra = {"rounds_requested": self.rounds, "rounds_used": self.rounds}

    def staged_predict(self, feats, cube, checkpoints):
        out = {}
        for t, prediction in enumerate(self.model.staged_predict(self._x(feats, cube)), start=1):
            if t in checkpoints or t == self.rounds:
                out[t] = prediction
        return out

    def predict(self, feats, cube):
        return self.model.predict(self._x(feats, cube))


def boosting_methods(all_inputs="all bands", few_inputs="8 PCA features"):
    """The conventional boosting algorithms and the circuit ensembles, in the order they are reported."""
    names = {"all_inputs": all_inputs, "few_inputs": few_inputs}
    return [
        Boosted("stump", "all", **names), Boosted("tree", "all", **names), GradientBoosted("all", **names), GradientBoosted("all", histogram=True, **names),
        Boosted("tree", "angles", **names), GradientBoosted("angles", **names),
        Boosted("mlp", "angles", **names), Boosted("mlp4", "angles", **names), Boosted("circuit", "angles", **names),
        Boosted("mlp", "angles", bagged=True, **names), Boosted("mlp4", "angles", bagged=True, **names), Boosted("circuit", "angles", bagged=True, **names),
    ]


# ----------------------------------------------------------------------------
# Quantum-inspired tensor networks
# ----------------------------------------------------------------------------
def _chain(matrices):
    """Ordered product of a ``(batch, sites, d, d)`` stack by pairwise reduction."""
    while matrices.shape[1] > 1:
        tail = matrices[:, -1:] if matrices.shape[1] % 2 else None
        body = matrices[:, :-1] if tail is not None else matrices
        matrices = torch.matmul(body[:, 0::2], body[:, 1::2])
        if tail is not None:
            matrices = torch.cat([matrices, tail], 1)
    return matrices[:, 0]


class _Mps(nn.Module):
    def __init__(self, sites, classes, bond):
        super().__init__()
        identity = torch.eye(bond).repeat(sites, 2, 1, 1)
        self.cores = nn.Parameter(identity + 0.01 * torch.randn(sites, 2, bond, bond))
        self.label = nn.Parameter(0.1 * torch.randn(classes, bond, bond))
        self.left = nn.Parameter(torch.ones(bond) / math.sqrt(bond))
        self.right = nn.Parameter(torch.ones(bond) / math.sqrt(bond))
        self.middle = sites // 2

    def forward(self, x):
        # Local feature map [1 - x, x]: each site contributes a matrix that is the identity at initialization.
        site = (1 - x)[:, :, None, None] * self.cores[:, 0] + x[:, :, None, None] * self.cores[:, 1]
        left = torch.einsum("i,bij->bj", self.left, _chain(site[:, : self.middle]))
        right = torch.einsum("bij,j->bi", _chain(site[:, self.middle :]), self.right)
        return torch.einsum("bi,cij,bj->bc", left, self.label, right)


class MpsClassifier(Method):
    key, family = "mps_classifier", "inspired"
    label = "Matrix product state, all bands"
    papers = (
        "Stoudenmire & Schwab 2016, Supervised learning with tensor networks",
        "Otgonbaatar & Kranzlmüller 2023, Quantum-inspired tensor network for Earth science",
    )
    note = "One site per spectral band, bond dimension 8, no dimensionality reduction."
    bond = 8

    def fit(self, feats, cube, y, seed):
        torch.manual_seed(seed)
        x = feats.unit_spectra(cube)
        self.model = _Mps(x.shape[1], int(y.max()), self.bond)
        train_network(self.model, x, y - 1, epochs=100, lr=5e-3, batch=64, seed=seed)
        self.extra = {"parameters": count_parameters(self.model), "sites": x.shape[1], "bond_dimension": self.bond}

    def predict(self, feats, cube):
        return predict_network(self.model, feats.unit_spectra(cube), batch=1024)


class _TtLinear(nn.Module):
    """A weight matrix stored as a tensor train (Novikov et al. 2015)."""

    def __init__(self, in_modes, out_modes, rank):
        super().__init__()
        ranks = [1] + [rank] * (len(in_modes) - 1) + [1]
        fan_in = math.prod(in_modes)
        std = (1.0 / (fan_in * rank ** (len(in_modes) - 1))) ** (0.5 / len(in_modes))
        self.cores = nn.ParameterList(
            nn.Parameter(std * torch.randn(ranks[k], out_modes[k], in_modes[k], ranks[k + 1])) for k in range(len(in_modes))
        )
        self.bias = nn.Parameter(torch.zeros(math.prod(out_modes)))

    def weight(self):
        w = self.cores[0]
        for core in self.cores[1:]:
            w = torch.einsum("amnb,bpqc->ampnqc", w, core)
            w = w.reshape(w.shape[0], w.shape[1] * w.shape[2], w.shape[3] * w.shape[4], w.shape[5])
        return w[0, :, :, 0]

    def forward(self, x):
        return x @ self.weight().T + self.bias


def padded_modes(bands):
    if bands <= 128:
        return 128, (4, 4, 8)
    return (256, (4, 8, 8)) if bands <= 256 else (512, (8, 8, 8))


class TtMlp(Method):
    family = "inspired"
    papers = (
        "Novikov et al. 2015, Tensorizing neural networks",
        "Otgonbaatar & Kranzlmüller 2023, Quantum-inspired tensor network for Earth science",
    )

    def __init__(self, rank: int | None = 4, hidden: int = 64):
        super().__init__()
        self.rank, self.hidden = rank, hidden if not rank else 64
        self.key = f"tt_mlp_rank{rank}" if rank else "mlp_dense"
        self.label = f"Tensor-train MLP (rank {rank}), all bands" if rank else "Dense MLP, all bands"
        self.note = "A 64-unit hidden layer whose weight matrix is stored as a three-core tensor train." if rank else "The uncompressed network the tensor-train version is compared with."
        if not rank:
            self.family = "classical"

    def _pad(self, x):
        width, _ = padded_modes(x.shape[1])
        return np.pad(x, ((0, 0), (0, width - x.shape[1])))

    def fit(self, feats, cube, y, seed):
        torch.manual_seed(seed)
        x = self._pad(feats.spectra(cube))
        width, modes = padded_modes(cube.shape[1])
        first = _TtLinear(modes, (4, 4, 4), self.rank) if self.rank else nn.Linear(width, self.hidden)
        self.model = nn.Sequential(first, nn.ReLU(), nn.Linear(self.hidden, int(y.max())))
        train_network(self.model, x, y - 1, epochs=150, lr=5e-3, weight_decay=1e-4, seed=seed)
        self.extra = {"parameters": count_parameters(self.model), "first_layer_parameters": count_parameters(first)}

    def predict(self, feats, cube):
        return predict_network(self.model, self._pad(feats.spectra(cube)))


def all_methods():
    return [
        SvmAllBands(), SvmReduced(), MlpReduced(),
        QuantumKernelSvm(True), QuantumKernelSvm(False), CircuitClassifier(), QuantumExtremeLearning(),
        QuboSvmEnsemble(), CoresetQuboSvm(), BandSelectionSvm(), QBoost(),
        MpsClassifier(), TtMlp(4),
    ]
