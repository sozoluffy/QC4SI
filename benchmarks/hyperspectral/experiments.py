"""Four focused experiments, each testing one claim from the papers on held-out blocks.

    python benchmarks/hyperspectral/experiments.py --scene pavia_u

The results go to ``<scene>_experiments.json``; ``figures.py`` draws them.

1. Band selection as a QUBO (Otgonbaatar & Datcu 2021) against greedy and naive selection.
2. Coresets (Otgonbaatar & Datcu 2021): does a weighted coreset beat a uniform subset of equal size?
3. Quantum kernels (Havlíček 2019; Miroszewski 2023; Thanasilp 2024): accuracy and
   concentration of kernel values as qubits are added, with and without entanglement.
4. Tensor-train compression of a network layer (Novikov 2015; Otgonbaatar & Kranzlmüller 2023).
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import torch
from sklearn.svm import SVC

from common import RESULTS, Features, Scene, save_json, score
import methods as M
from qc4eo import anneal, qsim

warnings.filterwarnings("ignore")


def stats(values):
    values = np.asarray(values, float)
    return values.mean(0), values.std(0)


def held_out_accuracy(scene, feats, method, seed, train):
    method.fit(feats, scene.cube[train], scene.labels[train], seed)
    prediction = method.predict(feats, scene.cube[scene.test_index])
    return score(scene.labels[scene.test_index], prediction, scene.num_classes)["overall_accuracy"]


def band_selection(scene, seeds):
    sizes = [3, 5, 8, 12, 20, 30]
    names = ["QUBO (simulated annealing)", "Greedy mRMR", "Top-k relevance", "Random bands"]
    accuracy = {name: [] for name in names}
    reference, energy_gap = [], []
    y_test = scene.labels[scene.test_index]
    for seed in range(seeds):
        train = scene.sample_training(100, seed)
        feats = Features(scene, train)
        x, y = feats.spectra(scene.cube[train]), scene.labels[train]
        x_test = feats.spectra(scene.cube[scene.test_index])
        relevance, redundancy = M.mutual_information(x, y)
        rng = np.random.default_rng(seed)

        def evaluate(bands):
            model = SVC(kernel="rbf", C=100, gamma="scale").fit(x[:, bands], y)
            return 100.0 * (model.predict(x_test[:, bands]) == y_test).mean()

        rows = {name: [] for name in names}
        for k in sizes:
            chosen = M.select_bands(relevance, redundancy, k, seed)
            greedy = M.greedy_mrmr(relevance, redundancy, k)
            rows[names[0]].append(evaluate(chosen))
            rows[names[1]].append(evaluate(greedy))
            rows[names[2]].append(evaluate(np.sort(np.argsort(-relevance)[:k])))
            rows[names[3]].append(np.mean([evaluate(np.sort(rng.choice(x.shape[1], k, replace=False))) for _ in range(5)]))
            Q, _, _ = M.band_selection_qubo(relevance, redundancy, k)
            indicator = lambda bands: np.isin(np.arange(x.shape[1]), bands).astype(float)
            energy_gap.append(float(anneal.energy(Q, indicator(chosen)) - anneal.energy(Q, indicator(greedy))))
        for name in names:
            accuracy[name].append(rows[name])
        reference.append(evaluate(np.arange(x.shape[1])))
        if seed == 0:
            example = {"relevance": relevance, "qubo": M.select_bands(relevance, redundancy, 12, 0),
                       "top": np.sort(np.argsort(-relevance)[:12])}

    return {
        "paper": "Otgonbaatar & Datcu 2021, A quantum annealer for subset feature selection and the classification of hyperspectral images",
        "bands_kept": sizes,
        "held_out_accuracy": {name: stats(accuracy[name])[0].round(2).tolist() for name in names},
        "held_out_accuracy_std": {name: stats(accuracy[name])[1].round(2).tolist() for name in names},
        "all_bands_accuracy": float(np.mean(reference)),
        "example": {key: np.asarray(value).round(5).tolist() for key, value in example.items()},
        "qubo_energy_minus_greedy_energy": {"mean": float(np.mean(energy_gap)), "max": float(np.max(energy_gap)),
                                             "note": "Negative means simulated annealing found a lower value of the QUBO objective than greedy selection."},
    }


def band_example(scene):
    """Relevance of every band and the twelve bands each rule picks, for training draw 0."""
    train = scene.sample_training(100, 0)
    feats = Features(scene, train)
    relevance, redundancy = M.mutual_information(feats.spectra(scene.cube[train]), scene.labels[train])
    return {"relevance": np.round(relevance, 5).tolist(), "qubo": M.select_bands(relevance, redundancy, 12, 0).tolist(),
            "top": np.sort(np.argsort(-relevance)[:12]).tolist()}


def coresets(scene, seeds):
    sizes = [5, 10, 20, 40]
    weighted, uniform, reference = [], [], []
    for seed in range(seeds):
        train = scene.sample_training(100, seed)
        feats = Features(scene, train)
        weighted.append([held_out_accuracy(scene, feats, M.CoresetQuboSvm(s, True), seed, train) for s in sizes])
        uniform.append([held_out_accuracy(scene, feats, M.CoresetQuboSvm(s, False), seed, train) for s in sizes])
        x = feats.spectra(scene.cube[train])
        model = SVC(kernel="rbf", C=3.0, gamma=1.0 / (x.shape[1] * x.var())).fit(x, scene.labels[train])
        prediction = model.predict(feats.spectra(scene.cube[scene.test_index]))
        reference.append(score(scene.labels[scene.test_index], prediction, scene.num_classes)["overall_accuracy"])
    return {
        "paper": "Otgonbaatar & Datcu 2021, Assembly of a coreset of Earth observation images on a small quantum computer",
        "pixels_per_class": sizes, "qubo_variables": [2 * s * scene.num_classes for s in sizes],
        "weighted_coreset_accuracy": stats(weighted)[0].round(2).tolist(),
        "uniform_subset_accuracy": stats(uniform)[0].round(2).tolist(),
        "weighted_coreset_accuracy_std": stats(weighted)[1].round(2).tolist(),
        "uniform_subset_accuracy_std": stats(uniform)[1].round(2).tolist(),
        "classical_svm_full_training_set": float(np.mean(reference)),
    }


def quantum_kernels(scene, seeds):
    qubits = [2, 4, 6, 8, 10]
    names = ["ZZ feature map (entangling)", "Product feature map", "Classical RBF kernel"]
    accuracy = {name: [] for name in names}
    for seed in range(seeds):
        train = scene.sample_training(100, seed)
        rows = {name: [] for name in names}
        for n in qubits:
            feats = Features(scene, train, components=n)
            rows[names[0]].append(held_out_accuracy(scene, feats, M.QuantumKernelSvm(True), seed, train))
            rows[names[1]].append(held_out_accuracy(scene, feats, M.QuantumKernelSvm(False), seed, train))
            rows[names[2]].append(held_out_accuracy(scene, feats, M.SvmReduced(), seed, train))
        for name in names:
            accuracy[name].append(rows[name])

    # Concentration: how the spread of kernel values between different pixels shrinks with qubit number.
    wide = [2, 4, 6, 8, 10, 12]
    train = scene.sample_training(100, 0)
    spread = {"ZZ feature map, unscaled features": [], "Product feature map, unscaled features": [],
              "ZZ feature map, features scaled by 0.25": []}
    for n in wide:
        feats = Features(scene, train, components=n)
        angles = torch.from_numpy(feats.angles(scene.cube[train]))[::2]
        for label, scale, entangling in (("ZZ feature map, unscaled features", 1.0, True),
                                         ("Product feature map, unscaled features", 1.0, False),
                                         ("ZZ feature map, features scaled by 0.25", 0.25, True)):
            states = qsim.zz_feature_map(angles * scale, 2, entangling)
            kernel = qsim.fidelity_kernel(states, states).double().numpy()
            spread[label].append(float(kernel[~np.eye(len(kernel), dtype=bool)].std()))

    return {
        "papers": ["Havlíček et al. 2019", "Miroszewski et al. 2023", "Thanasilp et al. 2024, Exponential concentration in quantum kernel methods"],
        "qubits": qubits,
        "held_out_accuracy": {name: stats(accuracy[name])[0].round(2).tolist() for name in names},
        "held_out_accuracy_std": {name: stats(accuracy[name])[1].round(2).tolist() for name in names},
        "kernel_value_std": {"qubits": wide, **spread},
    }


def tensor_train_compression(scene, seeds):
    ranks, widths = [1, 2, 4, 8, 16], [1, 2, 4, 8, 16, 64]
    tt, dense, tt_size, dense_size = [], [], None, None
    for seed in range(seeds):
        train = scene.sample_training(100, seed)
        feats = Features(scene, train)
        row, size = [], []
        for rank in ranks:
            method = M.TtMlp(rank)
            row.append(held_out_accuracy(scene, feats, method, seed, train))
            size.append(method.extra["first_layer_parameters"])
        tt.append(row)
        tt_size = size
        row, size = [], []
        for hidden in widths:
            method = M.TtMlp(None, hidden)
            row.append(held_out_accuracy(scene, feats, method, seed, train))
            size.append(method.extra["first_layer_parameters"])
        dense.append(row)
        dense_size = size
    return {
        "papers": ["Novikov et al. 2015, Tensorizing neural networks", "Otgonbaatar & Kranzlmüller 2023, Quantum-inspired tensor network for Earth science"],
        "tensor_train": {"ranks": ranks, "first_layer_parameters": tt_size, "held_out_accuracy": stats(tt)[0].round(2).tolist(),
                         "held_out_accuracy_std": stats(tt)[1].round(2).tolist()},
        "dense": {"hidden_units": widths, "first_layer_parameters": dense_size, "held_out_accuracy": stats(dense)[0].round(2).tolist(),
                  "held_out_accuracy_std": stats(dense)[1].round(2).tolist()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="pavia_u", choices=["pavia_u", "indian_pines"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--only", choices=["bands", "coresets", "kernels", "tensor_train", "band_example"])
    args = parser.parse_args()
    scene = Scene(args.scene)
    parts = {"bands": band_selection, "coresets": coresets, "kernels": quantum_kernels, "tensor_train": tensor_train_compression}
    path = RESULTS / f"{scene.name}_experiments.json"
    import json
    results = json.loads(path.read_text()) if path.exists() else {}
    if args.only == "band_example":  # adds the example of the band-selection figure to results saved without it
        results["bands"]["example"] = band_example(scene)
        return save_json(path, results)
    for name, function in parts.items():
        if args.only in (None, name):
            results[name] = function(scene, args.seeds)
            print("done", name, flush=True)
            save_json(path, results)


if __name__ == "__main__":
    main()
