"""What the projected quantum kernel is at the settings validation chose for it.

    python benchmarks/hyperspectral/projected_check.py

``projected_study.py`` finds that a projected quantum kernel (Huang et al. 2021) scores the same as
an RBF kernel on the same inputs, and that it loses accuracy when its expectation values are
estimated from a finite number of shots. This script asks why, on the training pixels of the
Indian Pines held-out blocks (three draws) and of the standard sets, for the two settings of the
entangling chain that were chosen on training folds: without shot noise (``projected_study.py``)
and under 10,000 shots (``shot_aware.py``). It trains nothing and uses no test label.

Two numbers per setting:

* how far the kernel matrix is from the nearest RBF kernel on the same standardized inputs, the
  nearest being searched over the RBF bandwidth. Kernel values lie between 0 and 1. A gap near
  zero means the "quantum" kernel is an RBF kernel in another notation.
* how large a measured expectation value is. The circuit's features are <X> and <Y> of each
  qubit; at small encoding angles <X> is close to 1 for every pixel and the information sits in
  <Y>, whose typical size is compared with the shot noise of one estimate, 1 / sqrt(shots).

Writes ``indian_pines_projected_check.json``.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

from common import RESULTS, Scene, StandardScene, save_json
from features_study import build_features
from local_context import matrices
from projected_study import embed, gamma_base

warnings.filterwarnings("ignore")
SHOTS = 10000
BANDWIDTHS = np.geomspace(1e-6, 1.0, 400)


def nearest_rbf_gap(kernel, distances):
    """Mean absolute difference between ``kernel`` and the nearest RBF kernel ``exp(-g distances)``, the nearest over ``g``.

    ``g`` is searched on a grid and then refined around the best grid point. The grid alone leaves
    a floor of a few percent of the kernel's spread: an RBF kernel compared with itself would not
    come out at zero.
    """
    cost = lambda log_g: float(np.abs(kernel - np.exp(-np.exp(log_g) * distances)).mean())
    grid = np.log(BANDWIDTHS)
    values = [cost(g) for g in grid]
    best = int(np.argmin(values))
    refined = minimize_scalar(cost, bounds=(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]), method="bounded", options={"xatol": 1e-7})
    return min(values[best], float(refined.fun))


def describe(x, params, rbf):
    """The chain projection at one setting, against RBF kernels on the same inputs ``x``."""
    off = ~np.eye(len(x), dtype=bool)
    phi = embed(x, "chain_projection", params["encoding_scale"])
    kernel = np.exp(-gamma_base(phi) * params["width_multiplier"] * euclidean_distances(phi, squared=True))[off]
    distances = euclidean_distances(x, squared=True)[off]
    y = np.abs(phi[:, phi.shape[1] // 2:])
    return {"encoding_scale": params["encoding_scale"], "width_multiplier": params["width_multiplier"], "C": params["C"],
            "mean_gap_to_nearest_rbf_kernel": nearest_rbf_gap(kernel, distances), "kernel_value_spread": float(kernel.std()),
            "correlation_with_the_selected_rbf_kernel": float(np.corrcoef(kernel, rbf[off])[0, 1]),
            "typical_size_of_y_expectation": float(y.mean()), "shot_noise_of_one_estimate": float(1.0 / np.sqrt(SHOTS)),
            "signal_to_shot_noise": float(y.mean() * np.sqrt(SHOTS))}


def main():
    shot_aware = {(s["protocol"], s["seed"]): s["models"] for s in json.loads((RESULTS / "shot_aware_selection.json").read_text())}
    cases = []
    scene = Scene("indian_pines")
    blocks = matrices(scene, True)["mean3"]
    cases += [("blocks", seed, blocks, scene.sample_training(100, seed)) for seed in range(3)]
    standard = StandardScene()
    cases.append(("standard", 0, build_features(standard, "morphology", standard.train_index, False), standard.train_index))
    result = {"design": __doc__, "shots": SHOTS, "protocols": {}}
    for protocol, seed, matrix, train in cases:
        x = StandardScaler().fit(matrix[train]).transform(matrix[train])
        noiseless = json.loads((RESULTS / f"projected_selection_{protocol}_{seed}.json").read_text())
        rbf = np.exp(-gamma_base(x) * noiseless["raw_rbf"]["width_multiplier"] * euclidean_distances(x, squared=True))
        record = {"seed": seed, "training_pixels": int(len(train)), "inputs": int(x.shape[1]),
                  "chosen_without_shot_noise": describe(x, noiseless["chain_projection"], rbf),
                  "chosen_under_shot_noise": describe(x, shot_aware[(protocol, seed)]["shot_aware"], rbf)}
        result["protocols"].setdefault(protocol, {"runs": []})["runs"].append(record)
        for name in ("chosen_without_shot_noise", "chosen_under_shot_noise"):
            r = record[name]
            print(f"{protocol:8s} draw {seed}  {name:26s} scale {r['encoding_scale']:<7} gap to nearest RBF {r['mean_gap_to_nearest_rbf_kernel']:.4f} "
                  f"(kernel spread {r['kernel_value_spread']:.3f})  <Y> {r['typical_size_of_y_expectation']:.3f} = "
                  f"{r['signal_to_shot_noise']:.0f} x shot noise", flush=True)
    for data in result["protocols"].values():
        data["summary"] = {name: {key: {"smallest": float(min(r[name][key] for r in data["runs"])), "largest": float(max(r[name][key] for r in data["runs"]))}
                                  for key in ("mean_gap_to_nearest_rbf_kernel", "kernel_value_spread", "typical_size_of_y_expectation", "signal_to_shot_noise",
                                              "encoding_scale")}
                           for name in ("chosen_without_shot_noise", "chosen_under_shot_noise")}
    save_json(RESULTS / "indian_pines_projected_check.json", result)
    print("wrote", RESULTS / "indian_pines_projected_check.json")


if __name__ == "__main__":
    main()
