"""The kernels of this benchmark on the task of a published study of quantum kernels for Indian Pines.

    python benchmarks/hyperspectral/published_task.py

The task is the one of arXiv:2605.17587, published as doi:10.1109/JSTARS.2026.3727251 (Section IV-A
and Tables II and III of the first version on arXiv): the 50 bands of Indian
Pines with the largest variance and one qubit per band; two classes (corn-mintill, soybean-notill)
with 50 training, 50 validation, and 100 test pixels, and four classes (the two, hay-windrowed, and
grass-pasture) with 100, 100, and 200 pixels; balanced sets; training and test pixels spatially
separated; the hyperparameters chosen by the accuracy on the validation pixels; the accuracy on the
test pixels as mean and standard deviation over the splits.

The same as in the source: the scene, the classes, the number of bands and their ranking by
variance, the sizes and the balance of the three sets, the selection on a validation set, an SVM on
a precomputed kernel with one classifier per class against the rest, and the score.

Not the same, and fixed here before any test score was computed:
- The splits. The source uses four folds of an earlier article. Here, each of ten draws assigns the
  10 x 10 blocks of the scene at random to training (15 blocks), validation (15), and test (70), so
  that no block holds pixels of two sets, and repeats the assignment until every class has enough
  pixels in each set. The bands are ranked on all pixels of the training and validation blocks.
- The circuit. The source applies H, R_z, R_y, a chain of CNOT gates, and R_z to each qubit. Here the
  feature map is the diagonal one of ``qc4eo/chain_kernel.py``, without a coupling (product) and with
  a coupling of neighbouring qubits (chain), computed exactly for 50 qubits.
- The search. The source runs 50 iterations of Bayesian optimization. Here every kernel is searched
  over one grid of bandwidths and SVM penalties. The first search (``narrow``: 7 bandwidths, 5
  penalties, the first of the best candidates) chose a candidate at an edge of its grid in up to 7
  of 10 draws, because equal validation scores were resolved to the first corner of the grid. The
  search that is reported (``wide``) has 11 bandwidths and 8 penalties and takes the candidate in the
  centre of the best ones. Both are run and saved, so that the effect of the search can be read.

Classical models on the same inputs: the Gaussian (RBF) kernel, the RBF kernel on the inputs and
the products of neighbouring inputs (the control of the chain), logistic regression, and k nearest
neighbours. The last two are the strongest of the other classical models in the tables of the source.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.stats import t as student
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS, Scene, save_json
from qc4eo.chain_kernel import fidelity_kernel

SOURCE = {"identifier": "arXiv:2605.17587", "doi": "10.1109/JSTARS.2026.3727251", "title": "Large-Scale Quantum Kernels for Hyperspectral Data Classification",
          "read": "the first version on arXiv; its section and table numbers are used here"}
BANDS = 50
SEEDS = range(10)
BLOCKS = {"train": 15, "validation": 15}  # of the 100 blocks; the other 70 are the test blocks
# A search: the bandwidths (gamma = multiplier / number of bands) and SVM penalties of every kernel, the penalties of
# logistic regression, the numbers of neighbours, and the rule by which one of the best candidates is taken.
SEARCHES = {
    "wide": {"multipliers": (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
             "C": (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5),
             "logistic_C": (1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5),
             "neighbours": (1, 3, 5, 7, 9, 15, 25), "rule": "centre"},
    "narrow": {"multipliers": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0), "C": (0.1, 1.0, 10.0, 100.0, 1000.0),
               "logistic_C": (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0), "neighbours": (1, 3, 5, 7, 9, 15), "rule": "first"},
}
REPORTED = "wide"
KERNELS = ("product", "chain", "rbf", "rbf_pairs")
ORDER = KERNELS + ("logistic", "knn")
PAIRS = (("product", "rbf"), ("chain", "rbf"), ("chain", "rbf_pairs"), ("product", "logistic"), ("chain", "logistic"), ("product", "knn"))
# Class numbers are those of the ground truth of the scene, as the source gives them.
TASKS = {
    "two_classes": {"classes": (3, 10), "per_class": {"train": 25, "validation": 25, "test": 50}, "table": "Table II"},
    "four_classes": {"classes": (3, 10, 8, 5), "per_class": {"train": 25, "validation": 25, "test": 50}, "table": "Table III"},
}
NAMES = {3: "Corn-mintill", 10: "Soybean-notill", 8: "Hay-windrowed", 5: "Grass-pasture"}
# Accuracy in percent as mean and standard deviation over the four splits of the source, from its tables.
# "quantum" is its fidelity kernel with a chain of CNOT gates (SVMQ) and "rbf" its RBF kernel (SVMC).
PUBLISHED = {
    "two_classes": {"quantum": (78.0, 6.2), "rbf": (72.0, 5.0), "logistic": (78.0, 9.8), "knn": (75.2, 3.9)},
    "four_classes": {"quantum": (83.3, 3.1), "rbf": (82.6, 7.1), "logistic": (74.0, 9.0), "knn": (81.5, 3.4)},
}


def largest_variance(matrix, count):
    """Indices of the ``count`` columns with the largest variance, the largest first."""
    return np.argsort(-np.asarray(matrix, dtype=float).var(axis=0), kind="stable")[:count]


def separated_split(labels, block_id, classes, per_class, rng, blocks=BLOCKS, attempts=20000):
    """Training, validation, and test pixels of ``classes`` such that no block holds pixels of two sets.

    The blocks are assigned at random until every class has ``per_class`` pixels in each set; then the
    pixels are drawn at random from the blocks of their set. Returns the pixels and the blocks of each set.
    """
    ids = np.unique(block_id)
    first, second = blocks["train"], blocks["train"] + blocks["validation"]
    position = {block: i for i, block in enumerate(ids)}
    counts = np.zeros((len(classes), len(ids)), dtype=int)
    for row, label in enumerate(classes):
        present, number = np.unique(block_id[labels == label], return_counts=True)
        counts[row, [position[b] for b in present]] = number
    for _ in range(attempts):
        order = rng.permutation(len(ids))
        groups = {"train": order[:first], "validation": order[first:second], "test": order[second:]}
        if all(counts[:, chosen].sum(1).min() >= per_class[name] for name, chosen in groups.items()):
            pixels = {}
            for name, chosen in groups.items():
                inside = np.isin(block_id, ids[chosen])
                pixels[name] = np.sort(np.concatenate([rng.choice(np.flatnonzero(inside & (labels == label)), per_class[name], replace=False)
                                                       for label in classes]))
            return pixels, {name: np.sort(ids[chosen]) for name, chosen in groups.items()}
    raise SystemExit(f"no assignment of the blocks gives every class {per_class} pixels in {attempts} attempts")


def make_kernel(x, y, gamma, model):
    if model in ("product", "chain"):
        return fidelity_kernel(x, y, gamma, coupling=0.0 if model == "product" else 0.5)
    if model == "rbf_pairs":
        x = np.column_stack([x, 0.5 * x[:, :-1] * x[:, 1:]])
        y = np.column_stack([y, 0.5 * y[:, :-1] * y[:, 1:]])
    return rbf_kernel(x, y, gamma=gamma)


def first_best(scores):
    """The index of the first of the largest scores: the rule by which a candidate is chosen."""
    scores = np.asarray(scores, dtype=float)
    return int(np.flatnonzero(scores >= scores.max() - 1e-12)[0])


def centre_best(scores, positions):
    """The index of the best candidate that lies nearest to the centre of all best candidates.

    ``positions`` holds the place of each candidate in its grid (one row of grid indices per candidate).
    Equal scores are common with a validation set of 50 pixels; this takes the middle of such a plateau.
    """
    scores, positions = np.asarray(scores, dtype=float), np.asarray(positions, dtype=float).reshape(len(scores), -1)
    best = np.flatnonzero(scores >= scores.max() - 1e-12)
    distance = ((positions[best] - positions[best].mean(axis=0)) ** 2).sum(axis=1)
    return int(best[np.flatnonzero(distance <= distance.min() + 1e-12)[0]])


def choose(scores, positions, rule):
    return first_best(scores) if rule == "first" else centre_best(scores, positions)


def accuracy(prediction, truth):
    return 100.0 * float(np.mean(prediction == truth))


def run_kernel(model, x, y, search):
    """Search the grid on the validation pixels, then score the chosen kernel on the test pixels."""
    multipliers, penalties = search["multipliers"], search["C"]
    candidates = list(itertools.product(multipliers, penalties))
    positions = list(itertools.product(range(len(multipliers)), range(len(penalties))))
    validation = []
    for multiplier in multipliers:
        gamma = multiplier / x["train"].shape[1]
        k_train, k_validation = make_kernel(x["train"], x["train"], gamma, model), make_kernel(x["validation"], x["train"], gamma, model)
        for penalty in penalties:
            machine = OneVsRestClassifier(SVC(kernel="precomputed", C=penalty)).fit(k_train, y["train"])
            validation.append(accuracy(machine.predict(k_validation), y["validation"]))
    multiplier, penalty = candidates[choose(validation, positions, search["rule"])]
    gamma = multiplier / x["train"].shape[1]
    machine = OneVsRestClassifier(SVC(kernel="precomputed", C=penalty)).fit(make_kernel(x["train"], x["train"], gamma, model), y["train"])
    test = accuracy(machine.predict(make_kernel(x["test"], x["train"], gamma, model)), y["test"])
    return {"test": test, "validation": max(validation), "multiplier": multiplier, "C": penalty,
            "at_edge": bool(multiplier in (multipliers[0], multipliers[-1]) or penalty in (penalties[0], penalties[-1]))}


def run_classical(model, x, y, search):
    grid = search["logistic_C"] if model == "logistic" else search["neighbours"]
    build = (lambda value: LogisticRegression(C=value, max_iter=5000)) if model == "logistic" else (lambda value: KNeighborsClassifier(n_neighbors=value))
    validation = [accuracy(build(value).fit(x["train"], y["train"]).predict(x["validation"]), y["validation"]) for value in grid]
    value = grid[choose(validation, list(range(len(grid))), search["rule"])]
    test = accuracy(build(value).fit(x["train"], y["train"]).predict(x["test"]), y["test"])
    # one neighbour is the smallest number there is, so only the largest number counts as an edge
    edges = (grid[-1],) if model == "knn" else (grid[0], grid[-1])
    return {"test": test, "validation": max(validation), "parameter": value, "at_edge": bool(value in edges)}


def paired(a, b):
    """Mean paired difference a - b over the draws with a two-sided 95% interval from Student's t."""
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    half = student.ppf(0.975, len(difference) - 1) * difference.std(ddof=1) / math.sqrt(len(difference))
    return {"mean": float(difference.mean()), "ci95": float(half), "count": int(len(difference))}


def main():
    start = time.time()
    scene = Scene("indian_pines", min_pixels=0)  # every class, with the class numbers of the ground truth
    for number, name in NAMES.items():
        if scene.classes[number - 1] != name:
            raise SystemExit(f"class {number} of the scene is {scene.classes[number - 1]}, not {name}")
    payload = {"design": __doc__, "source": SOURCE, "scene": scene.title,
               "setup": {"bands": BANDS, "seeds": list(SEEDS), "blocks": {**BLOCKS, "test": len(np.unique(scene.block_id)) - sum(BLOCKS.values())},
                         "searches": SEARCHES, "reported_search": REPORTED, "order": ORDER,
                         "circuit": "H on each of 50 qubits, then exp(i sqrt(gamma) [sum x_j Z_j + beta sum x_j x_(j+1) Z_j Z_(j+1)]); "
                                    "beta = 0 (product) or 0.5 (chain). Exact contraction, no state vector, no shots, no hardware."},
               "published": {task: {"table": TASKS[task]["table"], "values": {key: {"mean": mean, "std": std} for key, (mean, std) in values.items()}}
                             for task, values in PUBLISHED.items()},
               "tasks": {}}
    for task, spec in TASKS.items():
        runs = {search: {model: [] for model in ORDER} for search in SEARCHES}
        for seed in SEEDS:
            pixels, blocks = separated_split(scene.labels, scene.block_id, spec["classes"], spec["per_class"], np.random.default_rng(seed))
            ranked = largest_variance(scene.cube[np.isin(scene.block_id, np.concatenate([blocks["train"], blocks["validation"]]))], BANDS)
            scaler = StandardScaler().fit(scene.cube[pixels["train"]][:, ranked])
            x = {name: scaler.transform(scene.cube[index][:, ranked]).astype(np.float64) for name, index in pixels.items()}
            y = {name: scene.labels[index] for name, index in pixels.items()}
            for search, grids in SEARCHES.items():
                for model in ORDER:
                    runs[search][model].append((run_kernel if model in KERNELS else run_classical)(model, x, y, grids))
            print(task, "draw", seed, {model: round(runs[REPORTED][model][-1]["test"], 1) for model in ORDER}, round(time.time() - start), "s", flush=True)

        def summarize(search):
            test = {model: [run["test"] for run in runs[search][model]] for model in ORDER}
            return {"runs": runs[search],
                    "summary": {model: {"mean": float(np.mean(test[model])), "std": float(np.std(test[model], ddof=1)), "values": test[model],
                                        "chosen_at_an_edge_of_the_grid": int(sum(run["at_edge"] for run in runs[search][model]))} for model in ORDER},
                    "differences": {f"{a}_minus_{b}": paired(test[a], test[b]) for a, b in PAIRS}}

        payload["tasks"][task] = {"classes": [NAMES[c] for c in spec["classes"]], "per_class": spec["per_class"], **summarize(REPORTED),
                                  "other_searches": {search: summarize(search) for search in SEARCHES if search != REPORTED}}
        for search in SEARCHES:
            print(task, search, {model: f"{block['mean']:.1f} +- {block['std']:.1f}" for model, block in summarize(search)["summary"].items()}, flush=True)
    payload["seconds"] = time.time() - start
    save_json(RESULTS / "published_task.json", payload)


if __name__ == "__main__":
    main()
