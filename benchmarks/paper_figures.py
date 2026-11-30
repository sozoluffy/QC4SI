"""Figures that only the paper uses, drawn from saved results.

    python benchmarks/paper_figures.py

The paper (``report/paper.tex``) reuses figures of ``benchmarks/results/`` where they fit a page.
The ten figures of the capacity and advantage study do not: each holds three or four rows of
panels for three scenes and is drawn about 20 inches wide, so its lettering is unreadable at the
width of a page. This script draws the panels the paper discusses again, at the size of a page,
without a title inside the image (the caption says what a figure shows) and with the symbols
written as in the text. Nothing new is computed: the panels are the functions of
``qc4eo/advantage_plots.py``, fed with the same ``<scene>_advantage.json`` files.

The figures are written to ``report/figures/``. They show no result that is not also in a figure
of ``benchmarks/results/hyperspectral/plots/advantage_*.png``.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from qc4eo import advantage_plots as AP
from qc4eo import plotting as P

ROOT = pathlib.Path(__file__).resolve().parent
from qc4eo.layout import Results  # noqa: E402
RESULTS = Results(ROOT / "results" / "hyperspectral")
OUT = ROOT.parent / "report" / "figures"
SCENES = ("indian_pines", "pavia_u", "salinas")
# Lettering for a figure drawn 9.9 inches wide and printed 6.3 inches wide: about 7.5 points on the page.
PAGE = {"font.size": 11.5, "axes.labelsize": 11.5, "axes.titlesize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10.5}
PANEL = 3.3  # width of a panel in inches


def load():
    found = {}
    for name in SCENES:
        path = RESULTS / f"{name}_advantage.json"
        if path.exists():
            found[name] = json.loads(path.read_text(encoding="utf-8"))
    return found


def grid(rows, columns, height):
    fig, axes = plt.subplots(rows, columns, figsize=(PANEL * columns, height * rows), squeeze=False)
    return fig, axes


NAMES = {  # the names the paper uses for the models that these figures single out
    "svm_all_bands": "RBF kernel, all bands", "svm_reduced": "RBF kernel, 8 inputs", "rff_control": "Random Fourier features",
    "quantum_kernel_product": "Quantum kernel, no entanglement", "quantum_kernel_zz": "Quantum kernel, ZZ feature map",
    "quantum_extreme_learning": "Quantum extreme learning", "circuit_classifier": "Circuit classifier",
}


def series(keys):
    """Legend entries for models drawn as lines in the order of ``keys``."""
    return [Line2D([], [], color=P.SERIES[k], marker=P.MARKERS[k], markeredgecolor=P.SURFACE, label=NAMES[key]) for k, key in enumerate(keys)]


def drop_legend(ax):
    if ax.get_legend():
        ax.get_legend().remove()


def capacity(results, top):
    """Capacity against held-out accuracy, and the two networks that are trainable throughout."""
    tagged = ("quantum_kernel_product", "svm_reduced", "quantum_kernel_zz")  # the three kernels on the same eight inputs: 1, 2, 3
    fig, axes = grid(2, len(results), 3.0)
    for j, data in enumerate(results.values()):
        AP.capacity_scatter(axes[0, j], data, top, "held_out", "Overall accuracy,\nheld-out blocks (%)" if j == 0 else "")
        for k, key in enumerate(tagged):  # a number beside the point: to its left for the first, whose point is at the edge
            x, _ = AP.criterion(data, key, top, "normalized_effective_dimension")
            y, _ = AP.mean_std(data["runs"][key][top]["held_out"])
            axes[0, j].annotate(str(k + 1), (x, y), xytext=(-9 if k == 0 else 9, 0), textcoords="offset points", fontsize=10.5, fontweight="bold",
                                color=P.TEXT, ha="center", va="center", zorder=5, bbox={"facecolor": P.SURFACE, "edgecolor": "none", "pad": 0.6})
        axes[0, j].set_xlabel(r"$d_{\mathrm{eff}}/d$ of the read-out")
        axes[0, j].set_title(data["scene"])
        AP.fisher_curves(axes[1, j], data)
        drop_legend(axes[1, j])
        axes[1, j].set_xlabel(r"Number of data $n$")
        axes[1, j].set_ylabel(r"$d_{\mathrm{eff}}/d$ of the network" if j == 0 else "")
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    first = next(iter(results.values()))
    number = lambda k, key: Line2D([], [], linestyle="none", marker=f"${k + 1}$", color=P.TEXT, markersize=9, label=NAMES[key])
    handles = AP.family_legend(first, AP.with_criteria(first, top)) + [number(k, key) for k, key in enumerate(tagged)] + [
        Line2D([], [], color=P.FAMILY["gate"], marker=P.MARKERS[0], markeredgecolor=P.SURFACE, label="Bottom: circuit classifier"),
        Line2D([], [], color=P.FAMILY["classical"], marker=P.MARKERS[1], markeredgecolor=P.SURFACE, label="Bottom: MLP with as many parameters")]
    P.finish(fig, OUT / "capacity.png", layout=False, legend=handles, ncol=3)


def complexity(results, top):
    """Model complexity against its training-error term, as the regularization grows along each curve."""
    kernels = ["svm_all_bands", "svm_reduced", "rff_control", "quantum_kernel_product", "quantum_kernel_zz", "quantum_extreme_learning"]
    fig, axes = grid(1, len(results), 3.3)
    for j, data in enumerate(results.values()):
        AP.complexity_curves(axes[0, j], data, top, kernels)
        drop_legend(axes[0, j])
        axes[0, j].set_xlabel(r"Training-error term $/\,N$")
        axes[0, j].set_ylabel(r"Model complexity $s_K/N$" if j == 0 else "")
        axes[0, j].set_title(data["scene"])
    fig.tight_layout(w_pad=1.2)
    handles = series(kernels) + [Line2D([], [], color=P.NEUTRAL, linewidth=1.3, linestyle=(0, (5, 3)), label="Identity kernel")]
    P.finish(fig, OUT / "complexity.png", layout=False, legend=handles, ncol=3)


def advantage(results, top):
    """The geometric difference from an RBF kernel, and held-out accuracy against the strongest classical comparator."""
    first = next(iter(results.values()))
    gate = [key for key, model in first["models"].items() if model["group"] == "gate"]
    declared = first["protocol"]["declared"]
    fig, axes = grid(2, len(results), 3.1)
    for j, data in enumerate(results.values()):
        AP.geometry_lines(axes[0, j], data, "svm_reduced", gate)
        drop_legend(axes[0, j])
        ticks = [int(t) for t in axes[0, j].get_xticks()]  # in a panel this narrow, a tick within a third of the largest stays unlabelled
        axes[0, j].set_xticks(ticks, ["" if t != ticks[-1] and t > ticks[-1] / 1.34 else f"{t:,}" for t in ticks])
        axes[0, j].set_xlabel(r"Training pixels $N$")
        axes[0, j].set_ylabel(r"Geometric difference $g/\sqrt{N}$" if j == 0 else "")
        axes[0, j].set_title(data["scene"])
        AP.paired_differences(axes[1, j], data["quality_comparisons"], gate, "Training pixels per class",
                              "Gate-based model minus its\nstrongest comparator (points)" if j == 0 else "")
        drop_legend(axes[1, j])
    fig.tight_layout(w_pad=1.2, h_pad=1.6)
    handles = series(gate) + [
        Line2D([], [], color=P.NEUTRAL, linewidth=1.3, linestyle=(0, (5, 3)), label=rf"Top: $g = {declared['g_threshold_share_of_sqrt_rows']:g}\,\sqrt{{N}}$"),
        Line2D([], [], color=P.NEUTRAL, linewidth=1.0, linestyle=(0, (1, 2)), label=r"Top: $g = \sqrt{N}$"),
        AP._open(P.TEXT_SECONDARY, "Top: training-error term above its bound"),
        Patch(facecolor="#000000", alpha=0.06, label=f"Bottom: tolerance of {declared['accuracy_epsilon']:g} points")]
    P.finish(fig, OUT / "advantage.png", layout=False, legend=handles, ncol=2)


# Short names for the chart of the paper's opening: the model on the left of its row, its classical counterpart on the right.
MODEL = {
    "quantum_kernel_product": "Quantum kernel, no entanglement", "quantum_kernel_zz": "Quantum kernel, ZZ feature map",
    "quantum_extreme_learning": "Quantum extreme learning", "circuit_classifier": "Circuit classifier",
    "quantum_transfer": "Quantum transfer learning", "readout_circuit": "Readout-qubit circuit, 17 qubits",
    "hybrid_cnn_product": "CNN + 4 qubits, no entanglement", "hybrid_cnn_entangled": "CNN + 4 qubits, entangling",
    "quanvolution": "Quanvolution, then a CNN", "qubo_svm_ensemble": "QUBO SVM ensemble", "coreset_qubo_svm": "Weighted QUBO SVM on a coreset",
    "qubo_band_selection": "QUBO band selection", "qboost": "QBoost", "tt_mlp_rank4": "Tensor-train MLP, all bands",
    "mps_classifier": "Matrix product state classifier", "tt_mlp": "Tensor-train MLP, backbone features",
}
COUNTERPART = {
    "svm_reduced": "RBF kernel, same inputs", "rff_control": "random Fourier features", "mlp_reduced": "MLP of equal size",
    "transfer_control": "classical layer, same width", "readout_control": "logistic regression, same bits",
    "cnn_control": "same CNN, classical layer", "random_filter_control": "random classical filters",
    "svm_ensemble_exact": "exact SVM solver", "coreset_exact_svm": "exact SVM solver", "greedy_band_selection": "greedy selection",
    "adaboost": "AdaBoost", "mlp_dense": "MLP without compression", "logistic": "logistic regression",
}
GROUPS = (("gate", "Gate-based models"), ("annealing", "Annealing formulations"), ("inspired", "Tensor networks"))
VERDICT = {"level": ("#5f5f5f", "Level with its classical counterpart"), "behind": (P.WRONG, "Behind its classical counterpart"),
           "ahead": ("#2166ac", "Ahead of its classical counterpart")}


def counterparts():
    """Every quantum, annealing, and tensor-network model against the classical model it is paired with.

    One row per model and one mark per dataset: the accuracy of the model minus that of its counterpart with a 95%
    interval, as ``make_latex.counterpart_comparisons`` reads them from the result files of the study with ten draws.
    """
    import numpy as np

    import make_latex as L

    comparisons = L.counterpart_comparisons()
    datasets = list(dict.fromkeys(c["dataset"] for c in comparisons))
    marker = {name: P.MARKERS[k] for k, name in enumerate(datasets)}
    rows = {}
    for c in comparisons:
        rows.setdefault((c["family"], c["key"], c["counterpart_key"]), []).append(c)
    groups = []
    for family, title in GROUPS:  # by family, the model that does best against its counterpart first
        chosen = sorted(((key, marks) for key, marks in rows.items() if key[0] == family), key=lambda item: -np.mean([c["mean"] for c in item[1]]))
        if chosen:
            groups.append((title, chosen))
    units = sum(len(chosen) for _, chosen in groups) + 0.9 * len(groups)
    fig, ax = plt.subplots(figsize=(8.4, 0.43 * units + 1.0))
    y, ticks, labels = 0.0, [], []
    for title, chosen in groups:
        ax.text(-0.015, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11, fontweight="bold", color=P.TEXT)
        y -= 0.9
        for (family, key, other), marks in chosen:
            ax.axhline(y, color=P.GRID, linewidth=0.7, zorder=0)
            for k, c in enumerate(sorted(marks, key=lambda c: datasets.index(c["dataset"]))):
                offset = (k - (len(marks) - 1) / 2) * 0.15
                colour = VERDICT[c["verdict"]][0]
                ax.errorbar(c["mean"], y - offset, xerr=c["half"], fmt="none", ecolor=colour, elinewidth=1.1, capsize=2, zorder=2)
                ax.scatter(c["mean"], y - offset, s=34, marker=marker[c["dataset"]], color=colour, edgecolor=P.SURFACE, linewidth=0.8, zorder=3)
            ax.annotate("vs. " + COUNTERPART.get(other, other), (1.015, y), xycoords=("axes fraction", "data"), ha="left", va="center",
                        fontsize=9.5, color=P.TEXT_SECONDARY, annotation_clip=False)
            ticks.append(y)
            labels.append(MODEL.get(key, key))
            y -= 1.0
    ax.axvline(0.0, color=P.TEXT_SECONDARY, linewidth=1.1, zorder=1)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", labelcolor=P.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xlabel("Accuracy of the model minus accuracy of its classical counterpart (points)")
    ax.text(0.0, 1.012, "← classical counterpart better  ", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=10,
            color=P.TEXT_SECONDARY)
    ax.text(0.0, 1.012, "  model better →", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=10, color=P.TEXT_SECONDARY)
    fig.tight_layout()
    handles = [Line2D([], [], linestyle="none", marker="o", color=colour, markeredgecolor=P.SURFACE, markersize=8, label=text) for colour, text in VERDICT.values()]
    handles += [Line2D([], [], linestyle="none", marker=marker[name], color=P.NEUTRAL, markeredgecolor=P.SURFACE, markersize=7.5, label=name) for name in datasets]
    P.finish(fig, OUT / "counterparts.png", layout=False, legend=handles, ncol=3)


# The two pairs of maps of the Berlin scene, three classes, in which a quantum model is above its classical counterpart:
# the pair with the largest lead, and the model that is first of all models of the task. (quantum, classical, their names)
AHEAD = (("quanvolution", "random_filter_control", "CNN on quanvolution\nfilters", "The same CNN on random\nclassical filters"),
         ("hybrid_cnn_product", "cnn_control", "CNN with a four-qubit\nlayer", "The same CNN with a\nclassical layer"))


def ahead():
    """Maps of the Berlin scene for the two pairs of ``AHEAD``, beside the reference, and where one model of a pair is right more often.

    The counts are those of ``make_latex.ahead_counts``, which the text of the paper quotes.
    """
    import sys

    import numpy as np

    import make_latex as L

    sys.path.insert(0, str(ROOT / "eo"))
    import figures_eo as E

    ahead_counts = L.ahead_counts
    if tuple(pair[:2] for pair in AHEAD) != L.AHEAD_PAIRS:
        raise SystemExit("the pairs of the figure are not the pairs that the text of the paper quotes")
    eo = Results(ROOT / "results" / "eo")
    saved, reference = np.load(eo / "berlin_three_maps.npz"), np.load(eo / "berlin_three_osm.npz")["reference"].ravel()
    data, scores = json.loads((eo / "eurosat_three.json").read_text()), json.loads((eo / "eurosat_three_osm.json").read_text())["methods"]
    grid, classes = tuple(saved["grid"]), data["classes"]
    scene, _ = E.C.load_scene()
    colours = [{"Rest": P.OTHER_COVER}.get(name) or P.LAND_COVER[name] for name in classes]
    tints = colours[:2] + [None]  # rest stays clear
    better, worse = "#2166ac", P.WRONG
    fig, axes = plt.subplots(len(AHEAD), 4, figsize=(9.9, 2.95 * len(AHEAD)), layout="compressed")
    for row, (quantum, classical, name, other) in zip(axes, AHEAD):
        of_quantum, of_classical = ahead_counts(saved, reference, quantum, classical)
        score = lambda key: (f"{scores[key]['balanced_agreement']:.1f}%" if scores[key]["training_runs"] == 1 else
                             f"{scores[key]['balanced_agreement']:.1f} ± {scores[key]['balanced_agreement_std']:.1f}%")
        E.tint(row[0], scene, reference.reshape(grid) + 1, [E.DIMMED] + tints, "Reference")
        E.tint(row[1], scene, saved[quantum].reshape(grid), tints, f"{name}\nmean recall {score(quantum)}")
        E.tint(row[2], scene, saved[classical].reshape(grid), tints, f"{other}\nmean recall {score(classical)}")
        only = np.where(reference < 0, 3, np.where(of_quantum > of_classical, 1, np.where(of_classical > of_quantum, 2, 0)))
        E.tint(row[3], scene, only.reshape(grid), [None, (better, 0.85), (worse, 0.85), E.DIMMED],
               f"Right more often:\nquantum model {(only == 1).sum()} patches,\nclassical {(only == 2).sum()} patches")
        for ax in row:
            ax.title.set_fontsize(10.5)
    handles = [Patch(facecolor=colours[0], label="Industrial"), Patch(facecolor=colours[1], label="Residential"),
               Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6, label="Clear: rest"),
               Patch(facecolor=E.UNSCORED, label="Dimmed: not a reference patch"),
               Patch(facecolor=better, label="Right panels: the quantum model has the correct class more often"),
               Patch(facecolor=worse, label="Right panels: its classical counterpart has")]
    P.finish(fig, OUT / "ahead.jpg", legend=handles, ncol=3, fontsize=9.5, handlelength=1.1, columnspacing=1.6)


def main():
    P.setup()
    results = load()
    if not results:
        raise SystemExit("no <scene>_advantage.json in benchmarks/results/hyperspectral")
    top = AP.sizes(next(iter(results.values())))[-1]
    with plt.rc_context(PAGE):
        capacity(results, top)
        complexity(results, top)
        advantage(results, top)
    with plt.rc_context({"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 10}):
        counterparts()
    if (ROOT / "data" / "scene").exists():  # the maps are drawn over the Sentinel-2 image, which is a download
        ahead()
    print("drew", ", ".join(sorted(p.name for p in OUT.iterdir() if p.suffix in (".png", ".jpg"))), "in", OUT)


if __name__ == "__main__":
    main()
