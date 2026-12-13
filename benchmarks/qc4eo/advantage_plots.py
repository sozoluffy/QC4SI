"""Panels of the capacity, generalization, and quantum-advantage figures.

Both tracks save the same structure (``<scene>_advantage.json`` and ``eurosat_advantage.json``),
so their figures are assembled from the panels here. Each function draws one panel from that
structure and nothing else; the figure modules decide which panels go where.

Colours follow ``plotting.FAMILY``: grey for classical models, blue for gate models, light blue
for tensor networks, red for annealing formulations. Families are also told apart by marker.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

from . import plotting as P

SHORT = {
    "svm_all_bands": "SVM, all bands", "svm_reduced": "SVM, 8 features", "mlp_reduced": "MLP, 8 features",
    "rff_control": "Random Fourier features", "tt_mlp_rank4": "Tensor-train MLP", "mps_classifier": "Matrix product state",
    "mlp_dense": "Dense MLP, all bands", "svm_ensemble_exact": "SVM ensemble, exact solver", "coreset_exact_svm": "Coreset SVM, exact solver",
    "greedy_band_selection": "Greedy band selection",
    "quantum_kernel_product": "Quantum kernel, no entanglement", "quantum_kernel_zz": "Quantum kernel, ZZ",
    "quantum_extreme_learning": "Quantum extreme learning", "circuit_classifier": "Circuit classifier",
    "qubo_svm_ensemble": "QUBO SVM ensemble", "coreset_qubo_svm": "Coreset QUBO SVM", "qubo_band_selection": "QUBO band selection",
    "qboost": "QBoost", "logistic": "Logistic regression, 512 features", "transfer_control": "Transfer, classical bottleneck",
    "readout_control": "Logistic regression, 16 bits", "cnn_control": "CNN, classical layer", "random_filter_control": "Random filters + CNN",
    "tt_mlp": "Tensor-train MLP", "quantum_transfer": "Quantum transfer learning", "readout_circuit": "Readout circuit, 17 qubits",
    "hybrid_cnn_product": "CNN + 4 qubits, no entanglement", "hybrid_cnn_entangled": "CNN + 4 qubits, entangling",
    "quanvolution": "Quanvolution + CNN",
}
FAMILY_MARKER = {"classical": "o", "gate": "s", "inspired": "^", "annealing": "D"}
STATUS = {  # one training size of one reference model: what is printed, and the fill
    "matched": ("as good,\nno slower", "#b9b9b9"),
    "quality": ("as good,\nbut slower", "#dedede"),
    "open": ("undecided", "#f6f6f6"),
    "ahead": ("ahead", "#4393c3"),
}


def size_verdict(entry, size):
    """The rows of the paired comparison at one training size, read together.

    ``matched``: some comparator is as good as the reference model (within the tolerance of it, or
    better by any amount) and costs no more classical seconds than the model's classical part.
    ``quality``: some comparator is as good but costs more, so the device's run time would decide.
    ``ahead``: every comparator is behind by more than the tolerance. ``open``: the paired tests
    decide neither way. The saved status of the first case is MATCHED whether the comparator is level
    with the model or far ahead of it.
    """
    rows = [next(r for r in rows if str(r["size"]) == str(size)) for rows in entry["per_model"].values()]
    statuses = [r["status"] for r in rows]
    if "MATCHED" in statuses:
        return "matched"
    if "MATCHED_QUALITY_HIGHER_CLASSICAL_COST" in statuses:
        return "quality"
    if statuses and all(s == "REFERENCE_BETTER_BEYOND_EPSILON" for s in statuses):
        return "ahead"
    return "open"


def sizes(data):
    """The training sizes of a result file, as its string keys in increasing order."""
    return sorted(next(iter(data["runs"].values())), key=int)


def family(data, key):
    return data["models"][key]["family"]


def mean_std(values):
    return float(np.mean(values)), float(np.std(values))


def criterion(data, key, size, field):
    """Mean and spread over the diagnostic draws of one scalar of a model's record."""
    return mean_std([entry[field] for entry in data["criteria"][key][size]])


def with_criteria(data, size):
    return [key for key in data["criteria"] if data["criteria"][key][size]]


def family_legend(data, keys, extra=()):
    present = {family(data, key) for key in keys}
    return [Line2D([], [], linestyle="none", marker=FAMILY_MARKER[f], color=P.FAMILY[f], markeredgecolor=P.SURFACE, markersize=8,
                   label=P.FAMILY_LABEL[f]) for f in P.FAMILY if f in present] + list(extra)


def _open(colour="#4d4d4d", label=""):
    return Line2D([], [], linestyle="none", marker="o", markerfacecolor=P.SURFACE, markeredgecolor=colour, markeredgewidth=1.6, markersize=7, label=label)


def _filled(colour="#4d4d4d", label=""):
    return Line2D([], [], linestyle="none", marker="o", color=colour, markeredgecolor=P.SURFACE, markersize=8, label=label)


# ----------------------------------------------------------------------------
# Capacity
# ----------------------------------------------------------------------------
def capacity_dots(ax, data, size, order=None):
    """Effective dimension of each read-out as a share of its parameters (filled), and its ridge degrees of freedom (open)."""
    keys = order or sorted(with_criteria(data, size), key=lambda k: criterion(data, k, size, "normalized_effective_dimension")[0])
    rows = []
    for key in keys:
        value, spread = criterion(data, key, size, "normalized_effective_dimension")
        share = np.mean([c["effective_degrees_of_freedom"] / c["feature_count"] for c in data["criteria"][key][size]])
        rows.append((SHORT[key], family(data, key), value, spread, float(share)))
    P.dumbbell(ax, rows, "Share of the read-out's parameters", low=-0.17, high=1.12, fmt="{:.2f}")
    return keys


def capacity_scatter(ax, data, size, quality, ylabel, named=()):
    """Effective dimension against accuracy on unseen data: one point per model."""
    for key in with_criteria(data, size):
        x, _ = criterion(data, key, size, "normalized_effective_dimension")
        y, spread = mean_std(data["runs"][key][size][quality])
        f = family(data, key)
        ax.errorbar(x, y, yerr=spread, fmt="none", ecolor=P.TEXT_SECONDARY, elinewidth=0.9, capsize=2, zorder=2)
        ax.scatter(x, y, s=58, marker=FAMILY_MARKER[f], color=P.FAMILY[f], edgecolor=P.SURFACE, linewidth=1.2, zorder=3)
        if key in named:  # labels alternate above and below their point, so that neighbours do not collide
            below = list(named).index(key) % 2
            ax.annotate(SHORT[key], (x, y), xytext=(6, -12 if below else 6), textcoords="offset points", fontsize=7.6,
                        color=P.TEXT_SECONDARY, zorder=4)
    ax.set_xlim(-0.04, 1.08)
    ax.set_xlabel("Effective dimension / parameters of the read-out")
    ax.set_ylabel(ylabel)


def fisher_curves(ax, data):
    """Effective dimension of the two trainable networks against the number of data, with a bootstrap band."""
    for k, key in enumerate(("circuit_classifier", "mlp_reduced")):
        entry = data["fisher"]["models"][key]
        colour = P.FAMILY[family(data, key)]
        ax.fill_between(entry["data_counts"], entry["low"], entry["high"], color=colour, alpha=0.18, linewidth=0, zorder=2)
        ax.plot(entry["data_counts"], entry["normalized"], color=colour, marker=P.MARKERS[k], markeredgecolor=P.SURFACE, markeredgewidth=1.1,
                label=f"{SHORT[key]} ({entry['parameters']} parameters)", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Number of data n in the definition")
    ax.set_ylabel("Effective dimension / parameters")
    ax.legend(loc="lower right")


# ----------------------------------------------------------------------------
# Generalization
# ----------------------------------------------------------------------------
def accuracy_dots(ax, data, size, seen, near, far, xlabel, order=None, low=None):
    """Three accuracies per model: on its training data (tick), on unseen data of the same kind (open), and far from it (filled)."""
    runs = data["runs"]
    keys = order or sorted(runs, key=lambda k: np.mean(runs[k][size][far]))
    rows = [(SHORT[key], family(data, key), *mean_std(runs[key][size][far]), float(np.mean(runs[key][size][near]))) for key in keys]
    P.dumbbell(ax, rows, xlabel, low=low, high=103)
    for y, key in enumerate(keys):
        trained = float(np.mean(runs[key][size][seen]))
        ax.plot([np.mean(runs[key][size][near]), trained], [y, y], color=P.GRID, linewidth=1.2, zorder=1)
        ax.scatter(trained, y, marker="|", s=110, color=P.FAMILY[family(data, key)], linewidth=1.8, zorder=3)
    return keys


def learning_curves(ax, data, quality, keys, ylabel, xlabel, title=""):
    """Accuracy on unseen data against the number of labels, mean and spread over the training draws."""
    steps = sizes(data)
    series = [(SHORT[key], [np.mean(data["runs"][key][s][quality]) for s in steps], [np.std(data["runs"][key][s][quality]) for s in steps])
              for key in keys]
    P.lines(ax, [int(s) for s in steps], series, xlabel, ylabel, title, logx=True, legend="lower right")
    ax.set_xticks([int(s) for s in steps], steps)
    ax.minorticks_off()
    ax.legend(loc="lower right", fontsize=7.8)


def alignment_dots(ax, data, size, order=None):
    """Kernel-target alignment (filled) and the share of the labels in the ten leading directions of the kernel (open)."""
    keys = order or sorted(with_criteria(data, size), key=lambda k: criterion(data, k, size, "kernel_target_alignment")[0])
    rows = [(SHORT[key], family(data, key), *criterion(data, key, size, "kernel_target_alignment"),
             float(np.mean([c["cumulative_power_top"]["10"] for c in data["criteria"][key][size]]))) for key in keys]
    P.dumbbell(ax, rows, "Alignment with the labels", low=-0.17, high=1.08, fmt="{:.2f}")
    return keys


def complexity_curves(ax, data, size, keys):
    """Model complexity s_K against its training-error term as the regularization grows, both as a share of the rows."""
    for k, key in enumerate(keys):
        curves = [entry["complexity_curve"] for entry in data["criteria"][key][size]]
        x = np.clip(np.mean([c["training_share"] for c in curves], 0), 1e-7, None)
        y = np.clip(np.mean([c["s_k_share"] for c in curves], 0), 1e-7, None)
        ax.plot(x, y, color=P.SERIES[k], marker=P.MARKERS[k], markeredgecolor=P.SURFACE, markeredgewidth=1.1, label=SHORT[key], zorder=3)
    ax.axhline(1.0, color=P.NEUTRAL, linewidth=1.3, linestyle=(0, (5, 3)), zorder=2, label="The identity kernel, which only memorizes")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training-error term / N")
    ax.set_ylabel("Model complexity s_K / N")
    ax.legend(loc="lower left", fontsize=7.8)


# ----------------------------------------------------------------------------
# The case for a quantum advantage
# ----------------------------------------------------------------------------
def geometry_lines(ax, data, reference, candidates):
    """g(reference || candidate) / sqrt(N) against N. An open marker means the training-error term is above the paper's bound."""
    declared = data["protocol"]["declared"]
    rows_seen = set()
    for k, key in enumerate(candidates):
        x, y, bounded = [], [], []
        for size in sizes(data):
            rows = [row for draw in data["geometry"][size] for row in draw if row["reference"] == reference and row["candidate"] == key]
            if not rows:
                continue
            x.append(np.mean([row["subset_rows"] for row in rows]))
            rows_seen.add(int(round(x[-1])))
            y.append(np.mean([row["g_reference_vs_candidate"] / row["sqrt_rows"] for row in rows]))
            bounded.append(np.mean([row["g_tra_reference_vs_candidate"] for row in rows]) <= declared["max_training_error"])
        ax.plot(x, y, color=P.SERIES[k], linewidth=1.6, zorder=2)
        for px, py, ok in zip(x, y, bounded):
            ax.scatter(px, py, s=46, marker=P.MARKERS[k], facecolor=P.SERIES[k] if ok else P.SURFACE, edgecolor=P.SERIES[k], linewidth=1.5, zorder=3)
        ax.plot([], [], color=P.SERIES[k], marker=P.MARKERS[k], markeredgecolor=P.SURFACE, label=SHORT[key])
    ax.axhline(declared["g_threshold_share_of_sqrt_rows"], color=P.NEUTRAL, linewidth=1.3, linestyle=(0, (5, 3)), zorder=1)
    ax.axhline(1.0, color=P.NEUTRAL, linewidth=1.0, linestyle=(0, (1, 2)), zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks, labels = sorted(rows_seen), []
    for n in ticks:  # a tick within a tenth of the labelled one before it stays unlabelled
        labels.append("" if labels and n < 1.1 * max(m for m, text in zip(ticks, labels) if text) else f"{n:,}")
    ax.set_xticks(ticks, labels)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Training rows N")
    ax.set_ylabel("Geometric difference g / sqrt(N)")
    if len(candidates) > 4:  # many lines: make room for the legend above them
        ax.set_ylim(top=ax.get_ylim()[1] * 14)
        ax.legend(loc="upper center", ncol=2, fontsize=7.6)
    else:
        ax.legend(loc="best", fontsize=7.8)


def hardest_comparator(entry):
    """Per size: the paired difference against the comparator that leaves the reference the smallest lead."""
    out = []
    for size in entry["sizes_evaluated"]:
        rows = [next(r for r in rows if r["size"] == size) for rows in entry["per_model"].values()]
        rows = [r for r in rows if r.get("mean") is not None]
        if rows:
            out.append(min(rows, key=lambda r: r["mean"]))
    return out


def paired_differences(ax, comparisons, keys, xlabel, ylabel):
    """Reference minus its strongest comparator, with a 95% interval, against the declared tolerance."""
    epsilon = None
    for k, key in enumerate(keys):
        entry = comparisons[key]
        epsilon = entry["accuracy_epsilon"]
        rows = hardest_comparator(entry)
        x = P.dodge([float(r["size"]) for r in rows], k, len(keys), logx=True, step=0.022)
        ax.errorbar(x, [r["mean"] for r in rows], yerr=[r["ci95_half_width"] or 0.0 for r in rows], color=P.SERIES[k], marker=P.MARKERS[k],
                    markeredgecolor=P.SURFACE, markeredgewidth=1.1, capsize=2.5, elinewidth=1, label=SHORT[key], zorder=3)
    ax.axhspan(-epsilon, epsilon, color="#000000", alpha=0.06, linewidth=0, zorder=1)
    ax.axhline(0.0, color=P.NEUTRAL, linewidth=1.2, zorder=2)
    ax.set_xscale("log")
    ticks = [float(s) for s in comparisons[keys[0]]["sizes_evaluated"]]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=7.8)


def frontier_steps(ax, data, groups, xlabel, ylabel):
    """Fewest labels at which the best classical model and the best quantum model of a group reach each accuracy target."""
    series = [("classical", "Best classical model", P.FAMILY["classical"], "o", next(iter(groups)))]
    series += [("qml", label, colour, marker, group) for group, (label, colour, marker) in groups.items()]
    ticks = data["frontiers"][next(iter(groups))][0]["resources"]
    missing = ticks[-1] * 2.2
    for k, (side, label, colour, marker, group) in enumerate(series):
        targets = [f["quality_target"] for f in data["frontiers"][group]]
        hits = [f["observed"][side] for f in data["frontiers"][group]]
        x = np.array(targets) + (k - (len(series) - 1) / 2) * 0.9
        reached = [h is not None for h in hits]
        y = [h["resource"] if h else missing for h in hits]
        ax.plot(x[reached], np.array(y)[reached], color=colour, marker=marker, markeredgecolor=P.SURFACE, markeredgewidth=1.1, label=label, zorder=3)
        ax.scatter(x[~np.array(reached)], np.array(y)[~np.array(reached)], marker="x", s=46, color=colour, linewidth=1.8, zorder=3)
    ax.set_yscale("log")
    ax.set_yticks(ticks + [missing], [f"{t:,}" for t in ticks] + ["not reached"])
    ax.minorticks_off()
    ax.set_ylim(ticks[0] / 1.5, missing * 1.5)
    ax.set_xticks([f["quality_target"] for f in data["frontiers"][next(iter(groups))]])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", fontsize=7.8)


def seconds_dots(ax, data, size, keys):
    """Per quantum model: its classical seconds (filled), its simulated circuit work (open), and its cheapest comparator (grey)."""
    runs = data["runs"]
    total = lambda key: float(np.mean(runs[key][size]["fit_s"]) + np.mean(runs[key][size]["predict_s"]))
    circuit = lambda key: float(np.mean(runs[key][size]["quantum_fit_s"]) + np.mean(runs[key][size]["quantum_predict_s"]))
    floor = 1e-3
    for y, key in enumerate(keys):
        colour = P.FAMILY[family(data, key)]
        own, simulated = max(total(key) - circuit(key), floor), max(circuit(key), floor)
        other = max(min(total(c) for c in data["models"][key]["comparators"]), floor)
        ax.plot([min(own, simulated, other), max(own, simulated, other)], [y, y], color=P.GRID, linewidth=2.4, zorder=1)
        ax.scatter(simulated, y, s=48, facecolor=P.SURFACE, edgecolor=colour, linewidth=1.7, zorder=3)
        ax.scatter(own, y, s=56, color=colour, edgecolor=P.SURFACE, linewidth=1.3, zorder=4)
        ax.scatter(other, y, s=56, marker="o", color=P.FAMILY["classical"], edgecolor=P.SURFACE, linewidth=1.3, zorder=4)
    ax.set_xscale("log")
    ax.set_yticks(range(len(keys)), [SHORT[key] for key in keys])
    ax.tick_params(axis="y", labelcolor=P.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(keys) - 0.3)
    ax.set_xlabel("Seconds for the fit and the predictions")


def seconds_handles():
    return [_filled(P.FAMILY["gate"], "Quantum model: its classical seconds"), _open(P.FAMILY["gate"], "Quantum model: simulated circuit work"),
            _filled(P.FAMILY["classical"], "Its cheapest classical comparator, in full")]


def verdict_table(ax, comparisons, keys, column_label):
    """What the paired comparison says of each reference model at each training size."""
    steps = comparisons[keys[0]]["sizes_evaluated"]
    codes = list(STATUS)
    grid = np.array([[codes.index(size_verdict(comparisons[key], size)) for size in steps] for key in keys])
    ax.imshow(grid, cmap=ListedColormap([STATUS[c][1] for c in codes]), vmin=-0.5, vmax=len(codes) - 0.5, aspect="auto")
    for (i, j), code in np.ndenumerate(grid):
        label, fill = STATUS[codes[code]]
        ax.text(j, i, label, ha="center", va="center", fontsize=8.6 if "\n" not in label else 7.4, color=P.ink(fill), linespacing=1.0)
    ax.set_xticks(range(len(steps)), [str(s) for s in steps])
    ax.set_yticks(range(len(keys)), [SHORT[key] for key in keys])
    ax.tick_params(axis="both", labelcolor=P.TEXT, length=0)
    ax.set_xticks(np.arange(-0.5, len(steps)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(keys)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=P.SURFACE, linewidth=1.6)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(column_label)


def verdict_handles():
    meaning = {"matched": "A classical comparator is as good (within the tolerance, or better) and its run costs no more than the model's classical part",
               "quality": "A classical comparator is as good, but its run costs more classical seconds: a device's run time would decide",
               "open": "Undecided: the paired tests settle neither",
               "ahead": "The model is ahead of every comparator by more than the tolerance"}
    return [Patch(facecolor=STATUS[code][1], edgecolor="#b5b5b5", linewidth=0.6, label=text) for code, text in meaning.items()]
