"""Every figure of the hyperspectral track, drawn from saved results.

    python benchmarks/hyperspectral/figures.py

Nothing is trained here: the figures read the JSON and array files written by the
benchmark scripts, so they can be restyled without re-running anything. Results of
all scripts, including the follow-up experiments, appear in the same figures.
Colours follow the one convention of ``qc4eo/plotting.py``.

Every figure of error maps exists twice: as flat maps (``*.png``), and with the same errors
tinted over the false-colour image (``*_overlay.jpg``), so that a mistake can be read against
the ground it was made on.
"""
from __future__ import annotations

import json
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, NullLocator

from common import RESULTS, Scene, StandardScene
from qc4eo import plotting as P

SCENES = {"pavia_u": "Pavia University", "indian_pines": "Indian Pines"}
ERRORS = P.error_cmap()


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def arrays(name):
    path = RESULTS / name
    return dict(np.load(path)) if path.exists() else None


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def outline_training_blocks(ax, scene, colour):
    blocks = scene.image(scene.block_id)
    for block in scene.train_blocks:
        rows, cols = np.where(blocks == block)
        ax.add_patch(Rectangle((cols.min() - 0.5, rows.min() - 0.5), np.ptp(cols) + 1, np.ptp(rows) + 1,
                               fill=False, edgecolor=colour, linewidth=0.8))


def panel_grid(scene, panels, columns=None, width=None, title_lines=3):
    """Image panels sized to the scene: eight narrow columns for a tall scene, five for a square one."""
    tall = scene.height > 1.4 * scene.width
    return P.panel_grid(panels, columns or (8 if tall else 5), width or (1.95 if tall else 2.6), scene.height / scene.width, title_lines)


show = P.panel


def class_handles(classes):
    colours = P.class_colours(len(classes))
    return [Patch(facecolor=P.BACKGROUND, label="Unlabelled")] + [Patch(facecolor=c, label=n) for c, n in zip(colours, classes)]


def error_handles(extra="", overlay=False):
    handles = P.error_handles()
    if overlay:
        handles.append(Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6, label="Clear: pixel not scored"))
    if extra:
        handles.append(Line2D([], [], color="#9a9a9a" if overlay else P.TEXT_SECONDARY, linewidth=0.9,
                              label=extra.replace("Training block", "Training block (outlined in white)") if overlay else extra))
    return handles


def error_panel(ax, scene, prediction, index, title, overlay=False, blocks=True):
    """Where a prediction is right and wrong: as a flat map, or as tints over the false-colour image."""
    state = error_image(scene, prediction, index)
    if overlay:
        show(ax, scene.rgb, title)
        P.overlay(ax, state, [None, (P.CORRECT, 0.62), (P.WRONG, 0.92)])
    else:
        show(ax, state, title, cmap=ERRORS, vmin=-0.5, vmax=2.5)
    if blocks:
        outline_training_blocks(ax, scene, "#ffffff" if overlay else P.TEXT_SECONDARY)


MAP_LEGEND = {"fontsize": 8.5, "handlelength": 1.1, "columnspacing": 1.1}


def error_image(scene, prediction, index=None):
    """0 where there is no label (or outside ``index``), 1 where the prediction is right, 2 where it is wrong."""
    state = np.zeros(len(scene.labels), dtype=int)
    where = np.flatnonzero(scene.labels > 0) if index is None else index
    values = prediction[where] if len(prediction) == len(scene.labels) else prediction
    state[where] = np.where(values == scene.labels[where], 1, 2)
    return scene.image(state)


def accuracy(scene, prediction, index):
    values = prediction[index] if len(prediction) == len(scene.labels) else prediction
    return 100.0 * float((values == scene.labels[index]).mean())


# ----------------------------------------------------------------------------
# The thirteen methods on held-out blocks
# ----------------------------------------------------------------------------
def base_figures(name):
    data, maps = load(f"{name}.json"), arrays(f"{name}_maps.npz")
    if data is None or maps is None:
        return
    scene, records = Scene(name), data["methods"]
    order = sorted(records, key=lambda k: records[k]["held_out"]["overall_accuracy"]["mean"])
    best_first = order[::-1]
    held = lambda k: records[k]["held_out"]["overall_accuracy"]

    rows = [(records[k]["label"], records[k]["family"], held(k)["mean"], held(k)["std"],
             records[k]["in_region"]["overall_accuracy"]["mean"]) for k in order]
    fig, ax = plt.subplots(figsize=(8.8, 0.4 * len(rows) + 1.9))
    P.dumbbell(ax, rows, "Overall accuracy (%)")
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY, label="Held-out blocks (mean of 3 draws, bar = 1 s.d.)"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY,
                    markeredgewidth=1.6, label="Training blocks, unseen pixels")]
    P.finish(fig, RESULTS / f"{name}_summary.png", ncol=2, legend=marks + P.family_handles([r[1] for r in rows]),
             title=f"{scene.title}: accuracy on held-out blocks and on unseen pixels of the training blocks")

    table = np.array([records[k]["held_out"]["per_class_accuracy"] for k in best_first])
    fig, ax = plt.subplots(figsize=(1.02 * scene.num_classes + 4.2, 0.4 * len(best_first) + 1.7))
    image = P.heat_table(ax, table, [records[k]["label"] for k in best_first], scene.classes, low=0, high=100, fmt="{:.0f}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    P.colourbar(fig, image, ax, "Accuracy (%)", fraction=0.025, pad=0.015)
    P.finish(fig, RESULTS / f"{name}_per_class.png", title=f"{scene.title}: held-out accuracy by class (%), best method on top")

    cmap = P.class_cmap(scene.num_classes)
    limits = {"cmap": cmap, "vmin": -0.5, "vmax": scene.num_classes + 0.5}
    fig, axes, wrap = panel_grid(scene, len(best_first) + 2)
    caption = lambda k: wrap(f"{records[k]['short'].replace(chr(10), ' ')}\n{held(k)['mean']:.1f}% held-out")
    show(axes[0], scene.rgb, "False colour,\ntraining blocks")
    outline_training_blocks(axes[0], scene, "#ffffff")
    show(axes[1], scene.image(scene.labels), "Ground truth,\nlabelled pixels", **limits)
    for ax, key in zip(axes[2:], best_first):
        show(ax, scene.image(maps[key]), caption(key), **limits)
    P.finish(fig, RESULTS / f"{name}_maps.png", layout={"h_pad": 1.8}, legend=class_handles(scene.classes), ncol=min(10, scene.num_classes + 1),
             title=f"{scene.title}: land cover predicted for the whole scene by each method (training draw 0)", **MAP_LEGEND)

    for overlay in (False, True):
        fig, axes, wrap = panel_grid(scene, len(best_first) + 1)
        show(axes[0], scene.rgb, "False colour,\ntraining blocks")
        outline_training_blocks(axes[0], scene, "#ffffff")
        for ax, key in zip(axes[1:], best_first):
            error_panel(ax, scene, maps[key], None, caption(key), overlay)
        P.finish(fig, RESULTS / (f"{name}_errors_overlay.jpg" if overlay else f"{name}_errors.png"), layout={"h_pad": 1.8}, ncol=4 if overlay else 3,
                 fontsize=9, legend=error_handles("Training block; everything outside was never seen in training", overlay),
                 title=f"{scene.title}: where each method is wrong, on every labelled pixel (training draw 0)"
                       + (", drawn on the false-colour image" if overlay else ""))


# ----------------------------------------------------------------------------
# Focused experiments
# ----------------------------------------------------------------------------
def experiment_figures(name):
    data = load(f"{name}_experiments.json")
    if data is None:
        return
    title = SCENES[name]
    if "bands" in data:
        d = data["bands"]
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.3))
        series = [(label, values, d.get("held_out_accuracy_std", {}).get(label)) for label, values in d["held_out_accuracy"].items()]
        P.lines(left, d["bands_kept"], series, "Number of bands kept", "Held-out overall accuracy (%)",
              f"{title}: accuracy of an SVM on the selected bands", reference=("All bands", d["all_bands_accuracy"]))
        relevance = np.array(d["example"]["relevance"])
        right.plot(np.arange(len(relevance)), relevance, color=P.NEUTRAL, linewidth=1.5, label="Relevance I(band; class)")
        top = relevance.max()
        right.scatter(d["example"]["qubo"], np.full(12, 1.10 * top), color=P.SERIES[0], s=44, marker="v", label="12 bands chosen by the QUBO")
        right.scatter(d["example"]["top"], np.full(12, 1.20 * top), color=P.SERIES[1], s=44, marker="v", label="12 most relevant bands")
        right.set_xlabel("Spectral band index")
        right.set_ylabel("Mutual information (nats)")
        right.set_title("The redundancy term spreads the choice across the spectrum")
        right.set_ylim(top=1.27 * top)
        right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, columnspacing=1.2, handletextpad=0.5)
        fig.tight_layout()
        P.save(fig, RESULTS / f"{name}_band_selection.png")
    if "coresets" in data:
        d = data["coresets"]
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        series = [("Weighted coreset, QUBO SVM", d["weighted_coreset_accuracy"], d.get("weighted_coreset_accuracy_std")),
                  ("Uniform subset, QUBO SVM", d["uniform_subset_accuracy"], d.get("uniform_subset_accuracy_std"))]
        P.lines(ax, d["pixels_per_class"], series, "Training pixels kept per class", "Held-out overall accuracy (%)",
              f"{title}: SVMs trained as QUBOs on a reduced training set",
              reference=("Classical SVM on all 100 pixels per class", d["classical_svm_full_training_set"]))
        ax.set_xticks(d["pixels_per_class"])
        fig.tight_layout()
        P.save(fig, RESULTS / f"{name}_coreset.png")
    if "kernels" in data:
        d = data["kernels"]
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.3))
        series = [(label, values, d.get("held_out_accuracy_std", {}).get(label)) for label, values in d["held_out_accuracy"].items()]
        P.lines(left, d["qubits"], series, "Number of qubits (= PCA features)", "Held-out overall accuracy (%)",
              f"{title}: kernel SVMs on the same features", legend="lower center")
        left.set_xticks(d["qubits"])
        spread = {k: v for k, v in d["kernel_value_std"].items() if k != "qubits"}
        for k, (label, values) in enumerate(spread.items()):
            right.plot(d["kernel_value_std"]["qubits"], values, color=P.SERIES[k], marker=P.MARKERS[k], markeredgecolor=P.SURFACE,
                       markeredgewidth=1.1, label=label)
        right.set_yscale("log")
        right.set_xticks(d["kernel_value_std"]["qubits"])
        right.set_xlabel("Number of qubits")
        right.set_ylabel("Std. dev. of kernel values between pixels")
        right.set_title("Kernel values concentrate as qubits are added")
        right.legend(loc="lower left")
        fig.tight_layout()
        P.save(fig, RESULTS / f"{name}_quantum_kernels.png")
    if "tensor_train" in data:
        d = data["tensor_train"]
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        for k, (label, part) in enumerate((("Tensor-train layer, 64 hidden units, rank 1 to 16", d["tensor_train"]),
                                           ("Dense layer, 1 to 64 hidden units", d["dense"]))):
            ax.errorbar(part["first_layer_parameters"], part["held_out_accuracy"], yerr=part.get("held_out_accuracy_std"),
                        color=(P.FAMILY["inspired"], P.FAMILY["classical"])[k], marker=P.MARKERS[k], markeredgecolor=P.SURFACE,
                        markeredgewidth=1.1, capsize=2.5, elinewidth=1, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Parameters in the first layer")
        ax.set_ylabel("Held-out overall accuracy (%)")
        ax.set_title(f"{title}: accuracy against first-layer size")
        ax.legend(loc="lower right")
        fig.tight_layout()
        P.save(fig, RESULTS / f"{name}_tensor_train.png")


def theory_and_labels(name):
    data = load(f"{name}_best.json")
    if data is None:
        return
    title = SCENES[name]
    if "theory" in data:
        th = data["theory"]
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.4))
        colours = {"rbf8": P.FAMILY["classical"], "product": P.SERIES[2], "zz": P.SERIES[0]}
        names = {"rbf8": "Classical RBF kernel, 8 PCA inputs", "product": "Quantum kernel, no entanglement", "zz": "Quantum kernel, ZZ feature map"}
        shapes = {"spectral": "o", "spatial": "s"}
        for r in th["kernels"]:
            left.scatter(r["alignment"], r["in_region_accuracy"], s=84, color=colours[r["kernel"]], marker=shapes[r["variant"]],
                         edgecolor=P.SURFACE, linewidth=1.4, zorder=3)
        handles = [Line2D([], [], marker="o", linestyle="", markersize=8, color=colours[k], label=names[k]) for k in colours]
        handles += [Line2D([], [], marker=shapes[v], linestyle="", markersize=8, color=P.TEXT_SECONDARY, label=text)
                    for v, text in (("spectral", "Spectra"), ("spatial", "Spatial-spectral features"))]
        left.set_xlabel("Kernel-target alignment on the training pixels (no test labels used)")
        left.set_ylabel("Accuracy on unseen pixels of the training blocks (%)")
        left.set_title(f"{title}: kernel-target alignment against accuracy")
        left.legend(handles=handles, loc="upper left")
        groups = [("Real labels", th["real_labels_same_600_pixels"]),
                  ("Labels engineered\nfor the quantum kernel", th["engineered_labels"]["quantum"]),
                  ("Labels engineered\nfor the classical kernel", th["engineered_labels"]["classical"])]
        width = 0.34
        for offset, key, colour, label in ((-width / 2, "quantum_kernel_accuracy", P.SERIES[0], "Quantum kernel (ZZ feature map)"),
                                           (width / 2, "classical_kernel_accuracy", P.FAMILY["classical"], "Classical RBF kernel")):
            values, errors = [g[1][key]["mean"] for g in groups], [g[1][key]["std"] for g in groups]
            bars = right.bar(np.arange(3) + offset, values, width * 0.9, yerr=errors, color=colour, label=label,
                             error_kw={"ecolor": P.TEXT_SECONDARY, "elinewidth": 1, "capsize": 2.5})
            for bar, value, error in zip(bars, values, errors):
                right.text(bar.get_x() + bar.get_width() / 2, value + error + 2.0, f"{value:.0f}", ha="center", fontsize=9)
        right.set_xticks(range(3), [g[0] for g in groups])
        right.tick_params(axis="x", labelcolor=P.TEXT)
        right.grid(axis="x", visible=False)
        right.set_ylim(0, 118)
        right.set_ylabel("Test accuracy (%), 600 pixels, 5 random splits")
        right.set_title("Same pixels, different labels: where each kernel wins")
        right.legend(loc="upper center", ncol=2)
        fig.tight_layout()
        P.save(fig, RESULTS / f"{name}_theory.png")
    if "low_data" in data:
        d = data["low_data"]
        fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.4))
        for k, model in enumerate(d["held_out_accuracy"]):
            for ax, key in ((left, "held_out_accuracy"), (right, "generalization_gap")):
                number = lambda values: np.array([np.nan if v is None else v for v in values], dtype=float)
                spread = number(d[key + "_std"][model]) if key + "_std" in d else None
                at = d["pixels_per_class"] if spread is None else P.dodge(d["pixels_per_class"], k, len(d["held_out_accuracy"]), logx=True)
                ax.errorbar(at, number(d[key][model]), yerr=spread, color=P.SERIES[k], marker=P.MARKERS[k],
                            markeredgecolor=P.SURFACE, markeredgewidth=1.1, capsize=2.5, elinewidth=1, label=model)
        for ax in (left, right):
            ax.set_xscale("log")
            ax.set_xticks(d["pixels_per_class"], [str(s) for s in d["pixels_per_class"]])
            ax.minorticks_off()
            ax.set_xlabel("Training pixels per class")
        left.set_ylabel("Held-out overall accuracy (%)")
        left.set_title(f"{title}: accuracy against number of labels")
        right.set_ylabel("Training accuracy minus accuracy on unseen pixels (points)")
        right.set_title("Generalization gap")
        right.legend(loc="upper right")
        fig.tight_layout()
        P.save(fig, RESULTS / f"{name}_low_data.png")


# ----------------------------------------------------------------------------
# Feature engineering: one table per scene with every model and feature set
# ----------------------------------------------------------------------------
FEATURE_COLUMNS = [("spectra", "Spectra"), ("normalized", "Unit-norm\nspectra"), ("context", "+ context,\n5 and 9 px"),
                   ("multiscale", "+ mean and std,\n5 to 27 px"), ("morphology", "+ morphological\nprofiles"),
                   ("local", "Local means, size\nset by validation")]
FEATURE_ROWS = [
    ("svm", "SVM (RBF), all inputs"), ("tt", "Tensor-train MLP (rank 4), all inputs"),
    ("product_all", "Quantum kernel, product state, all inputs"), ("chain_all", "Quantum kernel, entangling chain, all inputs"),
    ("rbf_all", "RBF kernel, all inputs (matched control)"),
    ("rbf_pca", "RBF kernel, 8 PCA inputs"), ("zz_pca", "Quantum kernel (ZZ), 8 PCA inputs"),
    ("product_pca", "Quantum kernel (no entanglement), 8 PCA inputs"),
    ("rbf_lda", "RBF kernel, 8 discriminant inputs"), ("zz_lda", "Quantum kernel (ZZ), 8 discriminant inputs"),
    ("zz_aligned", "Quantum kernel (ZZ), alignment-trained scales"),
]
GROUP_BREAKS = (5, 8)  # after the all-input rows, and after the PCA rows


def feature_cells(name, protocol):
    """Mean accuracy for every (model, feature set) that was run, gathered from all result files."""
    cells = {}
    study, best = load(f"{name}_features.json"), load(f"{name}_best.json")
    if best and "accuracy" in best:
        rename_v = {"spectral": "spectra", "normalized": "normalized", "spatial": "context"}
        rename_m = {"svm": "svm", "tt": "tt", "rbf8": "rbf_pca", "zz": "zz_pca", "product": "product_pca"}
        for variant, models in best["accuracy"]["overall_accuracy"][protocol].items():
            for model, stat in models.items():
                cells[(rename_m[model], rename_v[variant])] = stat["mean"]
    if study:
        for key, stat in study["ladder"][protocol].items():
            kind, model = key.split("/")
            cells[(model, kind)] = stat["mean"]
    if name == "indian_pines":
        local, full = load("indian_pines_local_context.json"), load("full_input_kernel.json")
        if local:
            cells[("svm", "local")] = local["protocols"][protocol]["selected_score"]["mean"]
        if full:
            column = "local" if protocol == "blocks" else "morphology"
            for model, row in (("product", "product_all"), ("chain", "chain_all"), ("rbf", "rbf_all")):
                cells[(row, column)] = full["protocols"][protocol]["summary"][model]["mean"]
    return cells


def feature_table(name):
    study = load(f"{name}_features.json")
    if study is None:
        return
    panels = {p: feature_cells(name, p) for p in ("blocks", "random_10")}
    rows = [r for r in FEATURE_ROWS if any((r[0], c[0]) in cells for cells in panels.values() for c in FEATURE_COLUMNS)]
    columns = [c for c in FEATURE_COLUMNS if any((r[0], c[0]) in cells for cells in panels.values() for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(2.0 * len(columns) + 5.2, 0.43 * len(rows) + 2.3), sharey=True)
    titles = {"blocks": f"Held-out blocks, 100 training pixels per class ({study['classes']['blocks']} classes)",
              "random_10": f"Random pixels, 10% for training ({study['classes']['random_10']} classes)"}
    for ax, protocol in zip(axes, panels):
        grid = np.array([[panels[protocol].get((r[0], c[0]), np.nan) for c in columns] for r in rows])
        image = P.heat_table(ax, grid, [r[1] for r in rows], [c[1] for c in columns], low=40, high=100)
        ax.tick_params(axis="x", labelsize=8.4)
        ax.set_title(titles[protocol], fontsize=10)
        for after in GROUP_BREAKS:
            position = sum(1 for r in rows if FEATURE_ROWS.index(r) < after) - 0.5
            if 0 < position < len(rows) - 0.5:
                ax.axhline(position, color=P.TEXT_SECONDARY, linewidth=0.9)
    fig.tight_layout(w_pad=0.6)
    P.colourbar(fig, image, axes, "Overall accuracy (%)", fraction=0.018, pad=0.012)
    P.finish(fig, RESULTS / f"{name}_features.png", layout=False, title=f"{SCENES[name]}: overall accuracy (%) of every model on every feature set")


def levers(name):
    """Held-out blocks: what each step adds, with all experiments in one chart."""
    study, base = load(f"{name}_features.json"), load(f"{name}.json")
    if study is None:
        return
    ladder, lever = study["ladder"]["blocks"], study["levers"]["blocks"]
    stat = lambda d: (d["mean"], d["std"])
    rows = [("SVM (RBF), spectra", "classical", *stat(ladder["spectra/svm"])),
            ("SVM (RBF), all engineered features", "classical", *stat(ladder["morphology/svm"])),
            ("   with class scores smoothed over 7 × 7 pixels", "classical", *stat(lever["smoothing/svm"])),
            ("   with the unseen region aligned to the training region", "classical", *stat(lever["coral/svm"]))]
    if name == "indian_pines":
        local, full = load("indian_pines_local_context.json"), load("full_input_kernel.json")
        if local:
            rows.append(("SVM (RBF), 3 × 3 means chosen by block-grouped validation", "classical", *stat(local["protocols"]["blocks"]["selected_score"])))
        if full:
            summary = full["protocols"]["blocks"]["summary"]
            rows += [("RBF kernel, all bands in 3 × 3 means", "classical", *stat(summary["rbf"])),
                     ("Quantum kernel, product state, all bands in 3 × 3 means", "gate", *stat(summary["product"])),
                     ("Quantum kernel, entangling chain, all bands in 3 × 3 means", "gate", *stat(summary["chain"]))]
        bilateral = load("indian_pines_bilateral_vote.json")
        if bilateral:
            s = bilateral["protocols"]["blocks"]["summary"]
            rows.append(("SVM + edge-aware voting, 3 × 3 means", "classical", s["selected_mean"], s["selected_std"]))
        selftrain = load("indian_pines_self_training.json")
        if selftrain:
            s = selftrain["protocols"]["blocks"]["summary"]["overall_accuracy"]
            rows.append(("The same, validation-selected self-training", "classical", s["selected_mean"], s["selected_std"]))
        projected = load("indian_pines_projected.json")
        if projected:
            s = projected["protocols"]["blocks"]["summary"]
            rows += [("Projected chain quantum kernel, 3 × 3 means", "gate", *stat(s["chain_projection"])),
                     ("RBF control, matched 3 × 3 means", "classical", *stat(s["raw_rbf"]))]
        deep = load("indian_pines_deep_projected_blocks.json")
        if deep:
            rows += [(f"Projected chain, {d} layers (no closed form), 3 × 3 means", "gate", *stat(deep["summary"][f"depth_{d}"]))
                     for d in deep["depths"] if d > 1]
        shot = load("indian_pines_shot_aware.json")
        if shot:
            s = shot["protocols"]["blocks"]["summary"]
            rows += [("Projected chain, ideal-selected, 10,000 shots", "gate",
                      s["ideal_selection"]["overall_accuracy_mean"], s["ideal_selection"]["overall_accuracy_training_draw_std"]),
                     ("Projected chain, shot-aware selection, 10,000 shots", "gate",
                      s["shot_aware"]["overall_accuracy_mean"], s["shot_aware"]["overall_accuracy_training_draw_std"])]
        partitions = load("indian_pines_bilateral_partitions.json")
        if partitions:
            for seed, d in partitions["partitions"].items():
                s = d["summary"]
                rows += [(f"Alternative partition {seed}: SVM", "classical", s["baseline_mean"], s["baseline_std"]),
                         (f"Alternative partition {seed}: SVM + edge-aware voting", "classical", s["selected_mean"], s["selected_std"])]
    rows += [("RBF kernel, 8 discriminant inputs, spectra", "classical", *stat(ladder["spectra/rbf_lda"])),
             ("RBF kernel, 8 discriminant inputs, all features", "classical", *stat(ladder["morphology/rbf_lda"])),
             ("   with the unseen region aligned to the training region", "classical", *stat(lever["coral/rbf_lda"]))]
    if name == "pavia_u":
        nested, ensemble = load("pavia_nested.json"), load("pavia_ensemble.json")
        if nested:
            rows.append(("   the same, every step tuned inside nested spatial folds", "classical", *stat(nested["protocols"]["blocks"]["summary"])))
        if ensemble:
            rows.append(("   the same, five-member bootstrap ensemble", "classical", *stat(ensemble["protocols"]["blocks"]["ensemble"])))
        shifted = load("pavia_label_shift.json")
        if shifted:
            s = shifted["protocols"]["blocks"]
            rows += [("Calibrated SVM with aligned features", "classical", *stat(s["calibrated"])),
                     ("The same, validation-selected prior correction", "classical", *stat(s["selected"]))]
        transfer = load("pavia_bilateral_transfer.json")
        if transfer:
            s = transfer["summary"]["overall_accuracy"]
            rows += [("Pavia transfer: paired SVM", "classical", s["baseline_mean"], s["baseline_std"]),
                     ("Pavia transfer: SVM + edge-aware voting", "classical", s["selected_mean"], s["selected_std"])]
    rows += [("Quantum kernel (ZZ), 8 discriminant inputs, spectra", "gate", *stat(ladder["spectra/zz_lda"])),
             ("Quantum kernel (ZZ), alignment-trained scales, spectra", "gate", *stat(ladder["spectra/zz_aligned"])),
             ("Quantum kernel (ZZ), 8 discriminant inputs, all features", "gate", *stat(ladder["morphology/zz_lda"])),
             ("Quantum kernel (ZZ), alignment-trained scales, all features", "gate", *stat(ladder["morphology/zz_aligned"])),
             ("   with the unseen region aligned to the training region", "gate", *stat(lever["coral/zz_lda"]))]
    if base:
        rows.append(("Tensor-train MLP (rank 4), spectra", "inspired", *stat(base["methods"]["tt_mlp_rank4"]["held_out"]["overall_accuracy"])))
        rows.append(("Tensor-train MLP (rank 4), all engineered features", "inspired", *stat(ladder["morphology/tt"])))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 0.36 * len(rows) + 1.7))
    P.dumbbell(ax, [(label, family, value, spread, None) for label, family, value, spread in rows], "Overall accuracy on held-out blocks (%)",
               high=min(100.5, max(value + spread for _, _, value, spread in rows) + 5))
    reference = ladder["spectra/svm"]["mean"]
    ax.axvline(reference, color=P.NEUTRAL, linewidth=1.2, linestyle=(0, (5, 3)), zorder=0)
    ax.text(reference, len(rows) - 0.25, "SVM on spectra, original split", color=P.TEXT_SECONDARY, fontsize=8.5, ha="center", va="bottom")
    P.left_align_rows(ax)
    P.finish(fig, RESULTS / f"{name}_levers.png", legend=P.family_handles([r[1] for r in rows]), ncol=3,
             title=f"{SCENES[name]}, held-out blocks: what each step adds (mean of 3 draws, bar = 1 s.d.)")


def lever_errors(name):
    """Held-out blocks, training draw 0: error maps of the key configurations, follow-ups included."""
    maps = arrays(f"{name}_features_maps.npz")
    if maps is None:
        return
    scene = Scene(name)
    test = scene.test_index
    panels = [("SVM (RBF), spectra", maps["svm_spectra"], None), ("SVM (RBF), all engineered features", maps["svm_all"], None)]
    if name == "pavia_u":
        panels.append(("RBF kernel, 8 discriminant inputs, unseen region aligned", maps["rbf_lda_coral"], None))
        nested, ensemble = arrays("pavia_nested_maps.npz"), arrays("pavia_ensemble_maps.npz")
        if nested:
            panels.append(("The same, tuned inside nested spatial folds", nested["nested"], nested["test"]))
        if ensemble:
            panels.append(("Bootstrap ensemble (5 models)", ensemble["ensemble"], ensemble["test"]))
        shifted = arrays("pavia_label_shift_maps.npz")
        if shifted:
            panels.append(("Prior correction, selected by validation", shifted["selected"], shifted["test"]))
        transfer = arrays("pavia_bilateral_transfer_maps.npz")
        if transfer:
            panels.append(("SVM + edge-aware voting", transfer["selected"], transfer["test"]))
    else:
        local, full = arrays("indian_pines_local_maps.npz"), arrays("full_input_maps_blocks.npz")
        if local:
            panels.append(("SVM (RBF), 3\u00a0×\u00a03 means chosen by validation", local["selected"], None))
        if full:
            panels.append(("Quantum kernel, entangling chain, all bands in 3\u00a0×\u00a03 means", full["chain"], full["test"]))
            panels.append(("RBF kernel, all bands in 3\u00a0×\u00a03 means (matched control)", full["rbf"], full["test"]))
        bilateral = arrays("indian_pines_bilateral_maps.npz")
        if bilateral:
            panels.append(("SVM + edge-aware voting", bilateral["selected"], None))
        projected = arrays("projected_maps_blocks.npz")
        if projected:
            panels.append(("Projected chain kernel", projected["chain_projection"], projected["test"]))
        deep = arrays("deep_projected_maps_blocks.npz")
        if deep:
            deepest = max(int(key.split("_")[1]) for key in deep if key.startswith("depth_"))
            panels.append((f"Projected chain kernel, {deepest} layers (no closed form)", deep[f"depth_{deepest}"], deep["test"]))
        shot = arrays("shot_aware_maps_blocks.npz")
        if shot:
            panels += [("Projected chain, ideal selection, 10,000 shots", shot["ideal_selection"], shot["test"]),
                       ("Projected chain, shot-aware selection, 10,000 shots", shot["shot_aware"], shot["test"])]
    panels.append(("Quantum kernel (ZZ), alignment-trained scales, all features", maps["zz_aligned"], None))
    for overlay in (False, True):
        fig, axes, wrap = panel_grid(scene, len(panels) + 1, columns=min(5, len(panels) + 1), width=2.1 if scene.height > 1.4 * scene.width else 2.5,
                                     title_lines=4)
        show(axes[0], scene.rgb, "False colour, training blocks outlined")
        outline_training_blocks(axes[0], scene, "#ffffff")
        for ax, (label, prediction, index) in zip(axes[1:], panels):
            index = test if index is None else index
            error_panel(ax, scene, prediction, index, wrap(f"{label}\n{accuracy(scene, prediction, index):.1f}% held-out"), overlay)
        P.finish(fig, RESULTS / (f"{name}_lever_errors_overlay.jpg" if overlay else f"{name}_lever_errors.png"),
                 legend=error_handles("Training block (its pixels are not scored)", overlay), ncol=4 if overlay else 3, fontsize=9,
                 title=f"{scene.title}, held-out blocks: errors of the key configurations (training draw 0)"
                       + (", drawn on the false-colour image" if overlay else ""))


# ----------------------------------------------------------------------------
# Indian Pines on the standard sets, and spectral unmixing
# ----------------------------------------------------------------------------
def standard_split():
    data = load("indian_pines_standard.json")
    if data is None:
        return
    results, published = data["results"], data["published"]
    oa = lambda key: results[key]["overall_accuracy"]
    rows = [(f"Published: {k}", "published", v) for k, v in published.items() if k != "source"]
    rows += [("SVM (RBF), spectra", "classical", oa("spectra/svm")),
             ("SVM (RBF), all engineered features", "classical", oa("morphology/svm")),
             ("Tensor-train MLP, all engineered features", "inspired", oa("morphology/tt")),
             ("Quantum kernel (ZZ), 8 PCA inputs, spectra", "gate", oa("spectra/zz_pca")),
             ("Quantum kernel (ZZ), aligned scales, spectra", "gate", oa("spectra/zz_aligned")),
             ("Quantum kernel (ZZ), 8 PCA inputs, all features", "gate", oa("morphology/zz_pca"))]
    full, blocks = load("full_input_kernel.json"), load("block_kernel.json")
    if full:
        s = full["protocols"]["standard"]["summary"]
        rows += [("Quantum kernel, product state, all 197 inputs", "gate", s["product"]["mean"]),
                 ("Quantum kernel, entangling chain, all 197 inputs", "gate", s["chain"]["mean"]),
                 ("RBF kernel, all 197 inputs (matched control)", "classical", s["rbf"]["mean"])]
    projected = load("indian_pines_projected.json")
    if projected:
        s = projected["protocols"]["standard"]["summary"]
        rows += [("Projected chain quantum kernel, all inputs", "gate", s["chain_projection"]["mean"]),
                 ("RBF control, all inputs (nested tuning)", "classical", s["raw_rbf"]["mean"])]
    deep = load("indian_pines_deep_projected_standard.json")
    if deep:
        rows += [(f"Projected chain, {d} layers (no closed form), all inputs", "gate", deep["summary"][f"depth_{d}"]["mean"])
                 for d in deep["depths"] if d > 1]
    shot = load("indian_pines_shot_aware.json")
    if shot:
        s = shot["protocols"]["standard"]["summary"]["shot_aware"]
        rows.append(("Projected chain, 10,000 shots (3 measurement repeats)", "gate", s["overall_accuracy_mean"]))
    if blocks:
        s = blocks["protocols"]["standard"]["summary"]
        rows += [("Quantum kernel, four 8-qubit ZZ blocks, 32 PCA inputs", "gate", s["zz_32_additive"]["mean"]),
                 ("RBF kernel, 32 PCA inputs", "classical", s["rbf_32_unclipped"]["mean"])]
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(9.8, 0.37 * len(rows) + 1.9))
    ax.barh(range(len(rows)), [r[2] for r in rows], height=0.62, color=[P.FAMILY[r[1]] for r in rows])
    for i, r in enumerate(rows):
        ax.text(r[2] + 0.6, i, f"{r[2]:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=P.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(40, 103)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(f"Overall accuracy (%) on the {data['protocol']['test_pixels']:,} standard test pixels")
    P.finish(fig, RESULTS / "indian_pines_standard.png", legend=P.family_handles([r[1] for r in rows]), ncol=2,
             title=f"Indian Pines, standard sets ({data['protocol']['training_pixels']} training pixels, {data['protocol']['classes']} classes)")

    maps = arrays("indian_pines_standard_maps.npz")
    if maps is None:
        return
    scene = StandardScene()
    panels = [("SVM (RBF), spectra", maps["svm_spectra"], None), ("SVM (RBF), all engineered features", maps["svm_all"], None),
              ("ZZ kernel, 8 PCA inputs", maps["zz8_all"], None)]
    full_maps = arrays("full_input_maps_standard.npz")
    if full_maps:
        panels.append(("Chain kernel, 197 inputs", full_maps["chain"], full_maps["test"]))
    projected_maps = arrays("projected_maps_standard.npz")
    if projected_maps:
        panels.append(("Projected chain kernel", projected_maps["chain_projection"], projected_maps["test"]))
    deep_maps = arrays("deep_projected_maps_standard.npz")
    if deep_maps:
        deepest = max(int(key.split("_")[1]) for key in deep_maps if key.startswith("depth_"))
        panels.append((f"Projected chain, {deepest} layers", deep_maps[f"depth_{deepest}"], deep_maps["test"]))
    shot_maps = arrays("shot_aware_maps_standard.npz")
    if shot_maps:
        panels.append(("Projected chain, 10,000 shots", shot_maps["shot_aware"], shot_maps["test"]))
    split_maps(scene, scene.train_index, scene.test_index, panels, RESULTS / "indian_pines_standard_maps.png",
               "Indian Pines, standard sets: predictions on the test pixels (top) and where they are wrong (bottom)")


def split_maps(scene, train, test, panels, path, title):
    """A fixed training and test set: each model's prediction on the test pixels, and below it where that is wrong."""
    limits = {"cmap": P.class_cmap(scene.num_classes), "vmin": -0.5, "vmax": scene.num_classes + 0.5}

    def on(index, values):
        canvas = np.zeros(len(scene.labels), dtype=int)
        canvas[index] = values[index] if len(values) == len(scene.labels) else values
        return scene.image(canvas)

    columns = len(panels) + 2
    tall = scene.height > 1.4 * scene.width
    fig, axes, wrap = P.panel_grid(2 * columns, columns, 2.2 if tall else 2.55, scene.height / scene.width)
    axes = axes.reshape(2, columns)
    show(axes[0, 0], scene.rgb, "False colour")
    show(axes[0, 1], on(train, scene.labels), f"Training pixels ({len(train):,})", **limits)
    show(axes[1, 1], on(test, scene.labels), f"Test pixels ({len(test):,})", **limits)
    for column, (label, prediction, index) in enumerate(panels, start=2):
        index = test if index is None else index
        show(axes[0, column], on(index, prediction), wrap(f"{label}\n{accuracy(scene, prediction, index):.1f}%"), **limits)
        show(axes[1, column], error_image(scene, prediction, index), "Errors on the test pixels", cmap=ERRORS, vmin=-0.5, vmax=2.5)
    P.finish(fig, path, legend=error_handles(), ncol=2, fontsize=9, title=title)

    # The same errors on the false-colour image, one row.
    fig, axes, wrap = P.panel_grid(len(panels) + 1, len(panels) + 1, 2.2 if tall else 2.55, scene.height / scene.width)
    show(axes[0], scene.rgb, f"False colour\n{len(train):,} training pixels, {len(test):,} test pixels")
    for ax, (label, prediction, index) in zip(axes[1:], panels):
        index = test if index is None else index
        error_panel(ax, scene, prediction, index, wrap(f"{label}\n{accuracy(scene, prediction, index):.1f}%"), overlay=True, blocks=False)
    P.finish(fig, path.with_name(path.name.replace("_maps.png", "_errors_overlay.jpg")), legend=error_handles(overlay=True), ncol=3, fontsize=9,
             title=title.split(":")[0] + ": errors on the test pixels, drawn on the false-colour image")


def random_split_maps(name):
    """The literature's protocol, split 0: the same two-row figure as for the standard sets."""
    maps = arrays(f"{name}_random_maps.npz")
    if maps is None:
        return
    scene = Scene(name, min_pixels=0)
    panels = [("SVM (RBF), spectra", maps["svm_spectra"], None), ("SVM (RBF), all engineered features", maps["svm_all"], None),
              ("RBF kernel, 8 PCA inputs, all features", maps["rbf8_all"], None), ("Quantum kernel (ZZ), 8 PCA inputs, all features", maps["zz8_all"], None)]
    split_maps(scene, maps["train"], maps["test"], panels, RESULTS / f"{name}_random_maps.png",
               f"{scene.title}, 10% random training pixels: predictions on the test pixels (top) and where they are wrong (bottom)")


# ----------------------------------------------------------------------------
# Boosting: conventional algorithms, QBoost, and ensembles of small circuits
# ----------------------------------------------------------------------------
def boosting(name):
    data, base = load(f"{name}_boosting.json"), load(f"{name}.json")
    if data is None:
        return
    records = data["methods"]
    held = lambda r: r["held_out"]["overall_accuracy"]
    row = lambda r, label=None: (label or r["label"], r["family"], held(r)["mean"], held(r)["std"], r["in_region"]["overall_accuracy"]["mean"])
    rows = [row(r) for r in records.values()]
    references = {}
    if base:
        for key, label in (("qboost", "QBoost: stumps chosen by a QUBO, 12 selected bands"),
                           ("circuit_classifier", "One larger circuit (8 qubits, 3 layers), no ensemble"),
                           ("svm_reduced", "Reference: SVM (RBF), 8 PCA features"), ("svm_all_bands", "Reference: SVM (RBF), all bands")):
            if key in base["methods"]:
                rows.append(row(base["methods"][key], label))
                references[key] = held(base["methods"][key])["mean"]
    rows.sort(key=lambda r: r[2])

    fig, (left, right) = plt.subplots(1, 2, figsize=(15.0, 0.4 * len(rows) + 1.9), gridspec_kw={"width_ratios": (1.0, 0.8)})
    P.dumbbell(left, rows, "Overall accuracy (%)")
    left.set_title("Every ensemble after its last round")
    curves = [("adaboost_circuit_angles", "AdaBoost, 4-qubit circuits", P.FAMILY["gate"], "o"),
              ("bagged_circuit_angles", "Bagging, 4-qubit circuits (equal votes)", "#92c5de", "^"),
              ("adaboost_mlp4_angles", "AdaBoost, MLPs of equal read-out width", "#4d4d4d", "s"),
              ("bagged_mlp4_angles", "Bagging, MLPs of equal read-out width", "#a6a6a6", "D")]
    curves = [c for c in curves if c[0] in records]
    for k, (key, label, colour, marker) in enumerate(curves):
        r = records[key]
        right.errorbar(P.dodge(r["rounds"], k, len(curves), logx=True), r["held_out_by_round"]["mean"], yerr=r["held_out_by_round"]["std"],
                       color=colour, marker=marker, markeredgecolor=P.SURFACE, markeredgewidth=1.1, capsize=2.5, elinewidth=1, label=label, zorder=3)
    for key, label, colour in (("circuit_classifier", "One larger circuit (8 qubits, 3 layers)", P.FAMILY["gate"]),
                               ("svm_reduced", "SVM (RBF) on the same 8 features", P.NEUTRAL)):
        if key in references:
            right.axhline(references[key], color=colour, linewidth=1.3, linestyle=(0, (5, 3)), label=label, zorder=2)
    rounds = records[curves[0][0]]["rounds"]
    right.set_xscale("log")
    right.set_xticks(rounds, [str(r) for r in rounds])
    right.minorticks_off()
    right.set_xlabel("Weak learners in the ensemble (boosting rounds)")
    right.set_ylabel("Held-out overall accuracy (%)")
    right.set_title("Circuit and MLP ensembles as weak learners are added")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=2, columnspacing=1.4, handletextpad=0.6)
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY, label="Held-out blocks (mean of 3 draws, bar = 1 s.d.)"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY,
                    markeredgewidth=1.6, label="Training blocks, unseen pixels")]
    P.finish(fig, RESULTS / f"{name}_boosting.png", ncol=3, legend=marks + P.family_handles([r[1] for r in rows]),
             title=f"{SCENES[name]}: boosting on held-out blocks, from decision trees to four-qubit circuits")

    maps, base_maps = arrays(f"{name}_boosting_maps.npz"), arrays(f"{name}_maps.npz")
    if maps is None:
        return
    scene = Scene(name)
    panels = [(records[key]["label"], maps[key], held(records[key])["mean"]) for key in ("adaboost_tree_all", "gradient_boosting_all") if key in maps]
    if base and base_maps and "qboost" in base_maps:
        panels.append(("QBoost: stumps chosen by a QUBO, 12 selected bands", base_maps["qboost"], held(base["methods"]["qboost"])["mean"]))
    panels += [(records[key]["label"], maps[key], held(records[key])["mean"])
               for key in ("adaboost_mlp4_angles", "adaboost_circuit_angles", "bagged_mlp4_angles", "bagged_circuit_angles") if key in maps]
    panels = [(label.replace(": stumps chosen by a QUBO,", " (QUBO),").replace(", 8 PCA features", ""), prediction, mean)
              for label, prediction, mean in panels]
    tall = scene.height > 1.4 * scene.width
    narrow = lambda text: "\n".join(textwrap.fill(line, 19 if tall else 23, break_long_words=False) for line in text.split("\n"))
    limits = {"cmap": P.class_cmap(scene.num_classes), "vmin": -0.5, "vmax": scene.num_classes + 0.5}
    columns = len(panels) + 1
    fig, axes, _ = panel_grid(scene, 2 * columns, columns=columns, width=2.0 if tall else 2.3, title_lines=4)
    axes = axes.reshape(2, columns)
    show(axes[0, 0], scene.rgb, narrow("False colour, training blocks outlined"))
    outline_training_blocks(axes[0, 0], scene, "#ffffff")
    show(axes[1, 0], scene.image(scene.labels), narrow("Ground truth, labelled pixels"), **limits)
    for column, (label, prediction, mean) in enumerate(panels, start=1):
        show(axes[0, column], scene.image(prediction), narrow(f"{label}\n{mean:.1f}% held-out"), **limits)
        show(axes[1, column], error_image(scene, prediction), f"Errors of draw 0\n{accuracy(scene, prediction, scene.test_index):.1f}% held-out",
             cmap=ERRORS, vmin=-0.5, vmax=2.5)
        outline_training_blocks(axes[1, column], scene, P.TEXT_SECONDARY)
    P.finish(fig, RESULTS / f"{name}_boosting_maps.png", legend=error_handles("Training block; everything outside was never seen in training"),
             ncol=3, fontsize=9, title=f"{scene.title}: boosting and bagging ensembles (on 8 PCA features unless stated)\n"
                                       "Top: the map predicted in draw 0, with the mean held-out accuracy of 3 draws. Bottom: its errors on the labelled pixels.")

    # The same errors on the false-colour image, one row.
    fig, axes, _ = panel_grid(scene, columns, columns=columns, width=2.0 if tall else 2.3, title_lines=4)
    show(axes[0], scene.rgb, narrow("False colour, training blocks outlined"))
    outline_training_blocks(axes[0], scene, "#ffffff")
    for ax, (label, prediction, mean) in zip(axes[1:], panels):
        error_panel(ax, scene, prediction, None, narrow(f"{label}\n{accuracy(scene, prediction, scene.test_index):.1f}% held-out"), overlay=True)
    P.finish(fig, RESULTS / f"{name}_boosting_errors_overlay.jpg", ncol=4, fontsize=9,
             legend=error_handles("Training block; everything outside was never seen in training", overlay=True),
             title=f"{scene.title}: errors of the boosting and bagging ensembles in training draw 0, drawn on the false-colour image")


def unmixing():
    data, maps = load("unmixing.json"), arrays("unmixing.npz")
    if data is None or maps is None:
        return
    names, size = data["setup"]["endmembers"], int(round(data["setup"]["pixels"] ** 0.5))
    m = data["metrics"]
    columns = [("True abundance", maps["truth"], 1.0),
               (f"QUBO, simulated annealing\nRMSE {m['abundance_rmse_simulated_annealing']:.3f}", maps["annealed"], 1.0),
               (f"Constrained least squares\nRMSE {m['abundance_rmse_fully_constrained_least_squares']:.3f}", maps["classical"], 1.0),
               ("QUBO absolute error", np.abs(maps["annealed"] - maps["truth"]), 0.25)]
    fig, axes = plt.subplots(len(names), len(columns), figsize=(10.4, 9.8), layout="constrained")
    for row, name in enumerate(names):
        for col, (title, values, top) in enumerate(columns):
            image = axes[row, col].imshow(values[:, row].reshape(size, size), cmap=P.RDBU, vmin=0, vmax=top)
            P.image_axes(axes[row, col], title if row == 0 else "")
            axes[row, col].title.set_fontsize(9.5)
            if col == 0:
                axes[row, col].set_ylabel(name, color=P.TEXT, fontsize=10)
            if row == len(names) - 1 and col in (0, 3):
                P.colourbar(fig, image, axes[:, :3] if col == 0 else axes[:, 3], "Abundance (fraction of the pixel)" if col == 0 else "Absolute error",
                            orientation="horizontal", fraction=0.03, pad=0.03)
    P.finish(fig, RESULTS / "unmixing.png", layout=False,
             title=f"Spectral unmixing as a {data['setup']['qubo_variables']}-variable QUBO per pixel: recovered abundance maps")


def voting_figures(scene, stem, title, test, panels, blocks, which="training draw 0"):
    """One protocol of the edge-aware voting study: predicted maps, and the errors on the test pixels flat and as an overlay."""
    limits = {"cmap": P.class_cmap(scene.num_classes), "vmin": -0.5, "vmax": scene.num_classes + 0.5}
    fig, axes, wrap = panel_grid(scene, len(panels) + 2, columns=5, width=2.25, title_lines=4)
    show(axes[0], scene.rgb, "False-colour image")
    if blocks:
        outline_training_blocks(axes[0], scene, "#ffffff")
    show(axes[1], scene.image(scene.labels), "Reference labels", **limits)
    for ax, (name, pred) in zip(axes[2:], panels):
        displayed = pred.copy()
        if blocks:
            displayed[scene.train_region] = 0
        show(ax, scene.image(displayed), wrap(f"{name}\n{accuracy(scene, pred, test):.1f}% test"), **limits)
    names = getattr(scene, "classes", None) or [f"Class {i}" for i in range(1, scene.num_classes + 1)]
    handles = class_handles(names)
    handles[0].set_label("Unlabelled / not predicted")
    P.finish(fig, RESULTS / f"{stem}_maps.png", legend=handles, ncol=6, title=f"{title}: predictions ({which})", **MAP_LEGEND)
    for overlay in (False, True):
        fig, axes, wrap = panel_grid(scene, len(panels) + 1, columns=4, width=2.4, title_lines=4)
        show(axes[0], scene.rgb, "False-colour image")
        if blocks:
            outline_training_blocks(axes[0], scene, "#ffffff")
        for ax, (name, pred) in zip(axes[1:], panels):
            error_panel(ax, scene, pred, test, wrap(f"{name}\n{accuracy(scene, pred, test):.1f}% test"), overlay, blocks=blocks)
        suffix = "errors_overlay.jpg" if overlay else "errors.png"
        extra = "Training block (its pixels are not scored)" if blocks else ""
        P.finish(fig, RESULTS / f"{stem}_{suffix}", legend=error_handles(extra, overlay), ncol=4 if overlay else 3, fontsize=9,
                 title=f"{title}: errors on labeled test pixels ({which})")


def salinas():
    """Salinas scene: class predictions and paired errors for every tested method."""
    data, maps = load("salinas_transfer.json"), arrays("salinas_transfer_maps.npz")
    if data is None or maps is None:
        return
    from salinas_transfer import dataset

    for protocol, label in (("blocks", "held-out blocks"), ("random_10", "random 10%")):
        panels = [("SVM", maps[protocol + "_svm"]), ("SVM + voting", maps[protocol + "_voting"]),
                  ("Selected self-training", maps[protocol + "_self_training"])]
        voting_figures(dataset(protocol), f"salinas_{protocol}", f"Salinas, {label}", maps[protocol + "_test"], panels, protocol == "blocks")


def voting():
    """Edge-aware voting on the other scenes and protocols, in the layout of the Salinas figures, and one chart of all of them."""
    cases = [("indian_pines_bilateral_maps.npz", lambda: Scene("indian_pines"), "indian_pines_voting_blocks", "Indian Pines, held-out blocks", True, "baseline", "selected"),
             ("indian_pines_standard_voting_maps.npz", StandardScene, "indian_pines_voting_standard", "Indian Pines, standard sets", False, "svm", "voting"),
             ("pavia_bilateral_transfer_maps.npz", lambda: Scene("pavia_u"), "pavia_u_voting_blocks", "Pavia University, held-out blocks", True, "baseline", "selected"),
             ("pavia_bilateral_random_maps.npz", lambda: Scene("pavia_u", min_pixels=0), "pavia_u_voting_random_10", "Pavia University, random 10%", False, "baseline", "selected")]
    for file, scene, stem, title, blocks, before, after in cases:
        maps = arrays(file)
        if maps is not None:
            voting_figures(scene(), stem, title, maps["test"], [("SVM", maps[before]), ("SVM + voting", maps[after])], blocks,
                           "the one training set" if "standard" in stem else "training draw 0")

    # Every scene and protocol on which the vote was run: the SVM alone, and the same SVM with voting.
    rows = []
    add = lambda label, after, spread, before: rows.append((label, "classical", after, spread, before))
    indian, partitions, standard = load("indian_pines_bilateral_vote.json"), load("indian_pines_bilateral_partitions.json"), load("indian_pines_standard_voting.json")
    if indian:
        s = indian["protocols"]["blocks"]["summary"]
        add("Indian Pines, held-out blocks", s["selected_mean"], s["selected_std"], s["baseline_mean"])
    if partitions:
        for number, (key, part) in enumerate(partitions["partitions"].items(), start=2):
            s = part["summary"]
            add(f"Indian Pines, held-out blocks, partition {number}", s["selected_mean"], s["selected_std"], s["baseline_mean"])
    if indian:
        s = indian["protocols"]["random_10"]["summary"]
        add("Indian Pines, random 10%", s["selected_mean"], s["selected_std"], s["baseline_mean"])
    if standard:
        add("Indian Pines, standard sets (one training set)", standard["voting"]["overall_accuracy"], None, standard["svm"]["overall_accuracy"])
    for file, label in (("pavia_bilateral_transfer.json", "Pavia University, held-out blocks (exploratory)"), ("pavia_bilateral_random.json", "Pavia University, random 10%")):
        data = load(file)
        if data:
            s = data["summary"]["overall_accuracy"]
            add(label, s["selected_mean"], s["selected_std"], s["baseline_mean"])
    data = load("salinas_transfer.json")
    if data:
        for protocol, label in (("blocks", "Salinas, held-out blocks"), ("random_10", "Salinas, random 10%")):
            s = data["protocols"][protocol]["summary"]["overall_accuracy"]
            add(label, s["voting"]["mean"], s["voting"]["std"], s["svm"]["mean"])
    if not rows:
        return
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9.4, 0.42 * len(rows) + 1.8))
    P.dumbbell(ax, rows, "Overall accuracy on the test pixels (%)", high=105.5)
    for y, (_, _, after, spread, before) in enumerate(rows):  # the paired gain, beside each row
        ax.text(max(after + (spread or 0), before) + 1.0, y, f"{after - before:+.1f}", va="center", fontsize=9, color=P.TEXT_SECONDARY)
    ax.set_xticks([t for t in ax.get_xticks() if t <= 100])
    P.left_align_rows(ax)
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.FAMILY["classical"], label="SVM with edge-aware voting (bar = 1 s.d. over 3 training draws)"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.FAMILY["classical"],
                    markeredgewidth=1.6, label="The same SVM alone")]
    P.finish(fig, RESULTS / "voting_summary.png", legend=marks, ncol=2,
             title="Edge-aware voting on every hyperspectral scene and protocol: an SVM before and after, and the gain in points")


def voting_models():
    """The vote applied to the saved map of every model: all models before and after, and four of them as error maps."""
    data, voted = load("voting_models.json"), arrays("voting_models_maps.npz")
    if data is None or voted is None:
        return
    protocols = data["protocols"]
    fig, axes = plt.subplots(1, len(protocols), figsize=(21.0, 0.36 * max(len(p["models"]) for p in protocols.values()) + 2.2),
                             gridspec_kw={"width_ratios": [1.0] * (len(protocols) - 1) + [0.8]})
    for ax, p in zip(axes, protocols.values()):
        models = p["models"]
        order = sorted(models, key=lambda k: models[k]["after"])
        rows = [(models[k]["label"], models[k]["family"], models[k]["after"], None, models[k]["before"]) for k in order]
        P.dumbbell(ax, rows, "Overall accuracy on the test pixels (%)", fmt="{:.0f}", high=min(105, max(max(r[2], r[4]) for r in rows) + 8))
        for y, k in enumerate(order):
            ax.text(max(models[k]["after"], models[k]["before"]) + 1.0, y, f"{models[k]['gain']:+.1f}", va="center", fontsize=8.5, color=P.TEXT_SECONDARY)
        s, setting = p["summary"], p["setting"]
        ax.set_title(f"{p['title']}: mean gain {s['mean_gain']:+.1f} points, {s['models_gaining']} of {s['models']} models gain\n"
                     f"(radius {setting['radius_in_pixels']} pixels, range scale {setting['range_scale']})", fontsize=10)
    fig.tight_layout(w_pad=1.5)
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY, label="With edge-aware voting"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY, markeredgewidth=1.6,
                    label="The model's own map")]
    marks += P.family_handles([m["family"] for p in protocols.values() for m in p["models"].values()])
    P.finish(fig, RESULTS / "voting_models.png", layout=False, legend=marks, ncol=3,
             title="Edge-aware voting on the saved map of every hyperspectral model, with the setting the training folds chose for the SVM (one training draw)")

    for name in SCENES:
        if name not in protocols:
            continue
        scene, models = Scene(name), protocols[name]["models"]
        own = {**(arrays(f"{name}_maps.npz") or {}), **(arrays(f"{name}_boosting_maps.npz") or {})}
        ranked = sorted(models, key=lambda k: -models[k]["before"])
        chosen = [ranked[i] for i in sorted({0, len(ranked) // 3, 2 * len(ranked) // 3, len(ranked) - 1})]
        tall = scene.height > 1.4 * scene.width
        narrow = lambda text: "\n".join(textwrap.fill(line, 21 if tall else 26, break_long_words=False) for line in text.split("\n"))
        limits = {"cmap": P.class_cmap(scene.num_classes), "vmin": -0.5, "vmax": scene.num_classes + 0.5}
        for overlay in (False, True):
            fig, axes, _ = panel_grid(scene, 2 * (len(chosen) + 1), columns=len(chosen) + 1, width=2.2 if tall else 2.6, title_lines=4)
            axes = axes.reshape(2, len(chosen) + 1)
            show(axes[0, 0], scene.rgb, narrow("False colour, training blocks outlined"))
            outline_training_blocks(axes[0, 0], scene, "#ffffff")
            show(axes[1, 0], scene.image(scene.labels), narrow("Ground truth, labelled pixels"), **limits)
            for column, key in enumerate(chosen, start=1):
                m = models[key]
                error_panel(axes[0, column], scene, own[key], scene.test_index, narrow(f"{m['label']}\nIts own map: {m['before']:.1f}%"), overlay)
                error_panel(axes[1, column], scene, voted[f"{name}__{key}"], scene.test_index,
                            narrow(f"After voting: {m['after']:.1f}% ({m['gain']:+.1f} points)"), overlay)
            P.finish(fig, RESULTS / (f"{name}_voting_models_errors_overlay.jpg" if overlay else f"{name}_voting_models_errors.png"),
                     legend=error_handles("Training block (its pixels are not scored)", overlay), ncol=4 if overlay else 3, fontsize=9,
                     title=f"{scene.title}, held-out blocks: errors before (top) and after (bottom) edge-aware voting, training draw 0\n"
                           "Shown: the models ranked first, at one third, at two thirds, and last by accuracy before voting")


def deep_projected():
    """The layered chain circuit on all inputs of Indian Pines: what depth and encoding scale do to accuracy, to the
    distance from an RBF kernel, and to what is left to measure."""
    data = load("indian_pines_deep_projected_blocks.json")
    if data is None:
        return
    depths = data["depths"]
    scales = [float(s) for s in data["grid"]["encoding_scales"]]
    name = lambda d: "1 layer (closed form)" if d == 1 else f"{d} layers (bond dimension {2 ** d})"
    cell = lambda d, s, key: data["sweep"][f"depth_{d}"][str(s)][key] or {"mean": np.nan, "std": np.nan}
    series = lambda key: [(name(d), np.array([cell(d, s, key)["mean"] for s in scales]), np.array([cell(d, s, key)["std"] for s in scales]))
                          for d in depths]
    control = data["summary"]["raw_rbf"]
    runs = len(data["runs"])
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    for ax, key, title in ((axes[0, 0], "accuracy", "Exact expectation values"),
                           (axes[0, 1], "accuracy_with_shots", f"Every expectation value sampled with {data['shots']:,} shots")):
        P.lines(ax, scales, series(key), "Encoding scale (the angle per unit of a standardized input)", "Overall accuracy on held-out blocks (%)", title,
                reference=(f"RBF kernel on the same inputs ({control['mean']:.1f}%)", control["mean"]), logx=True, legend="lower left")
        ax.axhspan(control["mean"] - control["std"], control["mean"] + control["std"], color=P.NEUTRAL, alpha=0.12, linewidth=0, zorder=1)
    low = min(ax.get_ylim()[0] for ax in axes[0])
    for ax in axes[0]:
        ax.set_ylim(low, max(ax.get_ylim()[1] for ax in axes[0]))
    # The setting validation chose for each depth, in each training draw, ringed on the exact curve.
    for k, d in enumerate(depths):
        for s in set(data["summary"][f"depth_{d}"]["chosen_scales"]):
            at = P.dodge(scales, k, len(depths), logx=True)[scales.index(s)]
            axes[0, 0].scatter(at, cell(d, s, "accuracy")["mean"], s=190, facecolor="none", edgecolor=P.SERIES[k], linewidth=1.3, zorder=4)
    P.lines(axes[1, 0], scales, series("gap_percent_of_spread"), "Encoding scale", "Gap to the nearest RBF kernel (% of the kernel's spread)",
            "How far the kernel is from an RBF kernel on the same inputs", logx=True, legend="upper left")
    P.lines(axes[1, 1], scales, series("variation_in_units_of_shot_noise"), "Encoding scale",
            f"Spread across pixels (shot noise at {data['shots']:,} shots = 1)",
            "How much a measured expectation value differs from pixel to pixel", reference=("Shot noise of one estimate", 1.0), logx=True, legend="lower right")
    for ax in axes[1]:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    for ax in axes.ravel():
        ax.set_xticks(scales, [f"{s:g}" for s in scales])
        ax.xaxis.set_minor_locator(NullLocator())
    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    P.finish(fig, RESULTS / "indian_pines_deep_projected.png", layout=False,
             legend=[Line2D([], [], marker="o", linestyle="", markersize=12, markerfacecolor="none", markeredgecolor=P.TEXT_SECONDARY, markeredgewidth=1.3,
                            label="Setting chosen by cross-validation on the training pixels")],
             title=f"Indian Pines, held-out blocks: a projected quantum kernel on all {data['runs'][0]['inputs']} inputs, one qubit each, as the circuit gets deeper\n"
                   f"Exact simulation without truncation; mean of {runs} training draws, bar = 1 s.d.")


# ----------------------------------------------------------------------------
# Physics-guided inputs: mixtures, and spectral shape apart from brightness
# ----------------------------------------------------------------------------
PHYSICS = {"spectra": "Spectra (baseline)", "pca": "Principal components (control)", "free": "Coefficients, no constraint (control)",
           "mixture": "Mixture coefficients, extreme pixels", "rebuilt": "Spectra rebuilt from the mixture (diagnostic)",
           "class_mixture": "Mixture coefficients, class means",
           "spectra_mixture": "Spectra + mixture coefficients", "shape": "Spectral shape", "shape_brightness": "Shape + brightness",
           "chosen": "Chosen by validation"}
PHYSICS_COLUMNS = {"pca": "PCA\n(control)", "free": "No con-\nstraint\n(control)", "mixture": "Mixture", "rebuilt": "Rebuilt\nfrom\nmixture",
                   "class_mixture": "Class-\nmean\nmixture", "spectra_mixture": "Spectra\n+\nmixture", "shape": "Shape",
                   "shape_brightness": "Shape +\nbright-\nness", "chosen": "Chosen\nby vali-\ndation"}
PHYSICS_MODELS = {"svm": ("SVM (RBF)", "o", P.FAMILY["classical"], 0.25), "pqk": ("Projected quantum kernel (simulated)", "s", P.FAMILY["gate"], 0.0),
                  "voting": ("SVM (RBF) + edge-aware voting", "D", P.TEXT, -0.25)}


def physics_scene(name):
    if name != "salinas":
        return Scene(name)
    from salinas_transfer import dataset

    return dataset("blocks")


def physics():
    """Mixture coefficients and shape/brightness as inputs, on the held-out blocks of three scenes."""
    results = {name: load(f"{name}_physics.json") for name in ("indian_pines", "pavia_u", "salinas")}
    results = {name: data for name, data in results.items() if data}
    if not results:
        return
    rows = list(PHYSICS)[::-1]
    fig, axes = plt.subplots(1, len(results), figsize=(4.4 * len(results) + 3.4, 0.62 * len(rows) + 1.6), sharey=True, squeeze=False)
    for ax, (name, data) in zip(axes[0], results.items()):
        summary = data["summary"]
        for model, (_, marker, colour, offset) in PHYSICS_MODELS.items():
            ax.axvline(summary["spectra"][model]["mean"], color=colour, linewidth=1.0, linestyle=(0, (4, 3)), alpha=0.65, zorder=1)
            for y, key in enumerate(rows):
                cell = summary[key][model]
                ax.errorbar(cell["mean"], y + offset, xerr=cell["std"], fmt="none", ecolor=colour, elinewidth=1, capsize=2, zorder=2)
                ax.scatter(cell["mean"], y + offset, s=44, marker=marker, color=colour, edgecolor=P.SURFACE, linewidth=1.0, zorder=3)
        ax.axhline(0.5, color=P.TEXT_SECONDARY, linewidth=0.8)
        for y in range(1, len(rows)):
            ax.axhline(y + 0.5, color=P.GRID, linewidth=0.8, zorder=0)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xlabel("Overall accuracy on held-out blocks (%)")
        ax.set_title(f"{data['scene']} ({len(data['classes'])} classes)", fontsize=10.5)
    axes[0, 0].set_yticks(range(len(rows)), [PHYSICS[key] for key in rows])
    axes[0, 0].tick_params(axis="y", labelcolor=P.TEXT)
    fig.tight_layout(w_pad=1.2)
    handles = [Line2D([], [], marker=marker, linestyle="", markersize=7, color=colour, label=label) for label, marker, colour, _ in PHYSICS_MODELS.values()]
    handles.append(Line2D([], [], color=P.NEUTRAL, linewidth=1.0, linestyle=(0, (4, 3)), label="The same model on the spectra"))
    P.finish(fig, RESULTS / "physics_features.png", layout=False, legend=handles, ncol=4,
             title="Physics-guided inputs on held-out blocks: mixture coefficients, and spectral shape apart from brightness\n"
                   "Every representation fitted on training pixels only; mean of 3 training draws, bar = 1 s.d.")

    # Gain of each representation over the spectra, class by class, for the SVM.
    most = max(len(data["classes"]) for data in results.values())
    fig, axes = plt.subplots(1, len(results), figsize=(7.2 * len(results), 0.36 * most + 2.6), squeeze=False)
    for ax, (name, data) in zip(axes[0], results.items()):
        summary = data["summary"]
        baseline = np.array(summary["spectra"]["svm"]["per_class_accuracy"])
        grid = np.round(np.array([np.array(summary[key]["svm"]["per_class_accuracy"]) - baseline for key in PHYSICS_COLUMNS]).T) + 0.0  # no "-0"
        image = P.heat_table(ax, grid, [f"{c} ({b:.0f})" for c, b in zip(data["classes"], baseline)], list(PHYSICS_COLUMNS.values()),
                             low=-25, high=25, fmt="{:+.0f}", fontsize=8.6)
        ax.tick_params(axis="x", labelsize=7.8)
        ax.tick_params(axis="y", labelsize=8.6)
        ax.set_title(f"{data['scene']}: SVM on the spectra {summary['spectra']['svm']['mean']:.1f}%", fontsize=10.5)
    fig.tight_layout(w_pad=1.0)
    P.colourbar(fig, image, axes, "Gain over the SVM on the spectra (points of class accuracy)", fraction=0.014, pad=0.012)
    P.finish(fig, RESULTS / "physics_per_class.png", layout=False,
             title="Physics-guided inputs, class by class: accuracy of the SVM on each representation minus the SVM on the spectra\n"
                   "Held-out blocks, mean of 3 training draws; in brackets, the class accuracy on the spectra (%)")

    # Training draw 0: where the mixture model fits, and the errors of the SVM on every representation.
    for name, data in results.items():
        maps = arrays(f"{name}_physics_maps.npz")
        if maps is None:
            continue
        scene, test = physics_scene(name), maps["test"]
        tall = scene.height > 1.4 * scene.width
        top = float(np.percentile(maps["error_map"], 99))
        for overlay in (False, True):
            fig, axes, wrap = panel_grid(scene, 10, columns=5, width=2.0 if tall else 2.5, title_lines=4)
            show(axes[0], scene.rgb, "False colour, training blocks outlined")
            outline_training_blocks(axes[0], scene, "#ffffff")
            show(axes[1], scene.image(maps["error_map"]), wrap(f"Mixture model: reconstruction error, red 0 to blue {100 * top:.0f}% of the spectrum"),
                 cmap=P.SEQUENTIAL, vmin=0, vmax=top)
            outline_training_blocks(axes[1], scene, P.TEXT)
            for ax, key in zip(axes[2:], [key for key in PHYSICS if key not in ("rebuilt", "chosen")]):
                prediction = maps[f"{key}__svm"]
                error_panel(ax, scene, prediction, test, wrap(f"{PHYSICS[key]}\n{accuracy(scene, prediction, test):.1f}% held-out"), overlay)
            P.finish(fig, RESULTS / (f"{name}_physics_errors_overlay.jpg" if overlay else f"{name}_physics_errors.png"),
                     legend=error_handles("Training block (its pixels are not scored)", overlay), ncol=4 if overlay else 3, fontsize=9,
                     title=f"{scene.title}, held-out blocks: errors of the SVM on each input representation (training draw 0)"
                           + (", drawn on the false-colour image" if overlay else ""))


def physics_constraints():
    """The paired comparison: the same components under different constraints (top), and what keeping the residual does (bottom)."""
    results = {name: load(f"{name}_physics_constraints.json") for name in ("indian_pines", "pavia_u", "salinas")}
    results = {name: data for name, data in results.items() if data}
    if not results:
        return
    rows = [("coefficients alone", ("free", "nonneg", "mixture")),
            ("coefficients and residual together", ("mixture_residual", "free_both", "pca_both", "residual"))]
    fig, axes = plt.subplots(len(rows), len(results), figsize=(5.7 * len(results), 4.7 * len(rows)), squeeze=False)
    for i, (heading, keys) in enumerate(rows):
        for j, data in enumerate(results.values()):
            ax, counts, summary = axes[i, j], data["components"], data["summary"]
            series = [(data["labels"][key], np.array([summary[key][str(c)]["overall_accuracy"]["mean"] for c in counts]),
                       np.array([summary[key][str(c)]["overall_accuracy"]["std"] for c in counts])) for key in keys if key in summary]
            spectra = summary["spectra"]["overall_accuracy"]
            P.lines(ax, counts, series, "Number of components", "Overall accuracy on held-out blocks (%)", f"{data['scene']}: {heading}",
                    reference=("SVM on the spectra", spectra["mean"]), logx=True, legend="lower left" if i else "best")
            ax.title.set_fontsize(10)
            ax.axhspan(spectra["mean"] - spectra["std"], spectra["mean"] + spectra["std"], color=P.NEUTRAL, alpha=0.12, linewidth=0, zorder=1)
            ax.set_xticks(counts, [str(c) for c in counts])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.get_legend().set_visible(j == 0)
            for text in ax.get_legend().get_texts():
                text.set_fontsize(8.2)
    fig.tight_layout(w_pad=1.4, h_pad=1.8)
    P.finish(fig, RESULTS / "physics_constraints.png", layout=False,
             title="The mixture model with everything else held equal: the same components at every size, an SVM on each representation\n"
                   "Held-out blocks, mean of 3 training draws, bar = 1 s.d.; legends in the left panels apply to each row")


def advantage():
    """Capacity, generalization, and the case for a quantum advantage, as measured by quantum-advantage-checker."""
    from qc4eo import advantage_plots as AP

    results = {name: load(f"{name}_advantage.json") for name in ("indian_pines", "pavia_u", "salinas")}
    results = {name: data for name, data in results.items() if data}
    if not results:
        return
    first = next(iter(results.values()))
    top = AP.sizes(first)[-1]
    draws, diagnostic = first["protocol"]["training_draws"], first["protocol"]["diagnostic_draws"]
    gate = [key for key, model in first["models"].items() if model["group"] == "gate"]
    annealing = [key for key, model in first["models"].items() if model["group"] == "annealing"]
    columns = len(results)
    heading = lambda data: f"{data['scene']} ({len(data['protocol']['classes'])} classes)"
    measured = f"{top} training pixels per class; mean of {draws} training draws, bar = 1 s.d."
    diagnosed = f"{top} training pixels per class; mean of {diagnostic} training draws, bar = 1 s.d."
    package = f"quantum-advantage-checker {first['checker']['version']}"

    def grid(rows, height, width=6.3):
        fig, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False)
        return fig, axes

    def across(field):  # one order of the models for every scene: by the mean over scenes
        keys = AP.with_criteria(first, top)
        return sorted(keys, key=lambda k: np.mean([AP.criterion(data, k, top, field)[0] for data in results.values()]))

    def small(ax, text):
        ax.set_title(text, fontsize=10)

    def left_legend(ax, column):  # one legend per row, in its left panel
        if column and ax.get_legend():
            ax.get_legend().remove()

    # --- capacity -----------------------------------------------------------------------------
    fig, axes = grid(3, 4.6)
    order = across("normalized_effective_dimension")
    for j, data in enumerate(results.values()):
        AP.capacity_dots(axes[0, j], data, top, order)
        small(axes[0, j], f"{heading(data)}\nHow much of each read-out the training pixels excite")
        AP.capacity_scatter(axes[1, j], data, top, "held_out", "Overall accuracy on held-out blocks (%)",
                            named=("quantum_kernel_product", "svm_reduced", "svm_all_bands", "quantum_kernel_zz"))
        small(axes[1, j], "Capacity against accuracy on unseen ground")
        AP.fisher_curves(axes[2, j], data)
        small(axes[2, j], "Trainable networks with equal parameter counts")
        left_legend(axes[2, j], j)
    fig.tight_layout(w_pad=1.6, h_pad=2.0)
    handles = AP.family_legend(first, order, [AP._filled(label="Effective dimension / parameters (Abbas et al. 2021)"),
                                              AP._open(label="Ridge effective degrees of freedom / parameters")])
    P.finish(fig, RESULTS / "advantage_capacity.png", layout=False, legend=handles, ncol=3,
             title=f"Capacity of every model's read-out on its training pixels, computed by {package}\n"
                   f"{diagnosed} A kernel machine has one parameter per training pixel\n"
                   "Bottom: Fisher matrices at 100 parameter draws, band = 95% bootstrap interval; the legend is in the left panel")

    # --- generalization, measured ----------------------------------------------------------------
    curves = ["svm_all_bands", "svm_reduced", "quantum_kernel_product", "quantum_kernel_zz", "quantum_extreme_learning", "circuit_classifier"]
    fig, axes = grid(2, 5.2)
    for j, data in enumerate(results.values()):
        AP.accuracy_dots(axes[0, j], data, top, "train", "in_region_average", "held_out_average", "Mean of the class accuracies (%)")
        small(axes[0, j], f"{heading(data)}\nFrom the training pixels to unseen ground")
        AP.learning_curves(axes[1, j], data, "held_out", curves, "Overall accuracy on held-out blocks (%)", "Training pixels per class")
        small(axes[1, j], "Accuracy on held-out blocks against the number of labels")
        left_legend(axes[1, j], j)
    fig.tight_layout(w_pad=1.6, h_pad=2.0)
    handles = AP.family_legend(first, first["models"], [
        Line2D([], [], linestyle="none", marker="|", color=P.TEXT_SECONDARY, markersize=11, markeredgewidth=1.8, label="On the training pixels"),
        AP._open(label="Unseen pixels in the training blocks"), AP._filled(label="Held-out blocks")])
    P.finish(fig, RESULTS / "advantage_generalization.png", layout=False, legend=handles, ncol=4,
             title=f"Generalization, measured: accuracy on the training pixels, beside them, and on held-out blocks\n"
                   f"{measured} Bottom: all sizes; its legend is in the left panel")

    # --- generalization, from the training pixels alone --------------------------------------------
    kernels = ["svm_all_bands", "svm_reduced", "rff_control", "quantum_kernel_product", "quantum_kernel_zz", "quantum_extreme_learning"]
    fig, axes = grid(2, 4.8)
    order = across("kernel_target_alignment")
    for j, data in enumerate(results.values()):
        AP.alignment_dots(axes[0, j], data, top, order)
        small(axes[0, j], f"{heading(data)}\nDoes the kernel point at the labels?")
        AP.complexity_curves(axes[1, j], data, top, kernels)
        small(axes[1, j], "Model complexity against its training-error term (lower left is better)")
        left_legend(axes[1, j], j)
    fig.tight_layout(w_pad=1.6, h_pad=2.0)
    handles = AP.family_legend(first, order, [AP._filled(label="Kernel-target alignment (Cortes et al. 2012)"),
                                              AP._open(label="Share of the labels in the kernel's 10 leading directions (Canatar et al. 2021)")])
    P.finish(fig, RESULTS / "advantage_diagnostics.png", layout=False, legend=handles, ncol=3,
             title=f"Generalization, predicted from the training pixels alone, computed by {package}\n"
                   f"{diagnosed}\n"
                   "Bottom: s_K of Huang et al. (2021) at regularization 0.001 to 10, left to right along each curve; the legend is in the left panel")

    # --- the case for a quantum advantage ----------------------------------------------------------
    fig, axes = grid(4, 4.6)
    for j, data in enumerate(results.values()):
        declared = data["protocol"]["declared"]
        AP.geometry_lines(axes[0, j], data, "svm_reduced", gate)
        small(axes[0, j], f"{heading(data)}\nCan an RBF kernel on the same inputs stand in for the gate model?")
        left_legend(axes[0, j], j)
        AP.paired_differences(axes[1, j], data["quality_comparisons"], gate, "Training pixels per class",
                              "Gate model minus its strongest classical comparator (points)")
        small(axes[1, j], f"Held-out accuracy, paired over draws; band = tolerance of {declared['accuracy_epsilon']:g} points")
        left_legend(axes[1, j], j)
        AP.frontier_steps(axes[2, j], data, {"gate": ("Best gate model", P.FAMILY["gate"], "s"), "annealing": ("Best annealing formulation", P.FAMILY["annealing"], "D")},
                          "Accuracy target on held-out blocks (%)", "Fewest training pixels that reach it")
        small(axes[2, j], f"Labels needed: at most {100 * declared['max_failure_probability']:.0f}% of the draws may miss the target")
        left_legend(axes[2, j], j)
        AP.seconds_dots(axes[3, j], data, top, gate + annealing)
        small(axes[3, j], f"Seconds at {top} training pixels per class")
    fig.tight_layout(w_pad=1.6, h_pad=2.0)
    handles = [Line2D([], [], color=P.NEUTRAL, linewidth=1.3, linestyle=(0, (5, 3)), label=f"Top: declared threshold, g = {first['protocol']['declared']['g_threshold_share_of_sqrt_rows']:g} sqrt(N)"),
               Line2D([], [], color=P.NEUTRAL, linewidth=1.0, linestyle=(0, (1, 2)), label="Top: g = sqrt(N)"),
               AP._open(P.SERIES[0], "Top: training-error term above 0.045, so g says nothing")] + AP.seconds_handles()
    P.finish(fig, RESULTS / "advantage_quantum.png", layout=False, legend=handles, ncol=3,
             title=f"The case for a quantum advantage on held-out blocks, as {package} assesses it\n"
                   f"Geometric difference of Huang et al. (2021): mean of {diagnostic} draws. Paired tests and labels needed: {draws} draws, bar = 95% interval\n"
                   "Circuits simulated exactly; no hardware run time is estimated. Legends in the left panels apply to each row")

    # --- the checker's verdicts ---------------------------------------------------------------------
    references = [key for key in first["quality_comparisons"]]
    fig, axes = plt.subplots(1, columns, figsize=(4.3 * columns + 2.6, 0.42 * len(references) + 1.7), sharey=True, squeeze=False)
    for ax, data in zip(axes[0], results.values()):
        AP.verdict_table(ax, data["quality_comparisons"], references, "Training pixels per class")
        small(ax, heading(data))
    fig.tight_layout(w_pad=1.0)
    P.finish(fig, RESULTS / "advantage_verdicts.png", layout=False, legend=AP.verdict_handles(), ncol=1,
             title=f"Verdict of {package} on held-out accuracy: each model against classical comparators on the same inputs\n"
                   f"Tolerance {first['protocol']['declared']['accuracy_epsilon']:g} points, paired one-sided t tests over {draws} draws, "
                   f"Holm-adjusted over the sizes, level {first['protocol']['declared']['alpha']:g}")


def context_voting():
    """Compare predictions and errors on the same held-out pixels for each saved partition."""
    defaults = {"classical_reference": "Archived classical comparison", "baseline": "Classical baseline", "hard": "Hard voting",
                "soft": "Soft probability voting", "mixture_residual": "Mixture and residual"}
    for report in sorted(RESULTS.glob("*_context_voting.json")):  # not the run with the faulty calibration, which is kept as a record only
        stem = report.name.removesuffix(".json")
        data, maps = load(report.name), arrays(f"{stem}_maps.npz")
        if maps is None:
            continue
        truth, rgb = maps["truth"], maps["rgb"]
        aspect = truth.shape[0] / truth.shape[1]
        classes = data["classes"]
        limits = {"cmap": P.class_cmap(len(classes)), "vmin": -0.5, "vmax": len(classes) + 0.5}
        class_legend = class_handles(classes)
        class_legend[0].set_label("Pixel outside the scored set")
        for key in [name.removeprefix("test__") for name in maps if name.startswith("test__")]:
            test = maps[f"test__{key}"].astype(bool)
            labels = data["partitions"][key]["map_model_labels"]
            panels = [(labels.get(method, default), maps[f"{method}__{key}"])
                      for method, default in defaults.items() if f"{method}__{key}" in maps]
            columns = len(panels) + 1
            partition = "Original holdout" if key == "original" else f"Partition {key}"
            title = f"{data['scene']} · {partition} · Paired example on held-out labels (training draw {data['partitions'][key]['map_seed']})"
            output = f"{stem}_{key}" if key != "original" else stem
            width = min(2.85, 3.45 / aspect)
            for overlay in (False, True):
                fig, axes, _ = P.panel_grid(2 * columns, columns, width, aspect, title_lines=5)
                chars = int(width * 72 * 0.85 / (0.8 * P.PANEL_TITLE))
                fig.panel_wrap = lambda text: "\n".join(textwrap.fill(line, chars) for line in text.splitlines())
                show(axes[0], np.where(test, truth, 0), "Held-out reference labels", **limits)
                show(axes[columns], rgb, "False-colour image")
                for column, (label, prediction) in enumerate(panels, start=1):
                    correct = prediction == truth
                    accuracy_pct = 100.0 * correct[test].mean()
                    show(axes[column], np.where(test, prediction, 0),
                         f"{label}\n{accuracy_pct:.1f}% accuracy", **limits)
                    state = np.where(test, np.where(correct, 1, 2), 0)
                    ax = axes[columns + column]
                    if overlay:
                        show(ax, rgb, "Errors against the reference")
                        P.overlay(ax, state, [None, (P.CORRECT, 0.58), (P.WRONG, 0.92)])
                    else:
                        show(ax, state, "Errors against the reference", cmap=ERRORS, vmin=-0.5, vmax=2.5)
                extension = "_comparison_overlay.jpg" if overlay else "_comparison.png"
                legend = class_legend + P.error_handles()
                print("wrote", P.finish(fig, RESULTS / f"{output}{extension}", title=title, legend=legend,
                                        ncol=5 if width > 1.7 else 4, **MAP_LEGEND), flush=True)


def encoding():
    """The encodings of the circuit classifier on held-out blocks: maps and errors per scene, and one chart of the three scenes."""
    from physics_features import load_scene

    short = {"circuit_clipped": "Circuit, clipped angles", "circuit_squashed": "Circuit, bounded angles", "circuit_linear": "Circuit, linear angles",
             "mlp_clipped": "MLP, clipped inputs", "mlp_squashed": "MLP, squashed inputs", "mlp_linear": "MLP, standardized inputs"}
    results = {}
    for name in ("indian_pines", "pavia_u", "salinas"):
        data, maps = load(f"{name}_encoding.json"), arrays(f"{name}_encoding_maps.npz")
        if data is None or maps is None:
            continue
        scene = load_scene(name)
        panels = [(short[key], maps[key].astype(int)) for key in ("circuit_clipped", "circuit_squashed", "circuit_linear")]  # with the image: one row
        voting_figures(scene, f"{name}_encoding", f"{scene.title}, held-out blocks: three encodings of the circuit classifier", scene.test_index, panels, True)
        results[name] = data
    if not results:
        return
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(4.3 * len(results) + 7.8, 4.3),
                             gridspec_kw={"width_ratios": [1.0] * len(results) + [0.95], "wspace": 0.24})
    for column, (ax, (name, data)) in enumerate(zip(axes, results.items())):
        rows = []
        for key in data["order"][::-1]:
            held, near = np.array(data["runs"][key]["held_out"]), np.array(data["runs"][key]["in_region"])
            rows.append((short[key], data["details"][key]["family"], held.mean(), held.std(), near.mean()))
        lowest = min(row[2] - row[3] for row in rows)
        P.dumbbell(ax, rows, "Overall accuracy (%)", low=lowest - 0.22 * (100.0 - lowest))  # room for the printed value left of each dot
        if column:  # the six models are the same in every panel
            ax.set_yticklabels([])
        ax.set_title(data["scene"], fontsize=10)
    ax = axes[-1]  # how far the held-out blocks leave the range of the training pixels
    titles = [data["scene"] for data in results.values()]
    near = [np.mean(data["inputs_outside_the_training_range"]["in_region_any"]) for data in results.values()]
    far = [np.mean(data["inputs_outside_the_training_range"]["held_out_any"]) for data in results.values()]
    position = np.arange(len(results))
    ax.bar(position - 0.2, near, 0.38, facecolor=P.SURFACE, edgecolor=P.TEXT_SECONDARY, linewidth=1.4)
    ax.bar(position + 0.2, far, 0.38, color=P.TEXT_SECONDARY)
    for x, value in list(zip(position - 0.2, near)) + list(zip(position + 0.2, far)):
        ax.annotate(f"{value:.0f}", (x, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xticks(position, titles, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Pixels with an input outside it (%)")
    ax.set_title("How far the pixels leave the training range", fontsize=10)
    first = next(iter(results.values()))
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY,
                    label=f"Held-out blocks (mean of {len(first['setup']['seeds'])} draws, bar = 1 s.d.; filled bar on the right)"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY, markeredgewidth=1.6,
                    label="Training blocks, unseen pixels (open bar on the right)")]
    P.finish(fig, RESULTS / "encoding_summary.png", ncol=4, legend=marks + P.family_handles(["gate", "classical"]),
             title="Three encodings of the circuit classifier and of its MLP control, on held-out blocks of three scenes")


def published_task():
    """The kernels of this benchmark on the task of a published study, each beside the value that the study prints."""
    data = load("published_task.json")
    if data is None:
        return
    # key of this benchmark, key of the published table (None: the source has no such model), label, family
    rows = [("chain", "quantum", "Quantum kernel, coupled qubits", "gate"), ("product", None, "Quantum kernel, no coupling", "gate"),
            ("rbf", "rbf", "RBF kernel", "classical"), ("rbf_pairs", None, "RBF kernel, inputs and pair products", "classical"),
            ("logistic", "logistic", "Logistic regression", "classical"), ("knn", "knn", "k nearest neighbours", "classical")]
    fig, axes = plt.subplots(1, len(data["tasks"]), figsize=(5.9 * len(data["tasks"]), 4.1), sharey=True, gridspec_kw={"wspace": 0.07})
    for ax, (task, block) in zip(np.atleast_1d(axes), data["tasks"].items()):
        published, edges = data["published"][task]["values"], []
        for y, (key, theirs, label, family) in enumerate(rows[::-1]):
            ours = block["summary"][key]
            marks = [(ours["mean"], ours["std"], y + (0.17 if theirs else 0.0), True)]
            if theirs:
                marks.append((published[theirs]["mean"], published[theirs]["std"], y - 0.17, False))
            for mean, std, height, filled in marks:
                ax.errorbar(mean, height, xerr=std, fmt="none", ecolor=P.TEXT_SECONDARY if filled else P.NEUTRAL, elinewidth=1, capsize=2.5, zorder=2)
                ax.scatter(mean, height, s=56 if filled else 46, color=P.FAMILY[family] if filled else P.SURFACE,
                           edgecolor=P.SURFACE if filled else P.FAMILY[family], linewidth=1.4 if filled else 1.7, zorder=4)
                ax.annotate(f"{mean:.1f}", (mean + std, height), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                            fontsize=8.5, color=P.TEXT if filled else P.TEXT_SECONDARY)
                edges += [mean - std, mean + std]
        ax.set_yticks(range(len(rows)), [row[2] for row in rows[::-1]])
        ax.tick_params(axis="y", labelcolor=P.TEXT)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(min(edges) - 3.0, max(edges) + 7.5)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("Accuracy on the test pixels (%)")
        count = len(block["classes"])
        ax.set_title(f"{'Two' if count == 2 else 'Four'} classes, {count * block['per_class']['train']} training pixels", fontsize=10)
    draws = len(data["setup"]["seeds"])
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY,
                    label=f"This benchmark (mean of {draws} draws of the blocks, bar = 1 s.d.)"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY, markeredgewidth=1.6,
                    label=f"Published, {data['source']['identifier']} (mean of 4 splits, bar = 1 s.d.)")]
    P.finish(fig, RESULTS / "published_task.png", ncol=2, legend=marks + P.family_handles(["gate", "classical"]),
             title=f"{data['scene']}, {data['setup']['bands']} bands: this benchmark on the task of a published study, beside the published values")


def main():
    P.setup()
    import sys

    if sys.argv[1:] == ["published"]:
        published_task()
        return
    if sys.argv[1:] == ["followups"]:
        context_voting()
        return
    if sys.argv[1:] == ["encoding"]:
        encoding()
        return
    if sys.argv[1:] == ["advantage"]:  # only the figures of advantage_check.py, which need no scene file
        advantage()
        print("drew the capacity, generalization, and quantum-advantage figures", flush=True)
        return
    for name in SCENES:
        base_figures(name)
        experiment_figures(name)
        theory_and_labels(name)
        feature_table(name)
        levers(name)
        lever_errors(name)
        boosting(name)
        random_split_maps(name)
        print("drew", name, flush=True)
    standard_split()
    unmixing()
    salinas()
    voting()
    voting_models()
    deep_projected()
    physics()
    physics_constraints()
    advantage()
    context_voting()
    encoding()
    published_task()
    print("drew standard split, unmixing, Salinas, voting, the deeper circuit, the physics-guided inputs, and the advantage check", flush=True)


if __name__ == "__main__":
    main()
