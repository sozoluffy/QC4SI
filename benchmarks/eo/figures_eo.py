"""Every figure of the EuroSAT track, drawn from the saved results.

    python benchmarks/eo/figures_eo.py

Nothing is trained here. The figures read ``eurosat.json`` and ``berlin_maps.npz`` (written by
``run.py``) and the results of the follow-up kernels on all 512 backbone features (written by
``full_input_kernel.py``), and show them together. The three-class task (``run.py --task three``)
and the boosting ensembles on tree cover (``tree_cover.py``) are drawn from their own files. Continuous quantities use ``RdBu``
(see ``qc4eo/plotting.py``). The land-cover maps use one distinct colour per class
(``plotting.LAND_COVER``), because ten classes on the ``rocket`` ramp could not be told apart.

Every map of the Berlin scene is drawn as a translucent tint over the Sentinel-2 image (``tint``),
so that a prediction can be read against the ground it describes. Those figures contain a
photograph and are saved as JPEG.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import common as C
from qc4eo import plotting as P

# The ten classes by land-cover group. WorldCover knows only the groups, so its panel shows each
# group in the colour of the first class listed here.
GROUPS = [("Water", ["SeaLake", "River"]), ("Tree cover", ["Forest"]), ("Grass and shrub", ["HerbaceousVegetation", "Pasture"]),
          ("Cropland", ["AnnualCrop", "PermanentCrop"]), ("Built-up", ["Residential", "Industrial", "Highway"])]
RAMP_ORDER = [name for _, members in GROUPS for name in members]
CLASS_NAME = {"SeaLake": "Sea or lake", "River": "River", "Forest": "Forest", "HerbaceousVegetation": "Herbaceous vegetation",
              "Pasture": "Pasture", "PermanentCrop": "Permanent crop", "AnnualCrop": "Annual crop", "Highway": "Highway",
              "Residential": "Residential", "Industrial": "Industrial"}
COARSE_AS_CLASS = [dict(GROUPS)[group][0] for group in C.COARSE]
SHORT = {
    "logistic": "Logistic regression\non backbone features", "quantum_transfer": "Quantum transfer\nlearning, 8 qubits",
    "transfer_control": "Classical bottleneck\nof 8 units", "readout_circuit": "Readout-qubit circuit,\n17 qubits",
    "hybrid_cnn_entangled": "CNN + entangling\n4-qubit layer", "hybrid_cnn_product": "CNN + 4-qubit layer,\nno entanglement",
    "cnn_control": "CNN + classical\n4-unit layer", "quanvolution": "Quanvolution\n+ CNN", "random_filter_control": "Random classical\nfilters + CNN",
    "quantum_kernel_product": "Quantum kernel, 8 inputs,\nno entanglement", "quantum_kernel_zz": "Quantum kernel, 8 inputs,\nZZ feature map",
    "svm_reduced": "SVM (RBF),\n8 PCA features", "quantum_extreme_learning": "Quantum extreme\nlearning", "tt_mlp": "Tensor-train MLP\non backbone features",
    "product_all": "Quantum kernel, product\nstate, all 512 features", "rbf_all": "RBF kernel, all 512\nfeatures (matched control)",
    "adaboost_tree_all": "AdaBoost, depth-3 trees,\n512 features", "gradient_boosting_all": "Gradient boosting,\n512 features",
    "adaboost_stump_all": "AdaBoost, decision stumps,\n512 features",
    "adaboost_mlp_angles": "AdaBoost, MLPs of equal\nparameter count", "adaboost_mlp4_angles": "AdaBoost, MLPs of equal\nread-out width",
    "bagged_mlp_angles": "Bagging, MLPs of equal\nparameter count", "bagged_mlp4_angles": "Bagging, MLPs of equal\nread-out width",
    "adaboost_circuit_angles": "AdaBoost, 4-qubit circuits,\n8 PCA features", "bagged_circuit_angles": "Bagging, 4-qubit circuits,\n8 PCA features",
    "qboost": "QBoost (QUBO),\n12 selected features",
}
FOLLOW_UPS = {"product": ("product_all", "Quantum kernel, product state, all 512 backbone features (Nyström)", "gate"),
              "rbf": ("rbf_all", "RBF kernel, all 512 backbone features (Nyström), matched control", "classical")}


def gather():
    """Records and ten-class Berlin predictions of every model, the follow-up kernels included."""
    data = json.loads((C.RESULTS / "eurosat.json").read_text())
    saved = dict(np.load(C.RESULTS / "berlin_maps.npz"))
    records = {key: {"label": r["label"], "family": r["family"], "eurosat": r["eurosat_test_accuracy"],
                     "eurosat_std": r.get("eurosat_test_accuracy_std", 0.0), "berlin": r["berlin"]["balanced_agreement"],
                     "berlin_std": r.get("berlin_balanced_agreement_std", 0.0)} for key, r in data["methods"].items()}
    path = C.RESULTS / "full_input_kernel.json"
    if path.exists():
        models = json.loads(path.read_text())["models"]
        for kind, (key, label, family) in FOLLOW_UPS.items():
            maps = C.RESULTS / f"berlin_full_input_{kind}.npz"
            if kind in models and maps.exists():
                records[key] = {"label": label, "family": family, "eurosat": models[kind]["eurosat_accuracy"]["mean"],
                                "eurosat_std": models[kind]["eurosat_accuracy"]["std"],
                                "berlin": models[kind]["berlin_balanced_agreement"]["mean"],
                                "berlin_std": models[kind]["berlin_balanced_agreement"]["std"]}
                saved[key] = np.load(maps)["prediction"]
    return data, saved, records


def map_grid(panels):
    """Six panels to a row, or five or seven when that leaves fewer empty places in the last row."""
    columns = min((6, 5, 7), key=lambda c: (-panels) % c)
    return P.panel_grid(panels, columns, 15.6 / columns)


show = P.panel
DIMMED = "#000000"  # laid over the scene where a reference says nothing
UNSCORED = "#5a5a5a"  # how a dimmed patch looks, for legends


def tint(ax, scene, values, colours, title, alpha=0.6, patch=64, stride=32):
    """The scene with one translucent colour per patch, so a map can be read against the ground it describes.

    ``values`` holds an index into ``colours`` for every patch; a colour of ``None`` leaves the patch
    clear. A patch is drawn as its central cell, so each tint sits where the patch lies on the image.
    """
    show(ax, scene, title)
    edge = (patch - stride) // 2
    P.overlay(ax, values, [(colour, 0.45) if isinstance(colour, str) and colour == DIMMED else colour for colour in colours], alpha,
              extent=(edge, edge + stride * values.shape[1], edge + stride * values.shape[0], edge))


def land_use_reference(scene):
    """OpenStreetMap land use drawn on the scene at full resolution, and the per-patch reference made from it."""
    path = C.RESULTS / "berlin_three_osm.npz"
    if not path.exists() or not (C.DATA / "scene" / "osm_landuse.json").exists():
        return
    osm = json.loads((C.RESULTS / "eurosat_three_osm.json").read_text())["protocol"]
    reference, grid = np.load(path)["reference"], tuple(np.load(C.RESULTS / "berlin_three_maps.npz")["grid"])
    masks, _ = C.load_land_use()
    industrial, residential = P.LAND_COVER["Industrial"], P.LAND_COVER["Residential"]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.9), layout="compressed")
    show(axes[0], scene, "Sentinel-2, 26 June 2026,\n20.5 km across")
    show(axes[1], scene, f"OpenStreetMap land-use polygons at 10 m\n(data as of {osm['openstreetmap_data_as_of'][:10]})")
    kind = np.where(masks["industrial"] | masks["commercial"] | masks["retail"], 2, np.where(masks["residential"], 1, 0))
    P.overlay(axes[1], kind, [None, (residential, 0.45), (industrial, 0.75)])
    counts = osm["reference_patches"]
    tint(axes[2], scene, reference.reshape(grid) + 1, [DIMMED, industrial, residential, None],
         f"Reference per 640 m patch: {counts['Industrial']} industrial,\n{counts['Residential']:,} residential, {counts['Rest']} rest")
    for ax in axes:
        ax.title.set_fontsize(9.5)
    handles = [Patch(facecolor=industrial, label="Industrial, commercial, or retail land use. Reference patch: 60% of the patch or more"),
               Patch(facecolor=residential, label="Residential land use. Reference patch: 60% of the patch or more"),
               Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6, label="Right panel, clear: rest (WorldCover built-up on 10% of the patch or less)"),
               Patch(facecolor=UNSCORED, label="Right panel, dimmed: none of the three, not scored")]
    P.finish(fig, C.RESULTS / "berlin_land_use.jpg", legend=handles, ncol=2, fontsize=8.5, handlelength=1.1, columnspacing=1.6,
             title="The reference for industrial and residential ground on the Berlin scene: OpenStreetMap land use, and the patches scored with it")


def class_legend(reference_note=("Dimmed: no group covers 90%", "A group has the colour", "of its first class")):
    """Legend entries in one column per land-cover group, and the names of the column headers."""
    blank = lambda label: Patch(facecolor="none", edgecolor="none", label=label)
    rows = 1 + max(len(members) for _, members in GROUPS)
    handles = []
    for group, members in GROUPS:
        column = [blank(group)] + [Patch(facecolor=P.LAND_COVER[name], label=CLASS_NAME[name]) for name in members]
        handles += column + [blank(" ")] * (rows - len(column))
    handles += [blank("WorldCover panel"), Patch(facecolor=UNSCORED, label=reference_note[0])] + [blank(line) for line in reference_note[1:]]
    return handles, [group for group, _ in GROUPS] + ["WorldCover panel"]


def finish_maps(fig, path, title, handles, headers, columns):
    """Title above, the grouped class legend below with its column headers in bold, then save."""
    P.title_above(fig, title)
    legend = P.legend_below(fig, handles, ncol=columns, fontsize=8.5, handlelength=1.1, columnspacing=1.6, labelspacing=0.35)
    for text in legend.get_texts():
        if text.get_text() in headers:
            text.set_fontweight("bold")
    P.save(fig, path)


def draw():
    P.setup()
    data, saved, records = gather()
    classes = data["classes"]
    grid = tuple(saved["grid"])
    scene, _ = C.load_scene()
    extent = (0, scene.shape[1], scene.shape[0], 0)
    best_first = sorted(records, key=lambda k: -records[k]["berlin"])
    colours = [P.LAND_COVER[name] for name in classes]
    reference = saved["reference"].reshape(grid)
    reference_colours = [DIMMED] + [P.LAND_COVER[name] for name in COARSE_AS_CLASS]  # no clear group, then the five groups
    caption = lambda k: f"{SHORT[k]}\nEuroSAT {records[k]['eurosat']:.1f}%, Berlin {records[k]['berlin']:.0f}%"
    scene_title, reference_title = "Sentinel-2, 26 June 2026,\n20.5 km across,\nin no training set", "ESA WorldCover 2021,\npatches that are 90%\none land-cover group"

    # 1. Land cover predicted for the outside scene by every model.
    fig, axes, _ = map_grid(len(best_first) + 2)
    show(axes[0], scene, scene_title)
    tint(axes[1], scene, reference + 1, reference_colours, reference_title, alpha=0.72)
    for ax, key in zip(axes[2:], best_first):
        tint(ax, scene, saved[key].reshape(grid), colours, caption(key), alpha=0.72)
    handles, headers = class_legend()
    finish_maps(fig, C.RESULTS / "berlin_maps.jpg", "Land cover predicted for western Berlin by models trained only on EuroSAT patches, best agreement first",
                handles, headers, len(GROUPS) + 1)

    # 2. Where each model agrees with the reference.
    coarse = np.array([C.EUROSAT_TO_COARSE[c] for c in classes])
    fig, axes, _ = map_grid(len(best_first) + 2)
    show(axes[0], scene, scene_title)
    tint(axes[1], scene, reference + 1, reference_colours, reference_title, alpha=0.72)
    for ax, key in zip(axes[2:], best_first):
        state = np.where(reference >= 0, np.where(coarse[saved[key]].reshape(grid) == reference, 1, 2), 0)
        tint(ax, scene, state, [None, P.CORRECT, P.WRONG], caption(key), alpha=0.8)
    handles = P.error_handles("Same land-cover group as WorldCover", "Different group")
    handles.append(Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6, label="Clear: WorldCover gives the patch no group, not scored"))
    handles += [Patch(facecolor=P.LAND_COVER[members[0]], label=f"WorldCover panel: {group.lower()}") for group, members in GROUPS]
    handles.append(Patch(facecolor=UNSCORED, label="WorldCover panel, dimmed: no group covers 90%"))
    P.finish(fig, C.RESULTS / "berlin_agreement.jpg", layout={"h_pad": 1.6}, ncol=3, fontsize=8.5, legend=handles, handlelength=1.1, columnspacing=1.6,
             title="Berlin scene: agreement of each model with WorldCover on the patches that have a clear land-cover group")

    # 3. Accuracy on the EuroSAT test split against agreement on the outside scene.
    order = best_first[::-1]
    rows = [(records[k]["label"], records[k]["family"], records[k]["berlin"], records[k]["berlin_std"], records[k]["eurosat"]) for k in order]
    fig, ax = plt.subplots(figsize=(9.6, 0.4 * len(rows) + 2.3))
    P.dumbbell(ax, rows, "Percent", fmt="{:.0f}")
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY,
                    label="Berlin scene: mean agreement over land-cover groups (bar = 1 s.d. over runs)"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY,
                    markeredgewidth=1.6, label="EuroSAT test split: accuracy on 10 classes")]
    marks += P.family_handles([r[1] for r in rows])
    P.finish(fig, C.RESULTS / "eurosat_summary.png", legend=marks, ncol=2,
             title="EuroSAT test accuracy and agreement with WorldCover on the Berlin scene")

    tree_cover(data, saved, scene, extent, grid)
    three_class(scene, extent)
    land_use_reference(scene)
    voting(scene, extent)
    transfer_followups(scene)
    advantage()
    print("drew EuroSAT track", flush=True)


TREE_SHORT = {"qboost": "QBoost (stumps chosen by\na QUBO), 16 PCA features", "svm_reduced": "SVM (RBF),\n8 PCA features",
              "adaboost_stump_all": "AdaBoost, decision stumps,\n512 backbone features", "gradient_boosting_all": "Gradient boosting,\n512 backbone features",
              "adaboost_tree_angles": "AdaBoost, depth-3 trees,\n8 PCA features", "gradient_boosting_angles": "Gradient boosting,\n8 PCA features",
              "adaboost_mlp4_angles": "AdaBoost, MLPs of equal\nread-out width, 8 PCA features",
              "bagged_mlp4_angles": "Bagging, MLPs of equal\nread-out width, 8 PCA features"}


def voting(scene, extent):
    """Edge-aware voting on the patch grid: every model before and after, and four maps per task to look at."""
    path = C.RESULTS / "berlin_voting.json"
    if not path.exists():
        return
    data, voted = json.loads(path.read_text()), np.load(C.RESULTS / "berlin_voting_maps.npz")
    tasks, grid = data["tasks"], tuple(voted["grid"])
    setting = data["setting"]
    short = lambda task, key: ({**SHORT, **TREE_SHORT} if task == "tree" else SHORT)[key]

    # 1. Every model of every task, before and after the vote.
    fig, axes = plt.subplots(1, len(tasks), figsize=(19.5, 0.36 * max(len(t["models"]) for t in tasks.values()) + 2.2))
    for ax, (name, task) in zip(axes, tasks.items()):
        models = task["models"]
        order = sorted(models, key=lambda k: models[k]["after"])
        rows = [(short(name, k).replace("\n", " "), models[k]["family"], models[k]["after"], None, models[k]["before"]) for k in order]
        P.dumbbell(ax, rows, "Agreement with the reference (%)", fmt="{:.0f}", high=min(105, max(max(r[2], r[4]) for r in rows) + 7))
        for y, k in enumerate(order):
            ax.text(max(models[k]["after"], models[k]["before"]) + 1.0, y, f"{models[k]['gain']:+.1f}", va="center", fontsize=8.5, color=P.TEXT_SECONDARY)
        s = task["summary"]
        ax.set_title(f"{task['title']}: mean gain {s['mean_gain']:+.1f} points,\n{s['models_gaining']} of {s['models']} models gain", fontsize=10)
    fig.tight_layout(w_pad=1.5)
    marks = [Line2D([], [], marker="o", linestyle="", markersize=7, color=P.TEXT_SECONDARY, label="With edge-aware voting"),
             Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=P.SURFACE, markeredgecolor=P.TEXT_SECONDARY, markeredgewidth=1.6,
                    label="The model's own map")]
    marks += P.family_handles([m["family"] for task in tasks.values() for m in task["models"].values()])
    P.finish(fig, C.RESULTS / "berlin_voting.png", layout=False, legend=marks, ncol=3,
             title=f"Edge-aware voting on the Berlin scene: every model before and after, at one setting fixed in advance "
                   f"(radius {setting['radius_in_patches']} patches, range scale {setting['range_scale']})")

    # 2. Maps: four models per task, taken at fixed ranks of the agreement before voting, each with its voted map underneath.
    ten = json.loads((C.RESULTS / "eurosat.json").read_text())
    saved = {"ten": dict(np.load(C.RESULTS / "berlin_maps.npz")), "three": np.load(C.RESULTS / "berlin_three_maps.npz"),
             "tree": np.load(C.RESULTS / "berlin_tree_boosting.npz")}
    for kind, (key, _, _) in FOLLOW_UPS.items():
        if (C.RESULTS / f"berlin_full_input_{kind}.npz").exists():
            saved["ten"][key] = np.load(C.RESULTS / f"berlin_full_input_{kind}.npz")["prediction"]
    industrial, residential, forest = P.LAND_COVER["Industrial"], P.LAND_COVER["Residential"], P.RDBU(0.9)
    look = {"ten": ([P.LAND_COVER[name] for name in ten["classes"]], 0.72), "three": ([industrial, residential, None], 0.6), "tree": ([None, forest], 0.62)}
    for name, task in tasks.items():
        models, (colours, alpha) = task["models"], look[name]
        ranked = sorted(models, key=lambda k: -models[k]["before"])
        chosen = [ranked[i] for i in sorted({0, len(ranked) // 3, 2 * len(ranked) // 3, len(ranked) - 1})]
        fig, axes, _ = P.panel_grid(2 * (len(chosen) + 1), len(chosen) + 1, 3.1)
        axes = axes.reshape(2, len(chosen) + 1)
        show(axes[0, 0], scene, "Sentinel-2, 26 June 2026,\n20.5 km across")
        if name == "ten":
            tint(axes[1, 0], scene, saved["ten"]["reference"].reshape(grid) + 1, [DIMMED] + [P.LAND_COVER[c] for c in COARSE_AS_CLASS],
                 "Reference: ESA WorldCover,\npatches that are 90% one group", alpha=0.72)
        elif name == "three":
            tint(axes[1, 0], scene, np.load(C.RESULTS / "berlin_three_osm.npz")["reference"].reshape(grid) + 1, [DIMMED, industrial, residential, None],
                 "Reference: OpenStreetMap and\nWorldCover (dimmed: not scored)")
        else:
            show(axes[1, 0], saved["tree"]["tree_fraction"].reshape(grid), "Reference: WorldCover tree-cover\nfraction (red low, blue high)",
                 cmap=P.RDBU, vmin=0, vmax=1, extent=extent)
        for column, key in enumerate(chosen, start=1):
            m = models[key]
            tint(axes[0, column], scene, np.asarray(saved[name][key], dtype=int).reshape(grid), colours,
                 f"{short(name, key)}\nThe model's own map: {m['before']:.0f}%", alpha=alpha)
            tint(axes[1, column], scene, voted[f"{name}__{key}"].astype(int).reshape(grid), colours,
                 f"After voting: {m['after']:.0f}% ({m['gain']:+.1f} points),\n{m['patches_changed_percent']:.0f}% of the patches changed", alpha=alpha)
        if name == "ten":
            handles, headers = class_legend()
            finish_maps(fig, C.RESULTS / "berlin_voting_ten.jpg", "Ten classes on the Berlin scene, before (top) and after (bottom) edge-aware voting\n"
                        "Shown: the models ranked first, at one third, at two thirds, and last by agreement before voting",
                        handles, headers, len(GROUPS) + 1)
            continue
        if name == "three":
            handles = [Patch(facecolor=industrial, label="Industrial"), Patch(facecolor=residential, label="Residential"),
                       Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6, label="Clear: rest")]
            title = "Industrial, residential, or rest"
        else:
            handles = [Patch(facecolor=forest, label="Called forest"), Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6, label="Clear: not forest")]
            title = "Tree cover"
        P.finish(fig, C.RESULTS / f"berlin_voting_{name}.jpg", legend=handles, ncol=len(handles), fontsize=8.5, handlelength=1.1, columnspacing=1.6,
                 title=f"{title} on the Berlin scene, before (top) and after (bottom) edge-aware voting\n"
                       "Shown: the models ranked first, at one third, at two thirds, and last by agreement before voting")


def tree_cover(data, saved, scene, extent, grid):
    """Forest or not on the Berlin scene: QBoost next to the conventional and the circuit ensembles."""
    tree = data["tree_cover"]
    path = C.RESULTS / "tree_cover_boosting.json"
    forest = P.RDBU(0.9)  # the colour of a high tree-cover fraction
    decision = lambda ax, values, title: tint(ax, scene, np.asarray(values, int).reshape(grid), [None, forest], title, alpha=0.62)
    fraction = {"cmap": P.RDBU, "vmin": 0, "vmax": 1, "extent": extent}
    if not path.exists():
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.6), layout="compressed")
        show(axes[0], scene, "Sentinel-2, 26 June 2026\n")
        image = show(axes[1], saved["tree_fraction"].reshape(grid), "WorldCover 2021:\ntree-cover fraction of each patch", **fraction)
        decision(axes[2], saved["tree_qboost"], "QBoost (QUBO, simulated annealing): patches called forest in blue\n"
                 f"Agrees with WorldCover on {tree['berlin_agreement']:.0f}% of {tree['berlin_patches_compared']} clear patches")
        for ax in axes:
            ax.title.set_fontsize(9.5)
        P.colourbar(fig, image, axes[1], "Tree-cover fraction", fraction=0.046, pad=0.03, shrink=0.82)
        P.save(fig, C.RESULTS / "berlin_tree_cover.jpg")
        return
    boosted = json.loads(path.read_text())
    models, maps = boosted["models"], np.load(C.RESULTS / "berlin_tree_boosting.npz")
    order = [k for k in ("qboost", "adaboost_stump_all", "gradient_boosting_all", "svm_reduced", "adaboost_circuit_angles",
                         "bagged_circuit_angles", "adaboost_mlp4_angles", "bagged_mlp4_angles") if k in models]
    fig, axes, _ = P.panel_grid(len(order) + 2, 5, 3.1)
    show(axes[0], scene, "Sentinel-2, 26 June 2026")
    image = show(axes[1], saved["tree_fraction"].reshape(grid), "WorldCover 2021: tree-cover fraction of each patch", **fraction)
    label = {**SHORT, **TREE_SHORT}
    for ax, key in zip(axes[2:], order):
        m = models[key]
        decision(ax, maps[key], f"{label[key]}\nEuroSAT {m['eurosat_accuracy']['mean']:.1f}%, "
                 f"Berlin {m['berlin_agreement']['mean']:.0f} ± {m['berlin_agreement']['std']:.0f}%")
    P.colourbar(fig, image, list(axes[:len(order) + 2]), "WorldCover tree-cover fraction (second panel)",
                fraction=0.016, pad=0.012, shrink=0.6)
    P.finish(fig, C.RESULTS / "berlin_tree_cover.jpg",
             title=f"Tree cover on the Berlin scene: patches called forest are tinted blue; models trained on the same "
                   f"{boosted['protocol']['training_patches']:,} EuroSAT patches\nBerlin: agreement with WorldCover on "
                   f"{boosted['protocol']['berlin_patches_compared']:,} patches that are almost all or almost no tree cover (mean ± 1 s.d. of 3 draws)")


def three_class(scene, extent):
    """Industrial, residential, or rest: the Berlin maps of every model, and a table of recalls and agreement."""
    path = C.RESULTS / "eurosat_three.json"
    if not path.exists():
        return
    data, saved = json.loads(path.read_text()), np.load(C.RESULTS / "berlin_three_maps.npz")
    classes, records, grid = data["classes"], data["methods"], tuple(saved["grid"])
    # With OpenStreetMap land use (score_three.py) all three classes have a reference on the scene; without it, only built-up or not.
    path = C.RESULTS / "eurosat_three_osm.json"
    osm = json.loads(path.read_text()) if path.exists() else None
    berlin = (lambda k: osm["methods"][k]["balanced_agreement"]) if osm else (lambda k: records[k]["berlin"]["balanced_agreement"])
    best_first = sorted(records, key=lambda k: -berlin(k))
    built_up, colours = "#4d4d4d", [{"Rest": P.OTHER_COVER}.get(c) or P.LAND_COVER[c] for c in classes]
    tints = colours[:2] + [None]  # rest is left clear, so the image shows where a model sees neither class
    caption = lambda k: f"{SHORT[k]}\nEuroSAT {records[k]['eurosat_balanced_accuracy']:.1f}%, Berlin {berlin(k):.0f}%"
    clear = Patch(facecolor="#ffffff", edgecolor="#b5b5b5", linewidth=0.6)

    fig, axes, _ = map_grid(len(best_first) + 2)
    show(axes[0], scene, "Sentinel-2, 26 June 2026,\n20.5 km across,\nin no training set")
    if osm:
        reference = np.load(C.RESULTS / "berlin_three_osm.npz")["reference"]
        tint(axes[1], scene, reference.reshape(grid) + 1, [DIMMED] + tints,
             "Reference: OpenStreetMap\nland use for industrial and\nresidential, WorldCover for rest")
        counts = osm["protocol"]["reference_patches"]
        clear.set_label("Clear: rest, the other eight EuroSAT classes. Reference: WorldCover built-up on 10% of the patch or less")
        handles = [Patch(facecolor=colours[0], label="Industrial. Reference: industrial, commercial, or retail land use on 60% of the patch or more"),
                   Patch(facecolor=colours[1], label="Residential. Reference: residential land use on 60% of the patch or more"), clear,
                   Patch(facecolor=UNSCORED, label="Reference panel, dimmed: none of the three, not scored")]
        scored = (f"Berlin: mean recall on {counts['Industrial']:,} industrial, {counts['Residential']:,} residential, "
                  f"and {counts['Rest']:,} rest patches of the reference.")
    else:
        tint(axes[1], scene, saved["reference"].reshape(grid) + 1, [DIMMED, None, built_up],
             "ESA WorldCover 2021:\nbuilt-up patches and\npatches of other land cover")
        counts = data["protocol"]["reference_patches"]
        clear.set_label("Clear: rest, the other eight EuroSAT classes; in the WorldCover panel, at most 10% built-up")
        handles = [Patch(facecolor=colours[0], label="Industrial"), Patch(facecolor=colours[1], label="Residential"), clear,
                   Patch(facecolor=built_up, label="WorldCover panel: at least 60% built-up (it has no industrial class)"),
                   Patch(facecolor=UNSCORED, label="WorldCover panel, dimmed: in between, not scored")]
        scored = f"Berlin: built-up against other land cover on {counts['Built-up']:,} + {counts['Other land cover']:,} WorldCover patches."
    for ax, key in zip(axes[2:], best_first):
        tint(ax, scene, saved[key].reshape(grid), tints, caption(key))
    P.finish(fig, C.RESULTS / "berlin_three_maps.jpg", legend=handles, ncol=2, fontsize=8.5, handlelength=1.1, columnspacing=1.6,
             title="Industrial, residential, or rest: western Berlin as seen by models trained only on EuroSAT patches, best agreement first\n"
                   f"EuroSAT: mean recall of the three classes on the test split. {scored}\n"
                   "For the three CNNs, which were trained three times, the map is the first run and the numbers are means over the runs.")

    # Recall of each class on the EuroSAT test split, and agreement with WorldCover on the Berlin scene.
    order = sorted(records, key=lambda k: -records[k]["eurosat_balanced_accuracy"])
    spread = lambda key, name: records[key].get(name, 0.0) if records[key]["training_runs"] > 1 else np.nan
    left = np.array([records[k]["eurosat_recall"] + [records[k]["eurosat_balanced_accuracy"]] for k in order])
    left_spread = np.array([[np.nan] * len(classes) + [spread(k, "eurosat_balanced_accuracy_std")] for k in order])
    labels = [records[k]["label"] for k in order]
    if osm:
        scores = osm["methods"]
        right = np.array([scores[k]["recall"] + [scores[k]["balanced_agreement"]] for k in order])
        right_spread = np.array([[np.nan] * len(classes) + [scores[k]["balanced_agreement_std"] if scores[k]["training_runs"] > 1 else np.nan] for k in order])
        right_columns, right_title = classes + ["Mean of the\nthree recalls"], "Berlin scene: recall against OpenStreetMap land use and WorldCover (%)"
    else:
        right = np.array([[records[k]["berlin"][m] for m in ("built_up_found", "other_cover_kept", "balanced_agreement")] for k in order])
        right_spread = np.array([[np.nan, np.nan, spread(k, "berlin_balanced_agreement_std")] for k in order])
        right_columns, right_title = ["Built-up patches\nfound", "Other land cover\nleft as rest", "Mean of\nthe two"], "Berlin scene against WorldCover (%)"
    fig, axes = plt.subplots(1, 2, figsize=(9.2 + 1.35 * right.shape[1], 0.4 * len(order) + 2.4), sharey=True,
                             gridspec_kw={"width_ratios": (left.shape[1], right.shape[1])})
    image = P.heat_table(axes[0], left, labels, classes + ["Mean of the\nthree recalls"], low=40, high=100, spread=left_spread)
    P.heat_table(axes[1], right, labels, right_columns, low=40, high=100, spread=right_spread)
    axes[0].set_title("EuroSAT test split: recall of each class (%)", fontsize=10)
    axes[1].set_title(right_title, fontsize=10)
    # A family mark beside each row label, since the labels stay in text colour.
    axes[0].tick_params(axis="y", pad=17)
    axes[0].scatter([-0.022] * len(order), range(len(order)), s=42, marker="s", color=[P.FAMILY[records[k]["family"]] for k in order],
                    transform=axes[0].get_yaxis_transform(), clip_on=False, zorder=5)
    fig.tight_layout(w_pad=0.6)
    P.colourbar(fig, image, axes, "Percent", fraction=0.018, pad=0.012)
    P.finish(fig, C.RESULTS / "eurosat_three_summary.png", layout=False, legend=P.family_handles([records[k]["family"] for k in order]), ncol=4,
             title="Industrial, residential, or rest: every model on the EuroSAT test split and on the Berlin scene")


def advantage():
    """Capacity, generalization, and the case for a quantum advantage, as measured by quantum-advantage-checker."""
    from qc4eo import advantage_plots as AP

    path = C.RESULTS / "eurosat_advantage.json"
    if not path.exists():
        return
    data = json.loads(path.read_text())
    top = AP.sizes(data)[-1]
    protocol, declared = data["protocol"], data["protocol"]["declared"]
    draws, diagnostic = protocol["training_draws"], protocol["diagnostic_draws"]
    package = f"quantum-advantage-checker {data['checker']['version']}"
    measured = f"{top} training images per class; mean of {draws} training draws, bar = 1 s.d."
    diagnosed = f"{top} training images per class; mean of {diagnostic} training draws, bar = 1 s.d."
    gate = [key for key, model in data["models"].items() if model["group"] == "gate"]
    on_features = [key for key in gate if data["models"][key]["inputs"] != "the 64 x 64 image"]
    on_images = [key for key in gate if key not in on_features]
    small = lambda ax, text: ax.set_title(text, fontsize=10)
    berlin = "Agreement with WorldCover on the Berlin scene (%)"

    # --- capacity -----------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    order = AP.capacity_dots(axes[0], data, top)
    small(axes[0], "How much of each read-out the training images excite")
    named = ("logistic", "quantum_kernel_zz", "quantum_kernel_product", "quantum_transfer", "hybrid_cnn_product")
    AP.capacity_scatter(axes[1], data, top, "test", "Accuracy on the EuroSAT test split (%)", named)
    small(axes[1], "Capacity against accuracy on the test split")
    AP.capacity_scatter(axes[2], data, top, "berlin_balanced", berlin, named)
    small(axes[2], "Capacity against agreement on the Berlin scene")
    fig.tight_layout(w_pad=1.6)
    handles = AP.family_legend(data, order, [AP._filled(label="Effective dimension / parameters (Abbas et al. 2021)"),
                                             AP._open(label="Ridge effective degrees of freedom / parameters")])
    P.finish(fig, C.RESULTS / "eurosat_advantage_capacity.png", layout=False, legend=handles, ncol=4,
             title=f"EuroSAT: capacity of every model's read-out on its training images, computed by {package}\n"
                   f"{diagnosed} A kernel machine has one parameter per training image")

    # --- generalization, measured ----------------------------------------------------------------
    curves = ["logistic", "svm_reduced", "cnn_control", "quantum_transfer", "quantum_kernel_product", "quantum_kernel_zz",
              "quantum_extreme_learning", "hybrid_cnn_product"]
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.6), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    AP.accuracy_dots(axes[0], data, top, "train", "test", "berlin_balanced", "Percent", low=0)
    small(axes[0], "From the training images to the test split and to another scene")
    AP.learning_curves(axes[1], data, "test", curves, "Accuracy on the EuroSAT test split (%)", "Training images per class")
    small(axes[1], "EuroSAT test split against the number of labels")
    AP.learning_curves(axes[2], data, "berlin_balanced", curves, berlin, "Training images per class")
    small(axes[2], "Berlin scene against the number of labels")
    fig.tight_layout(w_pad=1.6)
    axes[1].get_legend().remove()  # one legend for the two panels, beside the right one
    axes[2].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.2)
    handles = AP.family_legend(data, data["models"], [
        Line2D([], [], linestyle="none", marker="|", color=P.TEXT_SECONDARY, markersize=11, markeredgewidth=1.8, label="On the training images"),
        AP._open(label="EuroSAT test split"), AP._filled(label="Berlin scene, agreement with WorldCover")])
    P.finish(fig, C.RESULTS / "eurosat_advantage_generalization.png", layout=False, legend=handles, ncol=3,
             title="EuroSAT: generalization, measured on the training images, on the test split, and on a Sentinel-2 scene of Berlin\n"
                   f"{measured} Every model is trained on the same draws, unlike run.py")

    # --- generalization, from the training images alone ---------------------------------------------
    kernels = ["logistic", "svm_reduced", "rff_control", "quantum_kernel_product", "quantum_kernel_zz", "quantum_extreme_learning"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
    order = AP.alignment_dots(axes[0], data, top)
    small(axes[0], "Does the kernel point at the labels?")
    AP.complexity_curves(axes[1], data, top, kernels)
    small(axes[1], "Model complexity against its training-error term (lower left is better)")
    fig.tight_layout(w_pad=1.6)
    handles = AP.family_legend(data, order, [AP._filled(label="Kernel-target alignment (Cortes et al. 2012)"),
                                             AP._open(label="Share of the labels in the kernel's 10 leading directions (Canatar et al. 2021)")])
    P.finish(fig, C.RESULTS / "eurosat_advantage_diagnostics.png", layout=False, legend=handles, ncol=2,
             title=f"EuroSAT: generalization, predicted from the training images alone, computed by {package}\n"
                   f"{diagnosed}\nRight: s_K of Huang et al. (2021) at regularization 0.001 to 10, left to right along each curve")

    # --- the case for a quantum advantage ----------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.4))
    AP.geometry_lines(axes[0, 0], data, "svm_reduced", gate)
    small(axes[0, 0], "Can an RBF kernel on 8 PCA features stand in for the model?")
    for j, (keys, name) in enumerate(((on_features, "models on backbone features"), (on_images, "models on the image")), start=1):
        AP.paired_differences(axes[0, j], data["quality_comparisons"]["test"], keys, "Training images per class",
                              "Gate model minus its strongest classical comparator (points)")
        small(axes[0, j], f"EuroSAT test split, {name}; band = tolerance of {declared['accuracy_epsilon']:g} points")
        AP.paired_differences(axes[1, j], data["quality_comparisons"]["berlin_balanced"], keys, "Training images per class",
                              "Gate model minus its strongest classical comparator (points)")
        small(axes[1, j], f"Berlin scene, {name}")
    AP.frontier_steps(axes[1, 0], data, {"gate": ("Best gate model", P.FAMILY["gate"], "s")}, "Accuracy target on the EuroSAT test split (%)",
                      "Fewest training images that reach it")
    small(axes[1, 0], f"Labels needed: at most {100 * declared['max_failure_probability']:.0f}% of the draws may miss the target")
    fig.tight_layout(w_pad=1.6, h_pad=2.0)
    handles = [Line2D([], [], color=P.NEUTRAL, linewidth=1.3, linestyle=(0, (5, 3)), label=f"Top left: declared threshold, g = {declared['g_threshold_share_of_sqrt_rows']:g} sqrt(N)"),
               Line2D([], [], color=P.NEUTRAL, linewidth=1.0, linestyle=(0, (1, 2)), label="Top left: g = sqrt(N)"),
               AP._open(P.SERIES[0], "Top left: training-error term above 0.045, so g says nothing")]
    P.finish(fig, C.RESULTS / "eurosat_advantage_quantum.png", layout=False, legend=handles, ncol=3,
             title=f"EuroSAT: the case for a quantum advantage, as {package} assesses it\n"
                   f"Geometric difference of Huang et al. (2021): mean of {diagnostic} draws. Paired tests and labels needed: {draws} draws, bar = 95% interval\n"
                   "Circuits simulated exactly; no hardware run time is estimated")

    # --- the checker's verdicts, and the seconds they rest on ---------------------------------------
    references = list(data["quality_comparisons"]["test"])
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 0.46 * len(references) + 2.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    AP.verdict_table(axes[0], data["quality_comparisons"]["test"], references, "Training images per class")
    small(axes[0], "Verdict on the EuroSAT test split")
    AP.verdict_table(axes[1], data["quality_comparisons"]["berlin_balanced"], references, "Training images per class")
    small(axes[1], "Verdict on the Berlin scene")
    axes[1].set_yticklabels([])
    AP.seconds_dots(axes[2], data, top, gate)
    small(axes[2], f"Seconds at {top} training images per class")
    fig.tight_layout(w_pad=1.4)
    P.finish(fig, C.RESULTS / "eurosat_advantage_verdicts.png", layout=False, legend=AP.verdict_handles() + AP.seconds_handles(), ncol=2,
             title=f"EuroSAT: verdict of {package} on each model against classical comparators on the same inputs\n"
                   f"Tolerance {declared['accuracy_epsilon']:g} points, paired one-sided t tests over {draws} draws, Holm-adjusted over the sizes, "
                   f"level {declared['alpha']:g}")


def transfer_panels(ax, scene, reference, scored, models, colours, title, patch, stride):
    """Show a map reference, predictions and errors on one common patch grid."""
    top, bottom = ax
    tint(top[0], scene, np.where(scored, reference + 1, 0), [DIMMED, *colours], title, patch=patch, stride=stride)
    show(bottom[0], scene, "Sentinel-2 true colour")
    present = np.unique(reference[scored])
    for column, (label, prediction) in enumerate(models, start=1):
        correct = prediction == reference
        mean_recall = np.mean([correct[scored & (reference == category)].mean() for category in present])
        tint(top[column], scene, prediction + 1, [DIMMED, *colours], f"{label}\n{mean_recall:.1%} balanced agreement",
             patch=patch, stride=stride)
        error = np.where(scored, np.where(correct, 1, 2), 0)
        tint(bottom[column], scene, error, [None, P.CORRECT, P.WRONG], "Agreement with the reference",
             alpha=0.8, patch=patch, stride=stride)
    for column in range(1 + len(models), len(top)):
        top[column].set_axis_off()
        bottom[column].set_axis_off()


def transfer_legend(classes, colours):
    handles = [Patch(facecolor=color or P.SURFACE, edgecolor=P.GRID, label=name) for name, color in zip(classes, colours)]
    handles.extend(P.error_handles("Agrees with the reference", "Differs from the reference"))
    handles.append(Patch(facecolor=UNSCORED, label="Dimmed reference pixels are unscored"))
    return handles


def transfer_followups(berlin=None):
    """Draw the spatial-voting and multispectral transfer comparisons from saved maps."""
    path, maps = C.RESULTS / "berlin_soft_voting.json", C.RESULTS / "berlin_soft_voting_maps.npz"
    if path.exists() and maps.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
        if berlin is None:
            berlin = C.load_scene()[0]
        forest = P.RDBU(0.83)
        specs = {
            "tree": ("ESA WorldCover 2021 · Tree cover", [None, forest]),
            "three": ("OpenStreetMap / WorldCover · Land use", [P.LAND_COVER["Industrial"], P.LAND_COVER["Residential"], None]),
        }
        defaults = {"classical_reference": "Archived classical comparison", "baseline": "Classical baseline",
                    "calibrated": "Calibrated without voting", "hard": "Hard voting", "soft": "Soft probability voting"}
        with np.load(maps) as data:
            cases = [task for task in specs if f"test__{task}" in data]
            if cases:
                columns = 1 + max(sum(f"{key}__{task}" in data for key in defaults) for task in cases)
                fig, grid, _ = P.panel_grid(2 * columns * len(cases), columns, 2.65)
                grid = grid.reshape(-1, columns)
                for index, task in enumerate(cases):
                    title, colours = specs[task]
                    labels = info["tasks"][task]["map_model_labels"]
                    models = [(labels.get(key, name), data[f"{key}__{task}"])
                              for key, name in defaults.items() if f"{key}__{task}" in data]
                    transfer_panels(grid[2 * index:2 * index + 2], berlin, data[f"truth__{task}"], data[f"test__{task}"].astype(bool),
                                    models, colours, title, 64, 32)
                names = ["Clear · other cover", "Forest", "Industrial", "Residential"]
                colours = [None, forest, P.LAND_COVER["Industrial"], P.LAND_COVER["Residential"]]
                output = C.RESULTS / "berlin_soft_voting_comparison.jpg"
                print("wrote", P.finish(fig, output, title="Berlin · Classical baseline and spatial voting (first draw)",
                                        legend=transfer_legend(names, colours), ncol=4), flush=True)

    path, maps = C.RESULTS / "multispectral_transfer.json", C.RESULTS / "multispectral_transfer.npz"
    if not path.exists() or not maps.exists():
        return
    info = json.loads(path.read_text(encoding="utf-8"))
    classes = info["classes"]
    colours = [P.LAND_COVER[dict(GROUPS)[category][0]] for category in classes]
    baseline = info["strongest_baseline"]
    order = [baseline] + [model for model in info["models"] if model != baseline]
    with np.load(maps) as data:
        for case in info["cases"]:
            key = case["key"]
            scene = data[f"{key}_rgb"]
            models = [(info["models"][model], data[f"{key}_{model}"]) for model in order if f"{key}_{model}" in data]
            if not models:
                continue
            columns = 1 + len(models)
            fig, axes, _ = P.panel_grid(2 * columns, columns, 3.05, scene.shape[0] / scene.shape[1])
            transfer_panels(axes.reshape(-1, columns), scene, data[f"{key}_truth"], data[f"{key}_valid"].astype(bool), models,
                            colours, "ESA WorldCover 2021 reference", info["patch_size"], info["stride"])
            title = f"{case['city']} · {case['date']} · Held-out land cover ({case['map_budget']} labels per class, draw {case['map_draw']})"
            output = C.RESULTS / f"multispectral_transfer_{key}_comparison.jpg"
            print("wrote", P.finish(fig, output, title=title, legend=transfer_legend(classes, colours), ncol=4), flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["advantage"]:  # only the figures of advantage_check.py, which need no data file
        P.setup()
        advantage()
        print("drew the capacity, generalization, and quantum-advantage figures", flush=True)
    elif sys.argv[1:] == ["followups"]:
        P.setup()
        transfer_followups()
    else:
        draw()
