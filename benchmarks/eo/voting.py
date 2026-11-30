"""Edge-aware voting on the Berlin scene: every saved map of every EuroSAT model, before and after.

    python benchmarks/eo/voting.py

The voting method of ``hyperspectral/bilateral_vote.py`` (after the bilateral filter of Tomasi &
Manduchi 1998) lets each prediction take the weighted majority of the predictions around it,
with weights that fall with distance and with dissimilarity in a guide image. On the
hyperspectral scenes it post-processes one SVM. Here it post-processes the map that each EuroSAT
model predicted for the Berlin scene, in all three tasks: ten classes, three classes
(industrial, residential, rest), and tree cover. What had to be adapted:

* The grid is the grid of patches, 63 x 63 cells of 320 m, not a grid of pixels. Patches overlap
  their neighbours by half.
* The guide is eight whitened principal components of the backbone features of each patch, with
  scaling and directions fitted on the EuroSAT training patches (the labelled source), as the
  hyperspectral runs fit theirs on the labelled pixels.
* The setting cannot be chosen on training data: EuroSAT patches are independent images with no
  neighbours, so there are no training folds on which a vote could be validated. One setting is
  therefore fixed here, before any map was scored: a radius of 2 patches, which reaches the
  patches that overlap the centre patch and the ones that touch it, and a range scale of 1.0, the
  value the training folds chose most often on Indian Pines. Nine neighbouring settings are
  reported beside it so that the dependence on this choice can be seen; none of them is selected.

Nothing is trained. The references (WorldCover, and OpenStreetMap land use for the three-class
task) are used only to score, and agreement with them is indicative, not an accuracy. For the
models trained three times, every saved run is voted and scored; the ten-class run saved only the
first run of those models. Not applicable: the EuroSAT test split (independent patches, no
neighbours) and the climate demos (no class maps).

Writes ``berlin_voting.json`` and the voted maps to ``berlin_voting_maps.npz``; ``figures_eo.py``
draws them.
"""
from __future__ import annotations

import json

import numpy as np

import common as C
from qc4eo.voting import bilateral_votes, whitened_guide
from score_three import score as three_class_score

PRIMARY = (2, 1.0)  # radius in patches, range scale: fixed before any map was scored
NEIGHBOURING = [(radius, sigma) for radius in (1, 2, 3) for sigma in (0.5, 1.0, float("inf"))]
FOLLOW_UPS = {"product": ("product_all", "Quantum kernel, product state, all 512 backbone features (Nyström)", "gate"),
              "rbf": ("rbf_all", "RBF kernel, all 512 backbone features (Nyström), matched control", "classical")}
number = lambda sigma: "inf" if np.isinf(sigma) else sigma


def main():
    images, labels, _ = C.load_eurosat()
    train, _ = C.stratified_split(labels)
    features = C.cached_features("eurosat", images)
    scene, _ = C.load_scene()
    patches, grid = C.cut_patches(C.match_statistics(scene, images[train]))
    guide = whitened_guide(features[train], C.backbone_features(patches))
    del images, patches

    def vote(prediction, classes, setting=PRIMARY):
        """Voted map for a map of classes 0..classes-1."""
        return bilateral_votes(np.asarray(prediction, dtype=int) + 1, guide, grid, classes, *setting) - 1

    tasks = {}

    # Ten classes, scored on the five land-cover groups of WorldCover.
    ten = json.loads((C.RESULTS / "eurosat.json").read_text())
    saved = dict(np.load(C.RESULTS / "berlin_maps.npz"))
    records = {key: (r["label"], r["family"]) for key, r in ten["methods"].items()}
    for kind, (key, label, family) in FOLLOW_UPS.items():
        path = C.RESULTS / f"berlin_full_input_{kind}.npz"
        if path.exists():
            records[key], saved[key] = (label, family), np.load(path)["prediction"]
    reference = saved["reference"]
    coarse = np.array([C.EUROSAT_TO_COARSE[c] for c in ten["classes"]])
    groups = [g for g in range(len(C.COARSE)) if (reference == g).any()]
    tasks["ten"] = {
        "title": "Ten classes", "classes": len(ten["classes"]), "records": records,
        "runs": {key: saved[f"{key}__runs"] if f"{key}__runs" in saved else saved[key][None] for key in records},
        "score": lambda p: 100.0 * float(np.mean([(coarse[p][reference == g] == g).mean() for g in groups])),
        "scored_on": "agreement with ESA WorldCover on patches that are 90% one land-cover group, mean over the groups",
    }

    # Industrial, residential, or rest, scored on OpenStreetMap land use and WorldCover.
    three = json.loads((C.RESULTS / "eurosat_three.json").read_text())
    saved = np.load(C.RESULTS / "berlin_three_maps.npz")
    reference_three = np.load(C.RESULTS / "berlin_three_osm.npz")["reference"]
    tasks["three"] = {
        "title": "Industrial, residential, or rest", "classes": len(three["classes"]),
        "records": {key: (r["label"], r["family"]) for key, r in three["methods"].items()},
        "runs": {key: saved[f"{key}__runs"] if f"{key}__runs" in saved.files else saved[key][None] for key in three["methods"]},
        "score": lambda p: three_class_score(p, reference_three)["balanced_agreement"],
        "scored_on": "mean recall of the three reference classes: OpenStreetMap land use for industrial and residential, WorldCover for rest",
    }

    # Forest or not, scored on WorldCover's tree-cover fraction.
    tree = json.loads((C.RESULTS / "tree_cover_boosting.json").read_text())
    saved = np.load(C.RESULTS / "berlin_tree_boosting.npz")
    fraction = saved["tree_fraction"]
    clear, truth = (fraction > 0.9) | (fraction < 0.1), fraction > 0.5
    tasks["tree"] = {
        "title": "Tree cover", "classes": 2, "records": {key: (m["label"], m["family"]) for key, m in tree["models"].items()},
        "runs": {key: saved[key].astype(int)[None] for key in tree["models"]},
        "score": lambda p: 100.0 * float((p.astype(bool)[clear] == truth[clear]).mean()),
        "scored_on": "agreement with ESA WorldCover on patches that are at least 90% or at most 10% tree cover",
    }

    payload = {
        "method": "Edge-aware (bilateral) voting of each model's hard predictions on the grid of patches, guided by eight whitened "
                  "principal components of the patches' backbone features",
        "paper": "Tomasi & Manduchi 1998, Bilateral filtering for gray and color images",
        "setting": {"radius_in_patches": PRIMARY[0], "range_scale": PRIMARY[1],
                    "fixed_how": "Before any map was scored. EuroSAT training patches are independent images without neighbours, so there are "
                                 "no training folds to choose a setting on. Radius 2 reaches the patches that overlap or touch the centre "
                                 "patch; range scale 1.0 is the value the training folds chose most often on Indian Pines."},
        "adaptations": "Grid of 63 x 63 patches of 640 m at a stride of 320 m instead of a grid of pixels; guide fitted on the EuroSAT "
                       "training patches; one region, so a vote may come from any neighbour.",
        "not_applicable": {"EuroSAT test split": "independent patches with no spatial arrangement: a patch has no neighbours to vote",
                           "Climate demos": "they produce no class maps"},
        "caveats": "One scene. The references are themselves maps, so a change in agreement is indicative. Models trained once have one "
                   "map; a paired change on one map has no spread. The ten-class run saved only the first training run of the CNNs.",
        "tasks": {},
    }
    maps = {}
    for name, task in tasks.items():
        models = {}
        for key, (label, family) in task["records"].items():
            runs = task["runs"][key]
            voted = [vote(run, task["classes"]) for run in runs]
            before, after = [task["score"](run) for run in runs], [task["score"](run) for run in voted]
            gains = np.array(after) - np.array(before)
            models[key] = {"label": label, "family": family, "training_runs": len(runs),
                           "before": float(np.mean(before)), "after": float(np.mean(after)), "gain": float(gains.mean()),
                           "gain_std": float(gains.std()), "patches_changed_percent": 100.0 * float(np.mean([(v != r).mean() for v, r in zip(voted, runs)]))}
            maps[f"{name}__{key}"] = voted[0].astype(np.uint8)
            print(f"{name:5s} {label[:58]:58s} {models[key]['before']:5.1f} -> {models[key]['after']:5.1f}  ({models[key]['gain']:+.1f})", flush=True)
        gain = np.array([m["gain"] for m in models.values()])
        neighbouring = []
        for setting in NEIGHBOURING:  # every model's first run, at the settings around the fixed one
            change = np.array([task["score"](vote(task["runs"][key][0], task["classes"], setting)) - task["score"](task["runs"][key][0]) for key in models])
            neighbouring.append({"radius_in_patches": setting[0], "range_scale": number(setting[1]), "mean_gain": float(change.mean()),
                                 "smallest_gain": float(change.min()), "largest_gain": float(change.max()), "models_gaining": int((change > 0).sum())})
        payload["tasks"][name] = {
            "title": task["title"], "scored_on": task["scored_on"], "models": models,
            "summary": {"models": len(models), "mean_before": float(np.mean([m["before"] for m in models.values()])),
                        "mean_after": float(np.mean([m["after"] for m in models.values()])), "mean_gain": float(gain.mean()),
                        "smallest_gain": float(gain.min()), "largest_gain": float(gain.max()), "models_gaining": int((gain > 0).sum()),
                        "models_losing": int((gain < 0).sum())},
            "neighbouring_settings": neighbouring,
        }
        print(f"{name}: mean gain {gain.mean():+.1f} points, {int((gain > 0).sum())} of {len(gain)} models gain", flush=True)
    (C.RESULTS / "berlin_voting.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(C.RESULTS / "berlin_voting_maps.npz", grid=np.array(grid), **maps)
    print("wrote", C.RESULTS / "berlin_voting.json")


if __name__ == "__main__":
    main()
