"""Edge-aware voting on the saved map of every hyperspectral model, not only the SVM.

    python benchmarks/hyperspectral/voting_models.py

The voting runs so far post-process one SVM. This script applies the same vote to every map that
was saved for a whole scene: the 13 methods of ``run.py`` and the 12 boosting and bagging
ensembles of ``boosting.py`` on the held-out blocks of Pavia University and Indian Pines, and the
three models of ``standard_split.py`` on the Indian Pines standard sets. The question is whether
the vote lifts quantum-kernel, circuit, annealing, and classical maps alike.

Nothing is trained, and nothing is chosen here. A setting tuned for each model would need that
model refitted on training folds, which for the circuits takes hours. The vote therefore uses,
for every model, the setting that the training folds chose for the SVM of the same scene,
protocol, and training draw, with the guide that run used:

* held-out blocks of Indian Pines and Pavia University: ``bilateral_vote.py`` and
  ``pavia_bilateral_transfer.py``, training draw 0;
* Indian Pines standard sets: ``voting_standard.py``.

That setting was chosen for the SVM's errors and may suit another model less well, so the gains
of the other models are, if anything, understated. Before any other map is touched, the script
votes the SVM map of those runs and checks that it reproduces their voted map exactly. Only maps
with a prediction for every pixel are used, because unlabelled neighbours vote too; the maps saved
by ``features_study.py`` hold predictions on labelled pixels only and are left out. One training
draw was saved, so each model has one map and a paired change without a spread.

Writes ``voting_models.json`` and the voted maps to ``voting_models_maps.npz``; ``figures.py``
draws them.
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy.ndimage import uniform_filter

from common import RESULTS, Scene, StandardScene, save_json, score
from local_context import matrices
from pavia_bilateral_transfer import block_means
from qc4eo.voting import bilateral_votes_many, whitened_guide

load = lambda name: json.loads((RESULTS / name).read_text())
number = lambda value: float("inf") if value == "inf" else value


def held_out(name):
    """Scene, guide, regions, setting, and the SVM maps to reproduce, for the held-out blocks of one scene (training draw 0)."""
    scene = Scene(name)
    train = scene.sample_training(100, 0)
    if name == "indian_pines":
        selection = load("indian_pines_bilateral_selection.json")
        chosen = next(s for s in selection["selections"] if s["protocol"] == "blocks" and s["seed"] == 0)
        radius, sigma, _ = selection["settings"][chosen["selected"]]
        feature = load("indian_pines_local_context.json")["protocols"]["blocks"]["runs"][0]["selected"]
        x = matrices(scene, True)[feature]
        saved, source = np.load(RESULTS / "indian_pines_bilateral_maps.npz"), "bilateral_vote.py"
    else:
        run = load("pavia_bilateral_transfer.json")["runs"][0]
        radius, sigma = run["filter"]
        feature = run["selected_feature"]
        x = block_means(scene) if feature == "mean3" else scene.cube
        saved, source = np.load(RESULTS / "pavia_bilateral_transfer_maps.npz"), "pavia_bilateral_transfer.py"
    regions = np.where(~scene.train_region, scene.block_id, -1)
    base, boost = load(f"{name}.json")["methods"], load(f"{name}_boosting.json")["methods"]
    maps = {**dict(np.load(RESULTS / f"{name}_maps.npz")), **dict(np.load(RESULTS / f"{name}_boosting_maps.npz"))}
    records = {key: (r["label"], r["family"]) for key, r in {**base, **boost}.items() if key in maps}
    return {"scene": scene, "title": f"{scene.title}, held-out blocks", "guide": whitened_guide(x[train], x), "regions": regions,
            "setting": (int(radius), float(number(sigma))), "feature": feature, "source": source, "test": scene.test_index, "scored": ~scene.train_region,
            "check": (saved["baseline"], saved["selected"]), "maps": maps, "records": records,
            "protocol": "100 training pixels per class from the training blocks, training draw 0; scored on the labelled pixels of the held-out blocks"}


def standard_sets():
    scene = StandardScene()
    selection, saved = load("indian_pines_standard_voting_selection.json"), np.load(RESULTS / "indian_pines_standard_voting_maps.npz")
    cube = scene.cube.reshape(scene.height, scene.width, scene.bands)
    x = uniform_filter(cube, size=(3, 3, 1), mode="nearest").reshape(-1, scene.bands) if selection["feature"] == "mean3" else scene.cube
    radius, sigma = selection["selected"]
    labels = {"svm_spectra": ("SVM (RBF), spectra", "classical"), "svm_all": ("SVM (RBF), all engineered features", "classical"),
              "zz8_all": ("Quantum kernel (ZZ), 8 PCA inputs, all engineered features", "gate")}
    maps = dict(np.load(RESULTS / "indian_pines_standard_maps.npz"))
    return {"scene": scene, "title": "Indian Pines, standard sets", "guide": whitened_guide(x[scene.train_index], x), "regions": None,
            "setting": (int(radius), float(number(sigma))), "feature": selection["feature"], "source": "voting_standard.py", "test": scene.test_index,
            "scored": np.ones(len(scene.labels), dtype=bool), "check": (saved["svm"], saved["voting"]), "maps": maps,
            "records": {key: labels[key] for key in maps if key in labels},
            "protocol": "the fixed training and test sets of Hong et al.; scored on the test pixels"}


def main():
    start = time.time()
    payload = {
        "method": "Edge-aware (bilateral) voting of each model's hard predictions, guided by eight whitened principal components",
        "paper": "Tomasi & Manduchi 1998, Bilateral filtering for gray and color images",
        "rule": "Every model is voted with the setting and guide that the training folds chose for the SVM of the same scene, protocol, and "
                "training draw. Nothing is chosen for the other models, and no test label is used before scoring.",
        "caveats": "One training draw per model, so a paired change without a spread. The setting was chosen for the SVM's errors, not for "
                   "each model's. Only maps with a prediction for every pixel are used.",
        "protocols": {},
    }
    voted_maps = {}
    for name, case in (("pavia_u", held_out("pavia_u")), ("indian_pines", held_out("indian_pines")), ("indian_pines_standard", standard_sets())):
        scene, (radius, sigma), test = case["scene"], case["setting"], case["test"]
        shape, vote = (scene.height, scene.width), lambda maps: bilateral_votes_many(maps, case["guide"], (scene.height, scene.width), scene.num_classes,
                                                                                    radius, sigma, case["regions"])
        # The SVM map of the run that chose the setting must come out as that run's voted map.
        before, expected = case["check"]
        reproduced = bool(np.array_equal(vote(before[None])[0][case["scored"]], expected[case["scored"]]))
        assert reproduced, f"{name}: the vote does not reproduce {case['source']}"
        keys = list(case["records"])
        voted = vote(np.stack([case["maps"][key] for key in keys]))
        models = {}
        for key, after in zip(keys, voted):
            label, family = case["records"][key]
            own = case["maps"][key]
            a, b = score(scene.labels[test], own[test], scene.num_classes), score(scene.labels[test], after[test], scene.num_classes)
            models[key] = {"label": label, "family": family, "before": a["overall_accuracy"], "after": b["overall_accuracy"],
                           "gain": b["overall_accuracy"] - a["overall_accuracy"], "mean_class_accuracy_before": a["average_accuracy"],
                           "mean_class_accuracy_after": b["average_accuracy"],
                           "pixels_changed_percent": 100.0 * float((after[case["scored"]] != own[case["scored"]]).mean())}
            voted_maps[f"{name}__{key}"] = after.astype(np.uint8)
            print(f"{name:22s} {label[:56]:56s} {a['overall_accuracy']:5.1f} -> {b['overall_accuracy']:5.1f}  ({models[key]['gain']:+.1f})", flush=True)
        gain = np.array([m["gain"] for m in models.values()])
        families = {}
        for family in dict.fromkeys(m["family"] for m in models.values()):
            g = np.array([m["gain"] for m in models.values() if m["family"] == family])
            families[family] = {"models": len(g), "mean_gain": float(g.mean()), "smallest_gain": float(g.min()), "largest_gain": float(g.max()),
                                "models_gaining": int((g > 0).sum())}
        payload["protocols"][name] = {
            "title": case["title"], "protocol": case["protocol"], "classes": scene.num_classes, "test_pixels": int(len(test)),
            "setting": {"radius_in_pixels": radius, "range_scale": "inf" if np.isinf(sigma) else sigma, "guide_features": case["feature"],
                        "chosen_by": f"the training folds of {case['source']}, for its SVM"},
            "reproduces_the_voted_svm_map_of_that_run": reproduced, "models": models,
            "summary": {"models": len(models), "mean_before": float(np.mean([m["before"] for m in models.values()])),
                        "mean_after": float(np.mean([m["after"] for m in models.values()])), "mean_gain": float(gain.mean()),
                        "smallest_gain": float(gain.min()), "largest_gain": float(gain.max()), "models_gaining": int((gain > 0).sum()),
                        "models_losing": int((gain < 0).sum())},
            "by_family": families,
        }
        print(f"{name}: mean gain {gain.mean():+.1f} points, {int((gain > 0).sum())} of {len(gain)} models gain "
              f"({round(time.time() - start)} s)", flush=True)
    payload["seconds"] = round(time.time() - start, 1)
    save_json(RESULTS / "voting_models.json", payload)
    np.savez_compressed(RESULTS / "voting_models_maps.npz", **voted_maps)
    print("wrote", RESULTS / "voting_models.json")


if __name__ == "__main__":
    main()
