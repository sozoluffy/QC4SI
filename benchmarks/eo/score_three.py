"""Score the three-class Berlin maps against a reference that separates industrial from residential.

    python benchmarks/eo/get_data.py osm
    python benchmarks/eo/score_three.py

``run.py --task three`` can only score "built-up or not" on the Berlin scene, because ESA WorldCover
has a single built-up class. OpenStreetMap land use supplies the missing distinction. Each patch
gets a reference class from three cover fractions:

* industrial, when OpenStreetMap industrial, commercial, or retail land use covers at least 60% of it
  (the counterpart of CORINE's "industrial or commercial units", which EuroSAT's class follows);
* residential, when OpenStreetMap residential land use covers at least 60% of it;
* rest, when WorldCover's built-up class covers at most 10% of it, as in ``run.py``.

A patch that would be both a land-use class and rest is left out, as is every patch that reaches
none of the thresholds. The thresholds are those of the WorldCover rule and were fixed before any
model was scored. Nothing is trained here: the script reads the predictions that ``run.py`` saved
(every training run of the models that were trained more than once) and writes
``eurosat_three_osm.json`` and ``berlin_three_osm.npz``; ``figures_eo.py`` draws them.

The reference is a map made by volunteers, on the date recorded in the results file, and the scene
is from June 2026. A land-use polygon also contains streets, yards, and trees. Agreement with it is
indicative, as agreement with WorldCover is.

Land use: (c) OpenStreetMap contributors, available under the Open Database License.
"""
from __future__ import annotations

import json

import numpy as np

import common as C

SHARE, ABSENT = 0.6, 0.1


def score(prediction, reference):
    """Recall of each reference class, their mean, and what the industrial and residential patches were called."""
    recall = [100.0 * float((prediction[reference == c] == c).mean()) for c in range(len(C.THREE_CLASSES))]
    called = lambda c: {name: 100.0 * float((prediction[reference == c] == k).mean()) for k, name in enumerate(C.THREE_CLASSES)}
    scored = reference >= 0
    return {"recall": recall, "balanced_agreement": float(np.mean(recall)), "agreement": 100.0 * float((prediction[scored] == reference[scored]).mean()),
            "industrial_patches_called": called(0), "residential_patches_called": called(1)}


def main():
    saved = np.load(C.RESULTS / "berlin_three_maps.npz")
    records = json.loads((C.RESULTS / "eurosat_three.json").read_text())["methods"]
    masks, date = C.load_land_use()
    _, cover = C.load_scene()
    built_up = C.patch_fraction(cover == 50)
    residential = C.patch_fraction(masks["residential"])
    industrial = C.patch_fraction(masks["industrial"] | masks["commercial"] | masks["retail"])
    strict = C.patch_fraction(masks["industrial"])  # a narrower reading of "industrial", reported as a check
    reference = C.three_class_reference(industrial, residential, built_up, SHARE, ABSENT)
    reference_strict = C.three_class_reference(strict, residential, built_up, SHARE, ABSENT)
    count = lambda ref: {name: int((ref == k).sum()) for k, name in enumerate(C.THREE_CLASSES)}

    def average(scores):
        """Mean over training runs of every number in a score."""
        first = scores[0]
        if isinstance(first, dict):
            return {name: average([s[name] for s in scores]) for name in first}
        return np.mean(scores, 0).tolist() if isinstance(first, list) else float(np.mean(scores))

    methods = {}
    for key, record in records.items():
        runs = saved[f"{key}__runs"].astype(int) if f"{key}__runs" in saved.files else saved[key].astype(int)[None]
        scores = [score(prediction, reference) for prediction in runs]
        narrow = [score(prediction, reference_strict) for prediction in runs]
        entry = average(scores)
        entry["balanced_agreement_std"] = float(np.std([s["balanced_agreement"] for s in scores]))
        entry["training_runs"] = len(runs)
        entry["industrial_only"] = {"industrial_recall": float(np.mean([s["recall"][0] for s in narrow])),
                                    "balanced_agreement": float(np.mean([s["balanced_agreement"] for s in narrow]))}
        methods[key] = {"label": record["label"], "family": record["family"], **entry}
        print(f"{record['label'][:54]:54s} industrial {entry['recall'][0]:5.1f}  residential {entry['recall'][1]:5.1f}  rest {entry['recall'][2]:5.1f}  "
              f"mean {entry['balanced_agreement']:5.1f}", flush=True)

    (C.RESULTS / "eurosat_three_osm.json").write_text(json.dumps({
        "protocol": {
            "source": "OpenStreetMap land-use polygons from the Overpass API, rasterized on the 10 m grid of the scene; ESA WorldCover 2021 for rest",
            "openstreetmap_data_as_of": date,
            "licence": "(c) OpenStreetMap contributors, Open Database License",
            "industrial": f"industrial, commercial, or retail land use on at least {SHARE:.0%} of the patch",
            "residential": f"residential land use on at least {SHARE:.0%} of the patch",
            "rest": f"WorldCover built-up on at most {ABSENT:.0%} of the patch, and neither land-use class",
            "thresholds": "the ones of the WorldCover rule in run.py; fixed before any model was scored",
            "reference_patches": count(reference), "not_scored": int((reference < 0).sum()),
            "left_out_because_the_references_disagree": int((((industrial >= SHARE) | (residential >= SHARE)) & (built_up <= ABSENT)).sum()),
            "scene_cover_percent": {kind: 100.0 * float(mask.mean()) for kind, mask in masks.items()},
            "predictions": "as saved by run.py; models trained more than once are scored on every training run and averaged",
            "industrial_only_check": {"rule": f"industrial land use alone on at least {SHARE:.0%} of the patch", "reference_patches": count(reference_strict)},
            "caveats": "A volunteer map with its own dating and completeness; a land-use polygon includes streets, yards, and trees; "
                       "patches overlap by half, so neighbouring patches are not independent.",
        },
        "classes": list(C.THREE_CLASSES), "methods": methods,
    }, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(C.RESULTS / "berlin_three_osm.npz", reference=reference.astype(np.int8), industrial_fraction=industrial.astype(np.float32),
                        residential_fraction=residential.astype(np.float32), built_up_fraction=built_up.astype(np.float32))
    print("wrote", C.RESULTS / "eurosat_three_osm.json")


if __name__ == "__main__":
    main()
