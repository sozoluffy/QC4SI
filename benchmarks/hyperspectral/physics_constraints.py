"""What the constraints of the mixture model cost, with everything else held equal.

    python benchmarks/hyperspectral/physics_constraints.py --scene indian_pines   (pavia_u, salinas)

``physics_features.py`` compares mixture coefficients with their unconstrained control, but each
of the two chose its own number of components by validation (on Pavia University 64, 32, 64
against 16, 8, 8). The gap between them therefore mixes two things: the constraints, and the
number of components. This was pointed out in review. Here the comparison is paired: for every
number of components (8, 16, 32, 64) the same extreme pixels are used, and only the constraints
change.

==================  ==========================================================================
free                least squares, no constraint: a linear map of the spectrum
nonneg              the same components with ``a >= 0``
mixture             the same components with ``a >= 0`` and ``sum(a) = 1``
residual            what the constrained mixture leaves out, ``x - M a``, on its own
mixture_residual    the constrained coefficients and that residual together, which determine
                    the spectrum, each block at equal weight
==================  ==========================================================================

The last two ask where the class information goes when the constrained fit loses it. If the
residual alone classifies well, the information sits in the part of the spectrum the mixture does
not explain. Coefficients and residual together are the softer use of the mixture model that the
review proposed: the mixture describes the pixel, and what it cannot explain is kept.

That representation changes two things at once: it applies the physical constraints, and it
rescales the spectrum, because the residual is standardized band by band after the dominant part
has been taken out. Two controls make the same construction without any physics, as linear maps of
the spectrum:

==================  ==========================================================================
free_residual       what the unconstrained fit on the same components leaves out, alone
free_both           the unconstrained coefficients and that residual
pca_residual        what the same number of principal components leaves out, alone
pca_both            the principal components and what they leave out
==================  ==========================================================================

If ``free_both`` or ``pca_both`` does what ``mixture_residual`` does, the effect is the rescaling
and not the constraints. For each of the three, the script also reports the result of choosing on
the training folds between the spectra and the four sizes. That rule was defined after a first run
of the paired rows had been scored, and is reported as such.

One more model takes the softer view that the mixture should guide and not replace:

==================  ==========================================================================
guide               the spectrum, with the constrained coefficients beside it at a weight of
                    0, 10%, 30% or 100% of all bands together. The weight and the number of
                    components are chosen by validation, and a weight of 0 is the spectrum.
==================  ==========================================================================

Protocol: that of ``physics_features.py``. Held-out blocks, the same three training draws, the
same inputs (3 x 3 means inside a block), the same folds grouped by block, the same grid of
kernel width and C, an SVM with an RBF kernel. Components are refitted inside every fold. For
the paired rows nothing but the width and C is chosen; every number of components is scored and
reported. For ``guide`` the weight and number of components are chosen with them. All choices of
all draws are saved before a test pixel is scored. The script checks that its SVM on the spectra,
and its ``free`` and ``mixture`` rows at the number of components the earlier study chose,
reproduce that study's scores.

Limits: one partition per scene, three draws, scenes that have been scored before. The folds are
reused for the choices. The components are extreme pixels of the training sample; component
spectra that vary from pixel to pixel are not modelled.

Writes ``<scene>_physics_constraints.json``.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import RESULTS, save_json, score
from pavia_bilateral_transfer import block_means
from physics_features import COMPONENTS, CS, WIDTHS, Representation, fit_predict, grid_counts, load_scene

warnings.filterwarnings("ignore")

PAIRED = {"free": "No constraint", "nonneg": "Non-negative", "mixture": "Non-negative, summing to one",
          "residual": "Residual of the constrained mixture, alone", "mixture_residual": "Constrained coefficients and their residual",
          "free_residual": "Residual of the unconstrained fit, alone", "free_both": "Unconstrained coefficients and their residual (control)",
          "pca_residual": "What the principal components leave out, alone", "pca_both": "Principal components and what they leave out (control)"}
TOGETHER = ("mixture_residual", "free_both", "pca_both")  # for each, also: chosen on the training folds between the spectra and its four sizes
SHARES = (0.1, 0.3, 1.0)
GUIDE = [{"share": 0}] + [{"components": p, "share": share} for p in COMPONENTS for share in SHARES]


def cross_validate(family, variants, base, train, y, folds):
    """Validation accuracy of every (variant, width, C): the representation is refitted on each fold's training pixels."""
    totals = np.zeros((len(variants), len(WIDTHS), len(CS)))
    for v, variant in enumerate(variants):
        for a, b in folds:
            rep = Representation(family, variant, base[train[a]], y[a])
            totals[v] += grid_counts(rep(base[train[a]]), rep(base[train[b]]), y[a], y[b]) / len(y)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", default="indian_pines", choices=["indian_pines", "pavia_u", "salinas"])
    args = parser.parse_args()
    start = time.time()
    log = lambda text: print(f"{args.scene}  {text}   ({round(time.time() - start)} s)", flush=True)
    scene = load_scene(args.scene)
    base = block_means(scene)
    models = [("spectra", {})] + [(family, {"components": p}) for family in PAIRED for p in COMPONENTS]
    draws = []
    for seed in range(3):
        train = scene.sample_training(100, seed)
        y = scene.labels[train]
        folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(train, y, scene.block_id[train]))
        chosen = []
        for family, variant in models:
            totals = cross_validate(family, [variant], base, train, y, folds)[0]
            i, j = np.unravel_index(int(np.argmax(totals)), totals.shape)
            chosen.append({"family": family, "variant": variant, "width_multiplier": WIDTHS[i], "C": CS[j], "validation_accuracy": 100.0 * float(totals[i, j])})
        totals = cross_validate("guide", GUIDE, base, train, y, folds)
        v, i, j = np.unravel_index(int(np.argmax(totals)), totals.shape)  # the first of equals: a weight of 0 wins a tie
        guide = {"family": "guide", "variant": GUIDE[v], "width_multiplier": WIDTHS[i], "C": CS[j], "validation_accuracy": 100.0 * float(totals[v, i, j]),
                 "validation_accuracy_at_zero_weight": 100.0 * float(totals[0].max())}
        draws.append((seed, train, chosen + [guide]))
        log(f"draw {seed}  choices made; guide: {GUIDE[v]}")
    save_json(RESULTS / f"physics_constraints_selection_{args.scene}.json", [{"seed": seed, "choices": chosen} for seed, _, chosen in draws])

    runs = []
    for seed, train, chosen in draws:  # only now are test pixels scored
        y, test = scene.labels[train], scene.test_index
        record = {"seed": seed, "scores": {}}
        for c in chosen:
            rep = Representation(c["family"], c["variant"], base[train], y)
            prediction = fit_predict(rep(base[train]), y, rep(base[test]), c["width_multiplier"], c["C"])
            key = c["family"] + (f"/{c['variant']['components']}" if c["family"] in PAIRED else "")
            record["scores"][key] = {**score(scene.labels[test], prediction, scene.num_classes), "choice": c}
        runs.append(record)
        log(f"draw {seed}  scored: spectra {record['scores']['spectra']['overall_accuracy']:.1f}  guide {record['scores']['guide']['overall_accuracy']:.1f}  "
            + "  ".join(f"p={p}: free {record['scores'][f'free/{p}']['overall_accuracy']:.1f} nonneg {record['scores'][f'nonneg/{p}']['overall_accuracy']:.1f} "
                        f"mixture {record['scores'][f'mixture/{p}']['overall_accuracy']:.1f}" for p in COMPONENTS))

    def stat(key, metric="overall_accuracy", against=None):
        values = np.array([r["scores"][key][metric] for r in runs])
        if against is not None:
            values = values - np.array([r["scores"][against][metric] for r in runs])
        return {"mean": float(values.mean()), "std": float(values.std()), "values": values.tolist()}

    summary = {"spectra": {"overall_accuracy": stat("spectra"), "mean_class_accuracy": stat("spectra", "average_accuracy")},
               "guide": {"overall_accuracy": stat("guide"), "mean_class_accuracy": stat("guide", "average_accuracy"),
                         "gain_over_spectra": stat("guide", against="spectra"), "chosen": [r["scores"]["guide"]["choice"]["variant"] for r in runs]}}
    for family in PAIRED:
        summary[family] = {}
        for p in COMPONENTS:
            key = f"{family}/{p}"
            summary[family][str(p)] = {"overall_accuracy": stat(key), "mean_class_accuracy": stat(key, "average_accuracy"),
                                       "gain_over_spectra": stat(key, against="spectra"),
                                       "mean_class_gain_over_spectra": stat(key, "average_accuracy", against="spectra"),
                                       "gain_over_no_constraint_same_components": stat(key, against=f"free/{p}")}
    for family in TOGETHER:  # the baseline wins a tie
        picks = [max(["spectra"] + [f"{family}/{p}" for p in COMPONENTS], key=lambda k: r["scores"][k]["choice"]["validation_accuracy"]) for r in runs]
        values = np.array([r["scores"][k]["overall_accuracy"] for r, k in zip(runs, picks)])
        delta = values - np.array([r["scores"]["spectra"]["overall_accuracy"] for r in runs])
        summary[family]["chosen_by_validation"] = {"picks": picks, "overall_accuracy": {"mean": float(values.mean()), "std": float(values.std())},
                                                   "gain_over_spectra": {"mean": float(delta.mean()), "std": float(delta.std()), "values": delta.tolist()}}
    # The earlier study must come out again where the two overlap.
    earlier = json.loads((RESULTS / f"{args.scene}_physics.json").read_text())
    same = {"spectra": bool(np.allclose(summary["spectra"]["overall_accuracy"]["values"], earlier["summary"]["spectra"]["svm"]["values"]))}
    for family in ("free", "mixture"):
        pairs = [(r["scores"][f"{family}/{e['choices'][family]['variant']['components']}"]["overall_accuracy"], e["scores"][family]["svm"]["overall_accuracy"])
                 for r, e in zip(runs, earlier["runs"])]
        same[family] = bool(np.allclose([a for a, _ in pairs], [b for _, b in pairs]))
    save_json(RESULTS / f"{args.scene}_physics_constraints.json", {
        "design": __doc__, "scene": scene.title, "classes": scene.classes, "components": COMPONENTS, "labels": PAIRED, "guide_shares": (0,) + SHARES,
        "grids": {"width_multipliers": WIDTHS, "C": CS}, "runs": runs, "summary": summary, "reproduces_physics_features": same,
        "seconds": round(time.time() - start, 1),
    })
    log(f"reproduces physics_features.py: {same}")
    log(f"wrote {RESULTS / f'{args.scene}_physics_constraints.json'}")


if __name__ == "__main__":
    main()
