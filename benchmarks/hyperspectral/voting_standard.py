"""Edge-aware voting on the Indian Pines standard training and test sets.

    python benchmarks/hyperspectral/voting_standard.py

``bilateral_vote.py`` and its successors ran the voting method on held-out blocks and on random
10% splits of three scenes. The fixed sets of Hong et al. (695 training and 9,671 test pixels,
16 classes) were the one hyperspectral protocol left, and this script covers it with the recipe
of the random-split runs in ``salinas_transfer.py``, whose grids it imports unchanged:

1. the SVM's features (spectra or 3 x 3 means) and its C and gamma are chosen by three-fold
   cross-validation on the training pixels;
2. the voting setting (radius and range scale) is chosen on the same folds, with the vote for a
   validation pixel cast by a model that has not seen it;
3. both choices are written to ``indian_pines_standard_voting_selection.json``;
4. only then is the SVM fitted on all training pixels and scored on the test pixels, without and
   with voting.

There is one training set, so there are no training draws and no spread. As under the random
split, training pixels lie among the test pixels: the 3 x 3 means and the votes both reach across
them, which is what the protocol allows and why it flatters spatial methods. Voting is
post-processing of a classical SVM. Writes ``indian_pines_standard_voting.json`` and the maps to
``indian_pines_standard_voting_maps.npz``; ``figures.py`` draws them.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RESULTS, StandardScene, save_json, score
from pavia_bilateral_transfer import nearby, sparse_votes
from salinas_transfer import GRID, SETTINGS, guide_for, predict_on, setting_json, setup
from qc4eo.voting import bilateral_votes


def main():
    start = time.time()
    scene = StandardScene()
    scene.block_id = np.zeros(len(scene.labels), dtype=int)  # one region: votes may reach any neighbour
    train, test, labels = scene.train_index, scene.test_index, scene.labels
    everything = np.arange(len(labels))
    cube = scene.cube.reshape(scene.height, scene.width, scene.bands)
    features = {"spectra": scene.cube, "mean3": uniform_filter(cube, size=(3, 3, 1), mode="nearest").reshape(-1, scene.bands)}
    y = labels[train]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(train, y))

    # 1. Features and SVM parameters, on the training pixels only.
    choices = []
    for name, x in features.items():
        search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), GRID, cv=folds, n_jobs=1).fit(x[train], y)
        choices.append((float(search.best_score_), name, search.best_params_))
        print(f"feature {name:8s} cross-validated accuracy {100 * search.best_score_:5.1f}  {search.best_params_}", flush=True)
    _, feature, params = max(choices, key=lambda c: c[0])
    x = features[feature]

    # 2. The voting setting, on the same folds.
    reach = max(radius for radius, _ in SETTINGS)
    validation = np.zeros((len(SETTINGS), len(folds)))
    for k, (inner, held) in enumerate(folds):
        source, centres = train[inner], train[held]
        near = nearby(scene, centres, reach)
        scaler, model, pca = setup(x, labels, source, params)
        guide = guide_for(scaler, pca, x, near, len(labels))
        prediction = predict_on(model, scaler, x, near, len(labels))
        for j, (radius, sigma) in enumerate(SETTINGS):
            validation[j, k] = np.mean(sparse_votes(scene, centres, prediction, guide, radius, sigma) == labels[centres])
    mean = validation.mean(1)
    chosen = int(np.argmax(mean))
    radius, sigma = SETTINGS[chosen]

    # 3. The choices are on disk before any test pixel is scored.
    save_json(RESULTS / "indian_pines_standard_voting_selection.json", {
        "feature": feature, "svm": params, "feature_cross_validation": [{"feature": n, "accuracy": 100 * s, "svm": p} for s, n, p in choices],
        "settings": [setting_json(s) for s in SETTINGS], "validation_accuracy": (100 * mean).tolist(),
        "selected": setting_json(SETTINGS[chosen]), "validation_accuracy_without_voting": float(100 * mean[0]),
    })
    print(f"selected {feature}, {params}, voting radius {radius}, range scale {sigma}: validation {100 * mean[chosen]:.1f} "
          f"against {100 * mean[0]:.1f} without voting", flush=True)

    # 4. Fit on all training pixels and score.
    scaler, model, pca = setup(x, labels, train, params)
    guide = guide_for(scaler, pca, x, everything, len(labels))
    prediction = predict_on(model, scaler, x, everything, len(labels))
    voted = bilateral_votes(prediction, guide, (scene.height, scene.width), scene.num_classes, radius, sigma)
    before, after = score(labels[test], prediction[test], scene.num_classes), score(labels[test], voted[test], scene.num_classes)
    save_json(RESULTS / "indian_pines_standard_voting.json", {
        "method": "Edge-aware (bilateral) voting of the hard predictions of an RBF SVM, guided by eight whitened principal components",
        "paper": "Tomasi & Manduchi 1998, Bilateral filtering for gray and color images",
        "protocol": {"training_pixels": int(len(train)), "test_pixels": int(len(test)), "classes": scene.num_classes,
                     "sets": "Fixed sets distributed with the SpectralFormer code (Hong et al. 2022); one training set, so no training draws.",
                     "selection": "Features, SVM parameters, and then the voting setting, each by three-fold stratified cross-validation on the "
                                  "training pixels; written to disk before the test pixels were scored. The folds are reused for the second "
                                  "choice, which makes its validation accuracy optimistic.",
                     "grids": "The SVM and voting grids of salinas_transfer.py, unchanged.",
                     "neighbours": "Training pixels lie among the test pixels. The 3 x 3 means and the votes reach across them, as the "
                                   "features of the other standard-set models do."},
        "selected": {"feature": feature, "svm": params, "voting": setting_json(SETTINGS[chosen])},
        "validation": {"without_voting": float(100 * mean[0]), "with_voting": float(100 * mean[chosen])},
        "svm": before, "voting": after,
        "gain": {"overall_accuracy": after["overall_accuracy"] - before["overall_accuracy"],
                 "average_accuracy": after["average_accuracy"] - before["average_accuracy"]},
        "seconds": round(time.time() - start, 1),
    })
    np.savez_compressed(RESULTS / "indian_pines_standard_voting_maps.npz", test=test, svm=prediction.astype(np.uint8), voting=voted.astype(np.uint8))
    print(f"test: SVM {before['overall_accuracy']:.1f} (mean class accuracy {before['average_accuracy']:.1f}), "
          f"with voting {after['overall_accuracy']:.1f} ({after['average_accuracy']:.1f})", flush=True)


if __name__ == "__main__":
    main()
