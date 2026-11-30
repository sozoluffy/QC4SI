"""Indian Pines on the standard training and test sets, next to a published transformer baseline.

    python benchmarks/hyperspectral/standard_split.py

Most published accuracies above 98% on this scene come from random pixel splits. Hong et al.
(SpectralFormer, IEEE TGRS 2022) instead report on fixed sets, 695 training and 9,671 test
pixels in 16 classes, distributed with their code. Running on exactly those sets gives a
like-for-like comparison with their table, including a vision transformer and their own model.

The data file is ``IndianPine.mat`` from https://github.com/danfenghong/IEEE_TGRS_SpectralFormer
(download it into ``benchmarks/data/standard/``). The accuracies go to ``indian_pines_standard.json``
and three predicted maps to ``indian_pines_standard_maps.npz``; ``figures.py`` draws both.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from common import RESULTS, StandardScene, save_json, score
from features_study import FEATURE_SETS, MODELS, Reduced, build, build_features, class_scores, smoothed

warnings.filterwarnings("ignore")

# Overall accuracy (%) from Hong et al. 2022, Table VIII, as read from the arXiv HTML rendering of
# arXiv:2107.02988. The table was extracted by a summarizer, so check it against the paper before citing.
PUBLISHED = {
    "source": "Hong et al. 2022, SpectralFormer, arXiv:2107.02988, Table VIII (Indian Pines, standard sets)",
    "SVM": 72.36, "1-D CNN": 70.43, "2-D CNN": 75.89, "Vision transformer": 71.86,
    "SpectralFormer, pixel-wise": 78.55, "SpectralFormer, 7 x 7 patches": 81.76,
}


def main():
    scene = StandardScene()
    train, test, y = scene.train_index, scene.test_index, scene.labels
    results, maps = {}, {}
    for kind in FEATURE_SETS:
        matrix = build_features(scene, kind, train, region_aware=False)
        for model in MODELS:
            runs = []
            for seed in range(3 if model == "tt" else 1):
                feats = Reduced(matrix, train, y, "lda" if model.endswith(("lda", "aligned")) else "pca")
                method = build(model)
                method.fit(feats, matrix[train], y[train], seed)
                runs.append(score(y[test], method.predict(feats, matrix[test]), scene.num_classes))
            entry = {"overall_accuracy": float(np.mean([r["overall_accuracy"] for r in runs])),
                     "average_accuracy": float(np.mean([r["average_accuracy"] for r in runs])), "runs": len(runs)}
            if model != "tt":
                values = class_scores(method, feats, matrix)
                prediction = smoothed(scene, values)
                entry["smoothed_overall_accuracy"] = score(y[test], prediction[test], scene.num_classes)["overall_accuracy"]
                maps[f"{kind}/{model}"] = np.concatenate([method.predict(feats, chunk) for chunk in np.array_split(matrix, 8)]).astype(np.uint8)
                maps[f"{kind}/{model}/smoothed"] = prediction.astype(np.uint8)
            results[f"{kind}/{model}"] = entry
            print(f"{kind:10s} {MODELS[model]:52s} {entry['overall_accuracy']:5.1f}"
                  + (f"  smoothed {entry['smoothed_overall_accuracy']:5.1f}" if "smoothed_overall_accuracy" in entry else ""), flush=True)

    # Other classical models on exactly the eight inputs the quantum kernel receives (all engineered features, PCA).
    # The RBF row in the table works on inputs clipped to [0, pi] for angle encoding, which can handicap it.
    feats = Reduced(build_features(scene, "morphology", train, region_aware=False), train, y, "pca")
    matrix = build_features(scene, "morphology", train, region_aware=False)
    clipped = (feats.angles(matrix[train]), feats.angles(matrix[test]))
    raw = tuple(feats.reducer.transform(feats.scaler.transform(matrix[index])) for index in (train, test))
    controls = {
        "Polynomial-kernel SVM": (GridSearchCV(SVC(kernel="poly"), {"degree": [2, 3, 4], "coef0": [0.0, 1.0, 10.0], "C": [1, 10, 100, 1000],
                                                                   "gamma": ["scale", 0.1, 1.0]}, cv=3), clipped),
        "RBF-kernel SVM, inputs not clipped": (GridSearchCV(SVC(kernel="rbf"), {"C": [1, 10, 100, 1000, 10000],
                                                                                "gamma": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}, cv=3), raw),
        "k nearest neighbours": (GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [1, 3, 5]}, cv=3), clipped),
        "Random forest": (RandomForestClassifier(300, random_state=0), clipped),
    }
    same_inputs = {"Quantum kernel (ZZ)": results["morphology/zz_pca"]["overall_accuracy"],
                   "RBF-kernel SVM, inputs clipped to [0, pi]": results["morphology/rbf_pca"]["overall_accuracy"]}
    for label, (model, (x_train, x_test)) in controls.items():
        same_inputs[label] = 100.0 * float((model.fit(x_train, y[train]).predict(x_test) == y[test]).mean())
    print("same eight inputs:", {k: round(v, 1) for k, v in same_inputs.items()}, flush=True)

    # The headline configurations are fixed in advance (the last rung of the feature ladder, default PCA reduction,
    # no smoothing), not chosen by test accuracy. Every other configuration is reported in the results file.
    pick = lambda key: (key, results[key]["overall_accuracy"])
    classical, quantum, tensor = pick("morphology/svm"), pick("morphology/zz_pca"), pick("morphology/tt")
    save_json(RESULTS / "indian_pines_standard.json", {
        "protocol": {"training_pixels": int(len(train)), "test_pixels": int(len(test)), "classes": scene.num_classes,
                     "note": "Fixed sets distributed with the SpectralFormer code. Spatial features are computed over the whole image, as patch-based networks do."},
        "published": PUBLISHED, "feature_sets": FEATURE_SETS, "models": MODELS, "results": results,
        "same_eight_inputs": same_inputs,
        "headline": {"classical": {"configuration": classical[0], "overall_accuracy": classical[1]},
                     "quantum_kernel": {"configuration": quantum[0], "overall_accuracy": quantum[1]},
                     "tensor_train": {"configuration": tensor[0], "overall_accuracy": tensor[1]},
                     "note": "Fixed in advance: all engineered features, PCA reduction for the eight-input model, no smoothing."},
    })

    np.savez_compressed(RESULTS / "indian_pines_standard_maps.npz", svm_spectra=maps["spectra/svm"],
                        svm_all=maps[classical[0]], zz8_all=maps[quantum[0]])
    print("headline:", classical, quantum, tensor)


if __name__ == "__main__":
    main()
