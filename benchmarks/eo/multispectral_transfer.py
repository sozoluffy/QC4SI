"""Train matched land-cover heads on Sentinel-2 sites and test on unseen cities and dates.

Run ``multispectral_data.py`` first. The fixed reference is ESA WorldCover 2021;
agreement with it is a five-class proxy for contemporary land-cover accuracy.
The authors' frozen DOFA code and checkpoint are optional local dependencies.
Their source links and the actual checkpoint digest are written with the results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from common import COARSE, DATA, RESULTS, WORLDCOVER_TO_COARSE, cut_patches, reference_patches
from multispectral_data import (BANDS, DOFA_CODE, DOFA_FILENAME, DOFA_FOLDER, DOFA_SHA256, DOFA_WEIGHT,
                                FOLDER, SCENE_REVISION, SITES, WAVELENGTHS, scene_path, sha256)

PATCH = 64
PURITY = 0.60
MIN_CLEAR = 0.95
# A class enters the balanced agreement and the macro-F1 of a test case only with at least this many reference patches.
# Set after the first run, in which a class with one reference patch moved the balanced agreement by a third from draw to draw.
MIN_SUPPORT = 20
CLASSES = np.arange(len(COARSE))
RUN = "multispectral_transfer"
MODELS = {
    "rgb_stats": "Visible reflectance statistics",
    "resnet18": "RGB ResNet‑18",
    "spectral": "Nine-band reflectance statistics",
    "dofa": "Frozen DOFA ViT‑Base",
}
SETTINGS = [("linear", c, None) for c in (0.01, 0.1, 1, 10)] + [
    ("rbf", c, scale) for c, scale in product((0.1, 1, 10, 100), (0.3, 1, 3))
]
DOFA_MEAN = [114.1099739, 114.81779093, 126.63977424, 84.33539309, 97.84789168,
             103.94461911, 101.435633, 72.32804172, 56.66528851]
DOFA_STD = [77.84352553, 69.96844919, 67.42465279, 64.57022983, 61.72545487,
            61.34187099, 60.29744676, 47.88519516, 42.55886798]


def read_site(key):
    with np.load(scene_path(key)) as data:
        image, rgb, clear, cover = data["image"], data["rgb"], data["clear"], data["cover"]
        metadata = json.loads(data["metadata"].item())
    clear_patches, grid = cut_patches(clear, size=PATCH, stride=PATCH)
    clear_fraction = clear_patches.mean(axis=(1, 2))
    usable = clear_fraction >= MIN_CLEAR
    truth = reference_patches(cover, size=PATCH, stride=PATCH, purity=PURITY)
    patches, _ = cut_patches(image, size=PATCH, stride=PATCH)
    rgb_patches, _ = cut_patches(rgb, size=PATCH, stride=PATCH)
    patches = patches[usable]
    rgb_patches = rgb_patches[usable]
    for patch, visible, mask in zip(patches, rgb_patches, clear_patches[usable]):
        if not mask.all():
            patch[~mask] = np.median(patch[mask], axis=0)
            visible[~mask] = np.median(visible[mask], axis=0).astype(visible.dtype)
    return dict(metadata=metadata, grid=grid, rgb=rgb, patches=patches, rgb_patches=rgb_patches,
                usable=usable, truth=truth, cover=cover)


def indices(patches):
    red, green, _, _, _, _, nir, swir, _ = patches.transpose(3, 0, 1, 2)

    def normalized_difference(a, b):
        return np.clip((a - b) / np.maximum(a + b, 0.01), -1, 1)

    return np.stack([normalized_difference(nir, red), normalized_difference(green, nir),
                     normalized_difference(swir, nir)], axis=-1)


def summary_features(patches):
    values = patches.reshape(len(patches), -1, patches.shape[-1])
    quantiles = np.quantile(values, [0.1, 0.5, 0.9], axis=1)
    return np.concatenate([values.mean(axis=1), values.std(axis=1), *quantiles], axis=1)


def load_resnet():
    from torchvision.models import ResNet18_Weights, resnet18

    torch.hub.set_dir(str(DATA / "torch" / "hub"))
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    return model.eval()


def load_dofa():
    checkpoint = DOFA_FOLDER / DOFA_FILENAME
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DOFA requires the authors' checkpoint at {checkpoint}")
    digest = sha256(checkpoint)
    if digest != DOFA_SHA256:
        raise RuntimeError(f"DOFA checkpoint checksum mismatch: {digest}")
    sys.path[0:0] = [str(DOFA_FOLDER), str(DOFA_FOLDER / "vendor")]
    from dofa_v1 import vit_base_patch16

    model = vit_base_patch16()
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if set(missing) - {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"}:
        raise RuntimeError(f"Missing DOFA backbone parameters: {missing}")
    provenance = {"code": DOFA_CODE, "weights": DOFA_WEIGHT, "sha256": digest,
                  "missing_parameters": missing, "unused_parameters": unexpected,
                  "input_scaling": ("Authors' band order, wavelengths and 8-bit normalization. Both "
                                    "backbones use the official Sentinel-2 L2A true-colour RGB trio. The six "
                                    "other DOFA inputs use reflectance × (10000/32), clipped to [0, 255]."),
                  "geographic_pretraining_overlap": "unknown",
                  "acquisition_overlap": "test scenes acquired in 2026, after the 2024 paper's pretraining"}
    return model.eval(), provenance


@torch.inference_mode()
def embedding(model, patches, rgb_patches, name, batch_size):
    if name == "resnet18":
        values = rgb_patches.astype(np.float32) / 255
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        # The upstream example normalizes 8-bit Sentinel-2 inputs. Use true
        # colour for the visible channels, and scale the remaining reflectance
        # bands by 10000/32 from reflectance to the 8-bit input convention.
        spectral = np.clip(patches[..., 3:] * 312.5, 0, 255)
        values = np.concatenate([rgb_patches.astype(np.float32), spectral], axis=-1)
        mean, std = DOFA_MEAN, DOFA_STD
    mean = torch.as_tensor(mean, dtype=torch.float32)[None, :, None, None]
    std = torch.as_tensor(std, dtype=torch.float32)[None, :, None, None]
    features = []
    for start in range(0, len(values), batch_size):
        batch = torch.from_numpy(values[start:start + batch_size]).permute(0, 3, 1, 2)
        batch = F.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)
        batch = (batch - mean) / std
        if name == "resnet18":
            result = model(batch)
        else:
            result = model.forward_features(batch, wave_list=list(WAVELENGTHS))
        if result.ndim != 2 or not torch.isfinite(result).all():
            raise RuntimeError(f"Invalid embedding from {name}: {result.shape}")
        features.append(result.numpy())
    return np.concatenate(features)


def cached_embedding(name, site, model, batch, fingerprint, selection=None):
    metadata = site["metadata"]
    if selection is None:
        selection = np.arange(len(site["patches"]))
    selection = np.asarray(selection, dtype=np.int64)
    rows = hashlib.sha256(selection.tobytes()).hexdigest()[:12]
    cache = FOLDER / f"features_{name}_{metadata['key']}_{SCENE_REVISION}_{fingerprint}_{rows}.npz"
    if cache.exists():
        with np.load(cache) as data:
            if (data["item"].item() == metadata["item"] and np.array_equal(data["usable"], site["usable"])
                    and np.array_equal(data["selection"], selection)):
                return data["features"]
    print(f"{name}: {metadata['key']}, {len(selection)} patches", flush=True)
    features = embedding(model, site["patches"][selection], site["rgb_patches"][selection], name, batch)
    partial = cache.with_suffix(".partial.npz")
    np.savez_compressed(partial, features=features, item=metadata["item"], usable=site["usable"], selection=selection)
    partial.replace(cache)
    return features


def score(truth, pred, min_support=1):
    """Agreement with the reference. The balanced agreement and the macro-F1 average over the classes that
    have at least ``min_support`` reference patches; the ``_all_classes`` fields average over every class
    with at least one, which lets a class with a single patch move the average by one over the number of classes."""
    keep = truth >= 0
    matrix = confusion_matrix(truth[keep], pred[keep], labels=CLASSES)
    support = matrix.sum(axis=1)
    totals = matrix.sum(axis=0) + support
    present = support > 0
    scored = support >= min_support
    correct = np.diag(matrix)
    if not present.any():
        raise ValueError("No reference labels on the test grid")
    if not scored.any():
        scored = present
    f1 = np.divide(2 * correct, totals, out=np.zeros(len(COARSE)), where=totals > 0)
    recall = np.divide(correct, support, out=np.zeros(len(COARSE)), where=present)
    return {"accuracy": 100 * float(correct.sum() / support.sum()),
            "balanced_accuracy": 100 * float(recall[scored].mean()), "macro_f1": 100 * float(f1[scored].mean()),
            "balanced_accuracy_all_classes": 100 * float(recall[present].mean()), "macro_f1_all_classes": 100 * float(f1[present].mean()),
            "f1": [100 * float(f1[i]) if present[i] else None for i in CLASSES],
            "recall": [100 * float(recall[i]) if present[i] else None for i in CLASSES],
            "scored_classes": [bool(v) for v in scored], "support": support.tolist(), "confusion": matrix.tolist()}


def balanced_draw(y, budget, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y == c), budget, replace=False) for c in CLASSES])


def make_head(setting, dim):
    family, c, gamma = setting
    estimator = (LogisticRegression(C=c, max_iter=1000) if family == "linear"
                 else SVC(C=c, gamma=gamma / dim))
    return make_pipeline(StandardScaler(), estimator)


def tune(x, y, cities, members):
    folds = []
    for city in np.unique(cities[members]):
        train = members[cities[members] != city]
        held = members[cities[members] == city]
        if len(np.unique(y[train])) == len(COARSE) and len(held):
            folds.append((train, held))
    if not folds:
        raise RuntimeError("A source-city validation split needs all five classes in its training subset")
    values = []
    for setting in SETTINGS:
        scores = []
        for train, held in folds:
            model = make_head(setting, x.shape[1]).fit(x[train], y[train])
            scores.append(score(y[held], model.predict(x[held]))["macro_f1"])
        values.append(float(np.mean(scores)))
    best = int(np.argmax(values))
    return SETTINGS[best], values[best]


def average_history(history):
    scalar_fields = ("accuracy", "balanced_accuracy", "macro_f1", "balanced_accuracy_all_classes", "macro_f1_all_classes")
    out = {field: {"mean": float(np.mean([r[field] for r in history])),
                   "std": float(np.std([r[field] for r in history], ddof=1)) if len(history) > 1 else 0,
                   "values": [float(r[field]) for r in history]}
           for field in scalar_fields}
    out["support"], out["scored_classes"] = history[0]["support"], history[0]["scored_classes"]
    for field in ("f1", "recall"):
        out[field] = [None if history[0][field][i] is None else float(np.mean([r[field][i] for r in history])) for i in CLASSES]
    return out


def source_design(train, budgets, seeds):
    use_train = [np.flatnonzero(s["truth"][s["usable"]] >= 0) for s in train]
    train_y = np.concatenate([s["truth"][s["usable"]][use] for s, use in zip(train, use_train)])
    cities = np.concatenate([np.full(len(use), s["metadata"]["city"]) for s, use in zip(train, use_train)])
    train_support = np.bincount(train_y, minlength=len(COARSE))
    print(f"Source patches per class: {train_support.tolist()}", flush=True)
    if max(budgets) > train_support.min():
        raise ValueError(f"At most {train_support.min()} labels per class on the source sites")
    originals = {(budget, seed): balanced_draw(train_y, budget, seed) for budget, seed in product(budgets, seeds)}
    union = np.unique(np.concatenate(list(originals.values())))
    # Embedding one source crop only once for the paired draws avoids encoding
    # clear patches that are never labeled or used in any source validation.
    boundaries = np.concatenate([[0], np.cumsum([len(use) for use in use_train])])
    rows = {site["metadata"]["key"]: use[union[(low <= union) & (union < high)] - low]
            for site, use, low, high in zip(train, use_train, boundaries[:-1], boundaries[1:])}
    draws = {key: np.searchsorted(union, indices) for key, indices in originals.items()}
    return train_y[union], cities[union], train_support, rows, draws


def benchmark(sites, budgets, seeds, include_dofa, batch):
    train = [s for s in sites if s["metadata"]["split"] == "train"]
    test = [s for s in sites if s["metadata"]["split"] == "test"]
    train_y, cities, train_support, rows, draws = source_design(train, budgets, seeds)
    resnet = load_resnet()
    dofa, provenance = load_dofa() if include_dofa else (None, None)
    arrays, results = {}, []
    model_keys = [key for key in MODELS if key != "dofa" or include_dofa]
    for site in sites:
        patches, features = site["patches"], {}
        key = site["metadata"]["key"]
        use = rows.get(key)
        if use is not None:
            patches = patches[use]
        features["rgb_stats"] = summary_features(patches[..., :3])
        features["spectral"] = summary_features(np.concatenate([patches, indices(patches)], axis=-1))
        features["resnet18"] = cached_embedding("resnet18", site, resnet, batch, "imagenet1k_v1", use)
        if include_dofa:
            features["dofa"] = cached_embedding("dofa", site, dofa, min(batch, 8), provenance["sha256"][:12], use)
        site["features"] = features
        if site["metadata"]["split"] == "test":
            valid = site["usable"] & (site["truth"] >= 0)
            arrays[f"{key}_rgb"] = site["rgb"]
            arrays[f"{key}_truth"] = site["truth"].reshape(site["grid"])
            arrays[f"{key}_valid"] = valid.reshape(site["grid"])
            arrays[f"{key}_clear"] = site["usable"].reshape(site["grid"])
            arrays[f"{key}_pixel_reference"] = site["cover"]
            role = "coverage_extension" if key == "rostock_coastal" else "urban_holdout"
            results.append({**site["metadata"], "case_role": role, "grid": site["grid"], "valid_count": int(valid.sum()),
                            "valid_fraction": float(valid.mean()), "map_draw": seeds[0],
                            "map_budget": max(budgets), "metrics": {}, "learning": {}})
    source = {name: np.concatenate([s["features"][name] for s in train]) for name in model_keys}
    settings_by_budget = {}
    for budget in sorted(budgets):
        per_model = {name: [] for name in model_keys}
        histories = [{name: [] for name in model_keys} for _ in test]
        for seed in seeds:
            members = draws[budget, seed]
            for name, x in source.items():
                setting, cv = tune(x, train_y, cities, members)
                per_model[name].append({"seed": seed, "head": setting, "source_macro_f1": cv})
                head = make_head(setting, x.shape[1]).fit(x[members], train_y[members])
                for site, history in zip(test, histories):
                    pred = head.predict(site["features"][name])
                    history[name].append(score(site["truth"][site["usable"]], pred, MIN_SUPPORT))
                    if budget == max(budgets) and seed == seeds[0]:
                        output = np.full(site["usable"].size, -1, dtype=np.int8)
                        output[site["usable"]] = pred
                        arrays[f"{site['metadata']['key']}_{name}"] = output.reshape(site["grid"])
        settings_by_budget[str(budget)] = per_model
        for case, history in zip(results, histories):
            sums = {name: average_history(data) for name, data in history.items()}
            case["learning"][str(budget)] = sums
            if budget == max(budgets):
                case["metrics"] = sums
                case["map_metrics"] = {name: data[0] for name, data in history.items()}
                case["per_draw"] = history
    highest = settings_by_budget[str(max(budgets))]
    source_scores = {name: float(np.mean([r["source_macro_f1"] for r in values])) for name, values in highest.items()}
    baseline = max((name for name in source_scores if name != "dofa"), key=source_scores.get)
    payload = {"classes": COARSE, "class_crosswalk": WORLDCOVER_TO_COARSE, "bands": BANDS,
               "wavelengths_um": WAVELENGTHS, "models": {name: MODELS[name] for name in model_keys},
               "strongest_baseline": baseline, "source_cv_macro_f1": source_scores,
               "train_sites": [site["metadata"] for site in train], "train_support": train_support.tolist(),
               "test_reference": "ESA WorldCover 2021 v200, five-class patch majority (proxy agreement)",
               "coverage_extension": ("Rostock was added after checking the four urban areas' reference maps for crop and water support. "
                                      "Its location and image were selected geographically and by scene cloud cover; model scores are case-specific."),
               "patch_size": PATCH, "stride": PATCH, "label_purity": PURITY, "min_clear_fraction": MIN_CLEAR,
               "min_support": MIN_SUPPORT,
               "min_support_note": ("Balanced agreement and macro-F1 average over the classes with at least this many reference patches in a test case. "
                                    "The threshold was set after the first run, in which a class with one reference patch moved the balanced "
                                    "agreement by a third from draw to draw; the _all_classes fields are the scores of that first run."),
               "label_budgets": sorted(budgets), "draws": seeds, "settings": settings_by_budget,
               "dofa_provenance": provenance, "cases": results}
    return payload, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=[10, 30])
    parser.add_argument("--draws", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip-dofa", action="store_true", help="Run only the local ResNet and reflectance arms")
    parser.add_argument("--urban-only", action="store_true", help="Score the original four held-out city/date cases")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sites = [read_site(key) for key in SITES if not args.urban_only or key != "rostock_coastal"]
    with threadpool_limits(limits=args.threads):
        payload, arrays = benchmark(sites, args.budgets, args.draws, not args.skip_dofa, args.batch)
    RESULTS.mkdir(parents=True, exist_ok=True)
    case_path = RESULTS / f"{RUN}.npz"
    partial = case_path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(case_path)
    report_path = RESULTS / f"{RUN}.json"
    partial = report_path.with_suffix(".partial.json")
    partial.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    partial.replace(report_path)
    for case in payload["cases"]:
        scores = {name: round(score["macro_f1"]["mean"], 1) for name, score in case["metrics"].items()}
        print(case["key"], case["date"], case["valid_count"], scores, flush=True)


if __name__ == "__main__":
    main()
