"""Data handling and evaluation shared by the hyperspectral benchmarks.

The protocol keeps training and test pixels in different parts of the image.
The scene is cut into rectangular blocks; a fixed subset of blocks supplies
every training pixel and the remaining blocks are held out. A model is
therefore always scored on ground it has not seen, which is a stricter test
than the random-pixel split common in the hyperspectral literature, where
training and test pixels are neighbours.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"
from qc4eo.layout import Results  # noqa: E402
RESULTS = Results(ROOT / "results" / "hyperspectral")

SCENES = {
    "pavia_u": {
        "title": "Pavia University",
        "cube": ("pavia_u/PaviaU.mat", "paviaU"),
        "labels": ("pavia_u/PaviaU_gt.mat", "paviaU_gt"),
        "rgb_bands": (55, 30, 10),
        "blocks": (10, 5),
        "min_pixels": 150,
        "classes": ["Asphalt", "Meadows", "Gravel", "Trees", "Metal sheets", "Bare soil", "Bitumen", "Bricks", "Shadows"],
    },
    "indian_pines": {
        "title": "Indian Pines",
        "cube": ("indian_pines/Indian_pines_corrected.mat", "indian_pines_corrected"),
        "labels": ("indian_pines/Indian_pines_gt.mat", "indian_pines_gt"),
        "rgb_bands": (29, 19, 9),
        "blocks": (10, 10),
        "min_pixels": 100,
        "classes": [
            "Alfalfa", "Corn-notill", "Corn-mintill", "Corn", "Grass-pasture", "Grass-trees",
            "Grass-mowed", "Hay-windrowed", "Oats", "Soybean-notill", "Soybean-mintill",
            "Soybean-clean", "Wheat", "Woods", "Buildings-grass", "Stone-steel",
        ],
    },
}


class Scene:
    """A hyperspectral cube with labels and a block-wise train/held-out partition."""

    def __init__(self, name: str, train_fraction: float = 0.3, min_pixels: int | None = None):
        spec = SCENES[name]
        # ``min_pixels=0`` keeps every class, as the random-pixel protocol of the literature does.
        min_pixels = spec["min_pixels"] if min_pixels is None else min_pixels
        self.name, self.title = name, spec["title"]
        cube = sio.loadmat(DATA / spec["cube"][0])[spec["cube"][1]].astype(np.float32)
        labels = sio.loadmat(DATA / spec["labels"][0])[spec["labels"][1]].astype(int)
        self.height, self.width, self.bands = cube.shape
        self.cube = cube.reshape(-1, self.bands)
        self.rgb = self._false_colour(cube, spec["rgb_bands"])

        self.train_blocks, block_id = self._choose_blocks(labels, spec["blocks"], train_fraction)
        in_train = np.isin(block_id, self.train_blocks)

        # Keep a class only if both parts of the image hold enough of it to train and to score.
        keep = [
            c for c in range(1, labels.max() + 1)
            if min(((labels == c) & in_train).sum(), ((labels == c) & ~in_train).sum()) >= min_pixels
        ]
        self.dropped = [spec["classes"][c - 1] for c in range(1, labels.max() + 1) if c not in keep]
        remap = np.zeros(labels.max() + 1, dtype=int)
        remap[keep] = np.arange(1, len(keep) + 1)
        self.labels = remap[labels].ravel()  # 0 = unlabelled or dropped
        self.classes = [spec["classes"][c - 1] for c in keep]
        self.num_classes = len(keep)
        self.block_id = block_id.ravel()
        self.train_region = in_train.ravel()
        self.train_pool = np.flatnonzero((self.labels > 0) & self.train_region)
        self.test_index = np.flatnonzero((self.labels > 0) & ~self.train_region)

    @staticmethod
    def _false_colour(cube, bands):
        rgb = cube[:, :, list(bands)]
        low, high = np.percentile(rgb, 2, axis=(0, 1)), np.percentile(rgb, 98, axis=(0, 1))
        return np.clip((rgb - low) / (high - low), 0, 1)

    @staticmethod
    def _choose_blocks(labels, grid, train_fraction):
        """Pick the set of training blocks that leaves every class best represented on both sides."""
        height, width = labels.shape
        rows = np.array_split(np.arange(height), grid[0])
        cols = np.array_split(np.arange(width), grid[1])
        block_id = np.zeros(labels.shape, dtype=int)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                block_id[np.ix_(r, c)] = i * grid[1] + j
        n_blocks = grid[0] * grid[1]
        n_train = max(1, round(train_fraction * n_blocks))
        counts = np.stack([np.bincount(block_id[labels == c], minlength=n_blocks) for c in range(1, labels.max() + 1)])
        rng = np.random.default_rng(0)
        best, best_score = None, -1.0
        for _ in range(500):
            chosen = rng.choice(n_blocks, n_train, replace=False)
            train = counts[:, chosen].sum(1)
            test = counts.sum(1) - train
            score = np.log1p(np.minimum(train, test)).mean()
            if score > best_score:
                best, best_score = np.sort(chosen), score
        return best, block_id

    def sample_training(self, per_class: int, seed: int) -> np.ndarray:
        """Draw up to ``per_class`` training pixels per class from the training blocks."""
        rng = np.random.default_rng(seed)
        chosen = []
        for c in range(1, self.num_classes + 1):
            pool = self.train_pool[self.labels[self.train_pool] == c]
            chosen.append(rng.choice(pool, min(per_class, len(pool)), replace=False))
        return np.sort(np.concatenate(chosen))

    def image(self, values: np.ndarray) -> np.ndarray:
        return values.reshape(self.height, self.width)


class StandardScene:
    """Indian Pines with the fixed training and test sets distributed with the SpectralFormer code."""

    title = "Indian Pines, standard sets"

    def __init__(self):
        data = sio.loadmat(DATA / "standard" / "IndianPine.mat")
        cube = data["input"].astype(np.float32)
        self.height, self.width, self.bands = cube.shape
        self.cube = cube.reshape(-1, self.bands)
        train, test = data["TR"].ravel().astype(int), data["TE"].ravel().astype(int)
        self.labels = train + test
        self.train_index, self.test_index = np.flatnonzero(train), np.flatnonzero(test)
        self.num_classes = int(self.labels.max())
        self.train_region = np.zeros(len(train), dtype=bool)
        rgb = cube[:, :, [29, 19, 9]]
        low, high = np.percentile(rgb, 2, axis=(0, 1)), np.percentile(rgb, 98, axis=(0, 1))
        self.rgb = np.clip((rgb - low) / (high - low), 0, 1)

    def image(self, values):
        return values.reshape(self.height, self.width)


class Features:
    """Standardized spectra, plus a PCA projection rescaled to [0, pi] for angle encoding."""

    def __init__(self, scene: Scene, train_index: np.ndarray, components: int = 8):
        self.scaler = StandardScaler().fit(scene.cube[train_index])
        self.pca = PCA(components, random_state=0).fit(self.scaler.transform(scene.cube[train_index]))
        reduced = self.pca.transform(self.scaler.transform(scene.cube[train_index]))
        self.low, self.high = np.percentile(reduced, 1, axis=0), np.percentile(reduced, 99, axis=0)
        unit = scene.cube[train_index]
        self.band_low, self.band_high = unit.min(0), unit.max(0)

    def spectra(self, cube: np.ndarray) -> np.ndarray:
        return self.scaler.transform(cube).astype(np.float32)

    def unit_spectra(self, cube: np.ndarray) -> np.ndarray:
        """Each band rescaled to [0, 1] with the training range."""
        return np.clip((cube - self.band_low) / (self.band_high - self.band_low + 1e-9), 0, 1).astype(np.float32)

    def angles(self, cube: np.ndarray, components: int | None = None) -> np.ndarray:
        reduced = self.pca.transform(self.scaler.transform(cube))
        scaled = np.clip((reduced - self.low) / (self.high - self.low), 0, 1) * np.pi
        return scaled[:, :components].astype(np.float32)


def score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """Overall accuracy, mean per-class accuracy, and Cohen's kappa, in percent."""
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(1, num_classes + 1))
    per_class = matrix.diagonal() / np.maximum(matrix.sum(1), 1)
    return {
        "overall_accuracy": 100.0 * matrix.diagonal().sum() / matrix.sum(),
        "average_accuracy": 100.0 * per_class.mean(),
        "kappa": 100.0 * cohen_kappa_score(y_true, y_pred),
        "per_class_accuracy": (100.0 * per_class).round(2).tolist(),
    }


def save_json(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.start
