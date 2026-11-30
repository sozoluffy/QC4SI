"""Spatial aggregation of calibrated class probabilities on a regular grid."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score


SETTINGS = ((1, 0.5), (1, 1.0), (2, 0.5), (2, 1.0), (3, 0.5), (3, 1.0))
MIXES = (0.5, 1.0)


def neighbourhood(centers, shape, regions, radius):
    """Return center positions, neighbor indices, and squared offset for in-block pairs."""
    height, width = shape
    rows, cols = np.divmod(centers, width)
    pairs = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            rr, cc = rows + dr, cols + dc
            pos = np.flatnonzero((rr >= 0) & (rr < height) & (cc >= 0) & (cc < width))
            other = rr[pos] * width + cc[pos]
            same = (regions[centers[pos]] >= 0) & (regions[centers[pos]] == regions[other])
            pairs.append((pos[same], other[same], np.full(same.sum(), dr * dr + dc * dc)))
    return tuple(np.concatenate(column) for column in zip(*pairs))


class VotingGrid:
    """Reuse in-block neighbor geometry across several classifiers and settings."""

    def __init__(self, centers, shape, regions, settings=SETTINGS):
        self.centers = centers
        self.links = {radius: neighbourhood(centers, shape, regions, radius)
                      for radius in sorted({radius for radius, _ in settings})}
        self.support = np.unique(np.concatenate([centers] + [links[1] for links in self.links.values()]))
        self.at_center = np.searchsorted(self.support, centers)

    def weights(self, guide, settings=SETTINGS):
        """Create row-normalized bilateral weights for guide rows on ``support``."""
        weights = {}
        for radius, sigma in settings:
            row, neighbour, distance = self.links[radius]
            column = np.searchsorted(self.support, neighbour)
            delta = guide[self.at_center[row]] - guide[column]
            spectral = np.mean(delta * delta, axis=1)
            weight = np.exp(-distance / (2 * radius**2) - spectral / (2 * sigma**2))
            total = np.bincount(row, weights=weight, minlength=len(self.centers))
            weight /= total[row]
            weights[radius, sigma] = csr_matrix((weight, (row, column)), shape=(len(self.centers), len(self.support)))
        return weights

    def predict(self, prediction, probability, setting, weights, preserve=0.0):
        """Apply raw, hard, or confidence-weighted soft voting at the centers.

        Rows of ``prediction`` and ``probability`` follow ``support``. Class
        indices are zero-based. With soft voting the owner's share shrinks
        according to the margin between its two most probable classes. Above
        ``preserve`` confidence is never overridden when a threshold is given.
        """
        kind, radius, sigma, mix = setting
        if kind == "raw":
            return prediction[self.at_center]
        if kind == "hard":
            votes = np.eye(probability.shape[1], dtype=np.float32)[prediction]
            return (weights[radius, sigma] @ votes).argmax(1)
        own = probability[self.at_center]
        if not radius:
            return own.argmax(1)
        top_two = np.partition(own, -2, axis=1)[:, -2:]
        blend = mix * (1.0 - (top_two[:, 1] - top_two[:, 0]))
        if preserve:
            blend[top_two[:, 1] >= preserve] = 0
        aggregate = weights[radius, sigma] @ probability
        return (own + blend[:, None] * (aggregate - own)).argmax(1)


def candidate_voters():
    """Nominal hard vote and calibrated probability families, with no-change candidates."""
    raw = ("raw", 0, 0.0, 0.0)
    hard = [raw] + [("hard", radius, sigma, 1.0) for radius, sigma in SETTINGS]
    soft = [("soft", 0, 0.0, 0.0)] + [("soft", radius, sigma, mix)
                                    for radius, sigma in SETTINGS for mix in MIXES]
    return raw, hard, soft


def map_metrics(truth, prediction, classes, boundary=None):
    """Percent agreement, macro-F1 and recall on the fixed reference classes."""
    count = np.bincount(truth, minlength=classes)
    correct = truth == prediction
    recalled = np.bincount(truth[correct], minlength=classes)
    present = count > 0
    recall = 100.0 * recalled[present] / count[present]
    record = {"overall_accuracy": 100.0 * float(correct.mean()),
              "average_accuracy": float(recall.mean()),
              "macro_f1": 100.0 * float(f1_score(truth, prediction, labels=np.flatnonzero(present),
                                                  average="macro", zero_division=0)),
              "per_class_recall": [float(100.0 * recalled[i] / count[i]) if count[i] else None for i in range(classes)]}
    if boundary is not None:
        record["boundary_pixels"] = int(boundary.sum())
        record["boundary_accuracy"] = 100.0 * float(correct[boundary].mean()) if boundary.any() else None
    return record


def class_boundaries(truth, unknown):
    """Mask scored cells with an adjacent scored reference cell of another class."""
    result = np.zeros(truth.shape, dtype=bool)
    for first, second in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        edge = (truth[first] != unknown) & (truth[second] != unknown) & (truth[first] != truth[second])
        result[first] |= edge
        result[second] |= edge
    return result
