"""Edge-aware voting on a grid of class predictions.

Each cell takes the weighted majority of the predictions around it. A neighbour's weight falls
with its distance on the grid and with how different it looks in a guide image, so votes do not
cross a visible edge. The idea is the bilateral filter of Tomasi & Manduchi (1998), applied to
hard class labels. It is post-processing of a classifier's output, classical throughout.

``hyperspectral/bilateral_vote.py`` introduced the method for hyperspectral pixels. This module
is the same computation without a scene object, so it also runs on the patch grid of the Berlin
scene; ``tests/test_voting.py`` checks that the two give identical results.
"""
from __future__ import annotations

import numpy as np


def bilateral_votes(predictions, guidance, shape, classes, radius, sigma, regions=None):
    """Voted class of every cell of a ``shape`` grid.

    ``predictions`` holds classes 1..``classes`` (flattened grid), ``guidance`` one feature vector
    per cell. ``radius`` is the reach of a vote in cells and also the scale of its spatial weight;
    ``sigma`` is the scale of the guide distance (``inf`` switches the guide off). Cells vote only
    within their own region: ``regions`` holds a region number per cell, negative for cells that
    neither vote nor receive votes. A radius of 0 returns the predictions unchanged.
    """
    predictions = np.asarray(predictions)
    if not radius:
        return predictions.copy()
    height, width = shape
    labels = predictions.reshape(height, width)
    guide = np.asarray(guidance, dtype=np.float32).reshape(height, width, -1)
    region = np.zeros((height, width), dtype=int) if regions is None else np.asarray(regions).reshape(height, width)
    tally = np.zeros((height, width, classes), dtype=np.float32)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            here = (slice(max(0, dr), min(height, height + dr)), slice(max(0, dc), min(width, width + dc)))
            there = (slice(max(0, -dr), min(height, height - dr)), slice(max(0, -dc), min(width, width - dc)))
            weight = ((region[here] == region[there]) & (region[here] >= 0)) * np.exp(-(dr * dr + dc * dc) / (2.0 * radius * radius))
            if np.isfinite(sigma):
                difference = guide[here] - guide[there]
                weight = weight * np.exp(-np.mean(difference * difference, axis=2) / (2.0 * sigma * sigma))
            other = labels[there]
            for c in range(1, classes + 1):
                tally[here + (c - 1,)] += weight * (other == c)
    return (np.argmax(tally, axis=2) + 1).ravel()


def bilateral_votes_many(predictions, guidance, shape, classes, radius, sigma, regions=None):
    """The vote of ``bilateral_votes`` for several maps of one scene at once: ``predictions`` is ``(maps, cells)``.

    The weights depend only on the scene, so they are computed once for each neighbour offset and
    applied to every map. A prediction of 0 (no prediction) casts no vote.
    """
    import math

    import torch

    predictions = np.asarray(predictions)
    if not radius:
        return predictions.copy()
    maps, (height, width) = predictions.shape[0], shape
    labels = torch.from_numpy(predictions.reshape(maps, height, width).astype(np.int64)) - 1
    guide = torch.from_numpy(np.asarray(guidance, dtype=np.float32).reshape(height, width, -1))
    region = (torch.zeros(height, width, dtype=torch.long) if regions is None
              else torch.from_numpy(np.asarray(regions).reshape(height, width).astype(np.int64)))
    tally = torch.zeros(maps, height, width, classes)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            here = (slice(max(0, dr), min(height, height + dr)), slice(max(0, dc), min(width, width + dc)))
            there = (slice(max(0, -dr), min(height, height - dr)), slice(max(0, -dc), min(width, width - dc)))
            weight = ((region[here] == region[there]) & (region[here] >= 0)).double() * math.exp(-(dr * dr + dc * dc) / (2.0 * radius * radius))
            if math.isfinite(sigma):
                difference = guide[here] - guide[there]
                weight = weight * torch.exp(-(difference * difference).mean(-1) / (2.0 * sigma * sigma))
            other = labels[(slice(None),) + there]
            cast = (weight.float().expand(maps, -1, -1) * (other >= 0)).unsqueeze(-1)
            tally[(slice(None),) + here].scatter_add_(3, other.clamp(min=0).unsqueeze(-1), cast)
    return (tally.argmax(3) + 1).reshape(maps, -1).numpy()


def whitened_guide(source, target, components=8):
    """The guide used throughout: principal components of the target features, fitted and scaled on the labelled source.

    Each of the ``components`` directions is divided by its standard deviation on the source, so one
    range scale ``sigma`` applies to all of them.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(source)
    pca = PCA(n_components=components, random_state=0).fit(scaler.transform(source))
    return (pca.transform(scaler.transform(target)) / np.maximum(np.sqrt(pca.explained_variance_), 1e-8)).astype(np.float32)
