"""Data, backbone features, and the out-of-training scene for the EuroSAT track."""
from __future__ import annotations

import io
import json
import pathlib
import sys
import zipfile

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hyperspectral"))
DATA = ROOT / "data"
from qc4eo.layout import Results  # noqa: E402
RESULTS = Results(ROOT / "results" / "eo")

# Coarse land-cover groups shared by EuroSAT's ten classes and ESA WorldCover.
COARSE = ["Tree cover", "Grass and shrub", "Cropland", "Built-up", "Water"]
EUROSAT_TO_COARSE = {
    "AnnualCrop": 2, "Forest": 0, "HerbaceousVegetation": 1, "Highway": 3, "Industrial": 3,
    "Pasture": 1, "PermanentCrop": 2, "Residential": 3, "River": 4, "SeaLake": 4,
}
WORLDCOVER_TO_COARSE = {10: 0, 20: 1, 30: 1, 90: 1, 95: 1, 100: 1, 40: 2, 50: 3, 80: 4}  # bare ground and snow are ignored


def load_eurosat():
    """All 27,000 patches as ``(N, 64, 64, 3)`` uint8, labels 0..9, and class names."""
    archive = zipfile.ZipFile(DATA / "eurosat" / "EuroSAT.zip")
    names = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
    classes = sorted({n.split("/")[-2] for n in names})
    images = np.stack([np.asarray(Image.open(io.BytesIO(archive.read(n))).convert("RGB")) for n in names])
    labels = np.array([classes.index(n.split("/")[-2]) for n in names])
    return images, labels, classes


def stratified_split(labels, test_fraction=0.2, seed=0):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for c in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == c))
        cut = round(test_fraction * len(members))
        test.append(members[:cut])
        train.append(members[cut:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def load_scene():
    import rasterio

    with rasterio.open(DATA / "scene" / "berlin.tif") as source:
        image = source.read().transpose(1, 2, 0)
    with rasterio.open(DATA / "scene" / "worldcover.tif") as source:
        cover = source.read(1)
    return image, cover


def match_statistics(scene, reference):
    """Shift and scale each colour channel of the scene to the mean and spread of the training images.

    The scene is a 2026 surface-reflectance product; EuroSAT patches are 2017-18 top-of-atmosphere
    renderings. This removes the overall difference in brightness and contrast and nothing else.
    """
    scene = scene.astype(np.float32)
    mean, std = reference.reshape(-1, 3).mean(0), reference.reshape(-1, 3).std(0)
    out = (scene - scene.reshape(-1, 3).mean(0)) / scene.reshape(-1, 3).std(0) * std + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def cut_patches(image, size=64, stride=32):
    rows = range(0, image.shape[0] - size + 1, stride)
    cols = range(0, image.shape[1] - size + 1, stride)
    patches = np.stack([image[r:r + size, c:c + size] for r in rows for c in cols])
    return patches, (len(rows), len(cols))


def reference_patches(cover, size=64, stride=32, purity=0.6):
    """Coarse WorldCover class of each patch, or -1 where no class covers at least ``purity`` of it."""
    lookup = np.full(256, -1)
    for code, group in WORLDCOVER_TO_COARSE.items():
        lookup[code] = group
    coarse, _ = cut_patches(lookup[cover], size, stride)
    out = np.full(len(coarse), -1)
    for i, patch in enumerate(coarse):
        counts = np.bincount(patch[patch >= 0].ravel(), minlength=len(COARSE))
        if counts.max() >= purity * patch.size:
            out[i] = counts.argmax()
    return out


# ----------------------------------------------------------------------------
# A reference that separates industrial from residential ground: OpenStreetMap land use
# ----------------------------------------------------------------------------
LAND_USE = ("industrial", "commercial", "retail", "residential")
THREE_CLASSES = ("Industrial", "Residential", "Rest")


def assemble_rings(ways):
    """Closed rings from ways that share end points, as the members of a multipolygon do.

    Each way is a list of points. A chain that cannot be closed is dropped: its polygon
    continues outside what was downloaded.
    """
    ways = [list(way) for way in ways if len(way) >= 2]
    rings = []
    while ways:
        ring = ways.pop()
        while ring[0] != ring[-1]:
            for i, other in enumerate(ways):
                if other[0] == ring[-1]:
                    ring += other[1:]
                    break
                if other[-1] == ring[-1]:
                    ring += other[-2::-1]
                    break
            else:
                break
            ways.pop(i)
        if ring[0] == ring[-1] and len(ring) >= 4:
            rings.append(ring)
    return rings


def polygons(element):
    """Outer and inner rings, in longitude and latitude, of one Overpass element (a way or a multipolygon relation)."""
    points = lambda geometry: [(p["lon"], p["lat"]) for p in geometry if p]
    if element["type"] == "way":
        return assemble_rings([points(element["geometry"])]), []
    members = [m for m in element.get("members", []) if m["type"] == "way" and m.get("geometry")]
    return (assemble_rings([points(m["geometry"]) for m in members if m["role"] != "inner"]),
            assemble_rings([points(m["geometry"]) for m in members if m["role"] == "inner"]))


def rasterize_land_use(elements, crs, affine, shape):
    """One boolean mask of the grid per land-use value. Holes of multipolygons are cut out."""
    from rasterio.features import rasterize
    from rasterio.warp import transform as reproject

    def ring(points):
        xs, ys = reproject("EPSG:4326", crs, [p[0] for p in points], [p[1] for p in points])
        return {"type": "Polygon", "coordinates": [list(zip(xs, ys))]}

    masks = {kind: np.zeros(shape, dtype=bool) for kind in LAND_USE}
    simple = {kind: [] for kind in LAND_USE}
    for element in elements:
        kind = element["tags"]["landuse"]
        outers, inners = polygons(element)
        if not outers:
            continue
        if not inners:
            simple[kind] += [(ring(points), 1) for points in outers]
            continue
        shapes = [(ring(points), 1) for points in outers] + [(ring(points), 0) for points in inners]
        masks[kind] |= rasterize(shapes, out_shape=shape, transform=affine, fill=0, dtype="uint8").astype(bool)
    for kind, shapes in simple.items():
        if shapes:
            masks[kind] |= rasterize(shapes, out_shape=shape, transform=affine, fill=0, dtype="uint8").astype(bool)
    return masks


def load_land_use():
    """Masks of the Berlin scene per OpenStreetMap land-use value, and the date of the OpenStreetMap data."""
    import rasterio

    payload = json.loads((DATA / "scene" / "osm_landuse.json").read_text(encoding="utf-8"))
    with rasterio.open(DATA / "scene" / "berlin.tif") as source:
        masks = rasterize_land_use(payload["elements"], source.crs, source.transform, (source.height, source.width))
    return masks, payload.get("osm3s", {}).get("timestamp_osm_base", "")


def patch_fraction(mask, size=64, stride=32):
    return cut_patches(mask.astype(np.float32), size, stride)[0].mean((1, 2))


def three_class_reference(industrial, residential, built_up, share=0.6, absent=0.1):
    """Reference class of each patch from three cover fractions: 0 industrial, 1 residential, 2 rest, -1 not scored.

    A patch is industrial or residential when that land use covers at least ``share`` of it, and rest
    when at most ``absent`` of it is built-up. A patch that would be both a land-use class and rest
    (the two references disagree) is not scored.
    """
    kind = np.where(industrial >= share, 0, np.where(residential >= share, 1, -1))
    rest = built_up <= absent
    return np.where((kind >= 0) & rest, -1, np.where(kind >= 0, kind, np.where(rest, 2, -1)))


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def backbone_features(images, batch=200):
    """512 features per image from an ImageNet-pretrained ResNet18, images upsampled to 224 pixels."""
    import os

    os.environ.setdefault("TORCH_HOME", str(DATA / "torch"))
    import torchvision

    dev = device()
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start:start + batch]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False)
        out.append(model((x - mean) / std).cpu())
    return torch.cat(out).numpy()


def cached_features(name, images):
    path = DATA / "eurosat" / f"features_{name}.npy"
    if path.exists() and len(np.load(path, mmap_mode="r")) == len(images):
        return np.load(path)
    features = backbone_features(images)
    np.save(path, features)
    return features
