"""Fetch aligned Sentinel-2 L2A and WorldCover windows for the transfer study.

Contains modified Copernicus Sentinel data and ESA WorldCover 2021 (v200),
(c) ESA WorldCover project 2021, contains modified Copernicus Sentinel data
(2021), processed by the ESA WorldCover consortium. COGs are served by Element 84.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window

from common import DATA

FOLDER = DATA / "multispectral"
STAC = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"
COLLECTION1 = "sentinel-2-c1-l2a"
WORLDCOVER = "https://s3.eu-central-1.amazonaws.com/esa-worldcover/v200/2021/map"
SCENE_REVISION = "c1_tci_v2"
SIZE = 1280  # 12.8 km square, twenty non-overlapping 64-pixel patches per side
BANDS = ("red", "green", "blue", "rededge1", "rededge2", "rededge3", "nir", "swir16", "swir22")
WAVELENGTHS = (0.665, 0.56, 0.49, 0.705, 0.74, 0.783, 0.842, 1.61, 2.19)
DOFA_REVISION = "0cfb7e1099f4d4c4022946ff7862c7cd7b8411b9"
DOFA_CODE = f"https://github.com/zhu-xlab/DOFA/tree/{DOFA_REVISION}"
DOFA_WEIGHT = ("https://huggingface.co/earthflow/DOFA/resolve/"
               "ef59b0580b0093c9bd342e0438efcee37f7b369e/DOFA_ViT_base_e100.pth")
DOFA_SHA256 = "4720985e42b918ac0307009eb06121a3435d9bbce6fd95446f84824a538165b1"
DOFA_FOLDER = FOLDER / "dofa"
DOFA_FILENAME = "DOFA_ViT_base_e100.pth"
CLEAR_CLASSES = (4, 5, 6)  # L2A scene classification: vegetation, bare, water
TRAIN_DATES = "2026-07-01/2026-08-31"
SUMMER = "2026-06-01/2026-06-30"
AUTUMN = "2026-09-01/2026-10-31"
SITES = {
    # Picked once by MGRS-scene cloud fraction, then verified on the cropped
    # SCL layer before opening any labels. The item IDs pin future runs.
    "hamburg_train": ("Hamburg", 9.95, 53.57, TRAIN_DATES, "train", "S2A_32UNE_20260813_1_L2A"),
    "leipzig_train": ("Leipzig", 12.32, 51.34, TRAIN_DATES, "train", "S2C_32UQB_20260815_0_L2A"),
    "cologne_train": ("Cologne", 6.92, 50.90, TRAIN_DATES, "train", "S2A_32ULB_20260813_0_L2A"),
    "schwerin_train": ("Schwerin", 11.43, 53.63, TRAIN_DATES, "train", "S2C_32UPE_20260712_0_L2A"),
    "berlin_summer": ("Berlin", 13.30, 52.48, SUMMER, "test", "S2C_32UQD_20260626_0_L2A"),
    "berlin_autumn": ("Berlin", 13.30, 52.48, AUTUMN, "test", "S2C_33UUU_20260927_0_L2A"),
    "warsaw_summer": ("Warsaw", 21.13, 52.23, SUMMER, "test", "S2C_34UEC_20260620_0_L2A"),
    "warsaw_autumn": ("Warsaw", 21.13, 52.23, AUTUMN, "test", "S2B_34UEC_20261023_0_L2A"),
    "rostock_coastal": ("Rostock", 12.13, 54.13, SUMMER, "test", "S2B_33UUA_20260624_0_L2A"),
}


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "land-cover-transfer-benchmark/1.0"})  # a generic client name
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.load(response)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_dofa():
    """Cache the authors' source and weight assets. timm 0.9.2 is installed separately."""
    DOFA_FOLDER.mkdir(parents=True, exist_ok=True)
    sources = ("dofa_v1.py", "wave_dynamic_layer.py", "LICENSE")
    if any(not (DOFA_FOLDER / name).is_file() for name in sources):
        tree = fetch_json(f"https://api.github.com/repos/zhu-xlab/DOFA/git/trees/{DOFA_REVISION}")
        blobs = {entry["path"]: entry["url"] for entry in tree["tree"]}
        for name in sources:
            body = base64.b64decode(fetch_json(blobs[name])["content"])
            (DOFA_FOLDER / name).write_bytes(body)
    checkpoint = DOFA_FOLDER / DOFA_FILENAME
    if checkpoint.is_file() and sha256(checkpoint) == DOFA_SHA256:
        print("DOFA: verified cached checkpoint", flush=True)
        return
    partial = checkpoint.with_suffix(".pth.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(DOFA_WEIGHT, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        resumed = response.status == 206 and response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
        with partial.open("ab" if resumed else "wb") as stream:
            shutil.copyfileobj(response, stream, length=2 * 1024 * 1024)
    if sha256(partial) != DOFA_SHA256:
        raise RuntimeError(f"DOFA checkpoint checksum mismatch at {partial}")
    partial.replace(checkpoint)
    print("DOFA: downloaded and verified checkpoint", flush=True)


def window_grid(item, lon, lat):
    with rio.open(item["assets"]["red"]["href"]) as source:
        x, y = transform("EPSG:4326", source.crs, [lon], [lat])
        row, col = source.index(x[0], y[0])
        window = Window(col - SIZE // 2, row - SIZE // 2, SIZE, SIZE)
        return source.crs, source.window_transform(window)


def aligned_asset(url, crs, affine, resampling, size=SIZE, channels=1):
    with rio.open(url) as source:
        with WarpedVRT(source, crs=crs, transform=affine, width=size, height=size,
                       resampling=resampling) as aligned:
            return aligned.read(channels, masked=True)


def reference_url(lon, lat):
    # Selected site windows stay inside the tile containing the centre.
    west, south = 3 * math.floor(lon / 3), 3 * math.floor(lat / 3)
    tile = f"N{south:02d}E{west:03d}"
    return f"{WORLDCOVER}/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"


def scene_path(key):
    return FOLDER / f"{key}_{SCENE_REVISION}.npz"


def collection1_item(item, lon, lat):
    props = item["properties"]
    day = props["datetime"][:10]
    product = props.get("s2:product_uri", props.get("sentinel:product_id", "")).removesuffix(".SAFE")
    query = urllib.parse.urlencode({
        "intersects": json.dumps({"type": "Point", "coordinates": [lon, lat]}),
        "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z", "collections": COLLECTION1, "limit": 40,
    })
    options = fetch_json(f"{STAC}/search?{query}")["features"]
    for option in options:
        candidate = option["properties"].get("s2:product_uri", option["properties"].get("sentinel:product_id", ""))
        if product and candidate.removesuffix(".SAFE") == product:
            return option
    sensor, tile, *_ = item["id"].split("_")
    matches = [option for option in options if option["id"].startswith(f"{sensor}_T{tile}_")]
    if len(matches) != 1:
        raise RuntimeError(f"Unable to match Collection 1 product for {item['id']}")
    return matches[0]


def radiometry(item, c1, crs, affine, already_scaled, clear):
    """Verify each legacy COG band against the matching Collection 1 physical values."""
    sample_size = 192
    start = (SIZE - sample_size) // 2
    sample = np.s_[start:start + sample_size, start:start + sample_size]
    sample_affine = affine * rio.Affine.translation(start, start)
    adjusted = np.empty_like(already_scaled)
    summaries = {}
    for index, name in enumerate(BANDS):
        legacy = item["assets"][name]["raster:bands"][0]
        asset = c1["assets"][name]
        band = asset["raster:bands"][0]
        native = aligned_asset(asset["href"], crs, sample_affine, Resampling.bilinear, size=sample_size)
        physical = native.filled(0).astype(np.float32) * band["scale"] + band.get("offset", 0)
        source = already_scaled[sample + (index,)]
        use = clear[sample] & ~np.ma.getmaskarray(native) & (source > 0.001) & (physical > 0.001)
        if use.sum() < 256:
            raise RuntimeError(f"Insufficient common positive pixels for {item['id']} {name}")
        declared_offset = legacy.get("offset", 0)
        offsets = tuple(dict.fromkeys((0.0, declared_offset)))
        errors = [float(np.mean(np.abs(source[use] + offset - physical[use]))) for offset in offsets]
        choice = int(np.argmin(errors))
        if errors[choice] > 0.003:
            raise RuntimeError(f"Radiometry disagrees for {item['id']} {name}: offsets and errors {list(zip(offsets, errors))}")
        applied = offsets[choice]
        adjusted[..., index] = already_scaled[..., index] + applied
        summaries[name] = {"archive_offset": declared_offset, "applied_offset": applied,
                           "c1_offset": band.get("offset", 0), "mean_absolute_error": errors[choice],
                           "pixels": int(use.sum())}
    return adjusted, summaries


def fetch_site(key):
    path = scene_path(key)
    if path.exists():
        print(f"{key}: cached", flush=True)
        return
    city, lon, lat, dates, split, item_id = SITES[key]
    reference = reference_url(lon, lat)
    item = fetch_json(f"{STAC}/collections/{COLLECTION}/items/{item_id}")
    check = collection1_item(item, lon, lat)
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                 GDAL_HTTP_TIMEOUT="35", GDAL_HTTP_MAX_RETRY="2", VSI_CACHE="YES"):
        crs, affine = window_grid(item, lon, lat)
        legacy_path = FOLDER / f"{key}.npz"
        if legacy_path.exists():
            # Earlier local cache applied the STAC metadata offset. Recover its
            # scaled DNs before auditing the conversion; labels are unchanged.
            with np.load(legacy_path) as legacy:
                original = json.loads(legacy["metadata"].item())
                if original["item"] != item_id or not np.allclose(original["affine"], tuple(affine), rtol=0, atol=1e-6):
                    raise RuntimeError(f"Earlier cached window geometry differs at {key}")
                offsets = [original["bands"][name]["raster:bands"][0].get("offset", 0) for name in BANDS]
                scaled = legacy["image"] - np.asarray(offsets, dtype=np.float32)
                clear, cover = legacy["clear"], legacy["cover"]
        else:
            scl = aligned_asset(item["assets"]["scl"]["href"], crs, affine, Resampling.nearest).filled(0)
            clear = np.isin(scl, CLEAR_CLASSES)
            image = []
            for name in BANDS:
                asset = item["assets"][name]
                band = asset["raster:bands"][0]
                image_dn = aligned_asset(asset["href"], crs, affine, Resampling.bilinear)
                clear &= ~np.ma.getmaskarray(image_dn)
                image.append(image_dn.filled(0).astype(np.float32) * band["scale"])
            scaled = np.stack(image, axis=-1)
            cover = aligned_asset(reference, crs, affine, Resampling.nearest).filled(0)
        image, audit = radiometry(item, check, crs, affine, scaled, clear)
        visual = item["assets"]["visual"]["href"]
        rgb = aligned_asset(visual, crs, affine, Resampling.nearest, channels=(1, 2, 3)).filled(0).transpose(1, 2, 0)
    if (cover != 0).mean() < 0.995:
        raise RuntimeError(f"WorldCover tile does not cover the window at {city}")
    metadata = {
        "key": key, "city": city, "date": item["properties"]["datetime"][:10],
        "item": item["id"], "collection": COLLECTION, "split": split,
        "centre_lon_lat": [lon, lat], "date_window": dates,
        "clear_pixel_fraction": float(clear.mean()), "crs": str(crs), "affine": tuple(affine),
        "worldcover": reference, "visual": visual, "cache_revision": SCENE_REVISION,
        "collection1_item": check["id"], "radiometry_checks": audit,
        "legacy_offset_applied_flag": item["properties"].get("earthsearch:boa_offset_applied"),
        "bands": {name: {field: item["assets"][name][field] for field in ("href", "raster:bands")}
                  for name in BANDS},
    }
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, image=image, rgb=rgb, clear=clear, cover=cover,
                        metadata=json.dumps(metadata))
    temporary.replace(path)
    print(f"{key}: {metadata['item']}, {clear.mean():.1%} clear", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", nargs="*", help="Site keys, or all sites when omitted")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--dofa", action="store_true", help="Fetch only the pinned DOFA code and weights")
    args = parser.parse_args()
    if args.dofa:
        fetch_dofa()
        return
    keys = args.sites or list(SITES)
    if missing := set(keys) - SITES.keys():
        parser.error(f"Unknown sites: {sorted(missing)}")
    FOLDER.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(fetch_site, keys))


if __name__ == "__main__":
    main()
