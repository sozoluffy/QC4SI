"""Download what the EuroSAT track needs into ``benchmarks/data/`` (about 150 MB).

    python benchmarks/eo/get_data.py

1. EuroSAT RGB (27,000 Sentinel-2 patches, 10 classes; Helber et al. 2019), from the
   mirror torchvision uses, verified against its published checksum.
2. A Sentinel-2 scene that is in no training set: 20.5 km x 20.5 km of western Berlin,
   acquired on 26 June 2026, eight years after EuroSAT was assembled. Read as a window
   of the public true-colour image on AWS (Sentinel-2 L2A cloud-optimized GeoTIFFs).
3. ESA WorldCover 2021 for the same window, used only as an independent reference map.
4. OpenStreetMap land-use polygons (industrial, commercial, retail, residential) for the same
   window, from the Overpass API (about 25 MB). WorldCover has one built-up class; these polygons
   are the reference that separates industrial from residential ground. ``get_data.py osm``
   fetches only this step.

Contains modified Copernicus Sentinel data (2026). WorldCover: (c) ESA WorldCover project 2021,
contains modified Copernicus Sentinel data (2021), processed by the ESA WorldCover consortium.
Land use: (c) OpenStreetMap contributors, available under the Open Database License.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform, transform_bounds
from rasterio.windows import Window

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
EUROSAT_URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip"
EUROSAT_MD5 = "c8fa014336c82ac7804f0398fcb19387"
SCENE_ID = "S2C_33UUU_20260626_0_L2A"
SCENE_URL = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/33/U/UU/2026/6/S2C_33UUU_20260626_0_L2A/TCI.tif"
WORLDCOVER_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N51E012_Map.tif"
OVERPASS_URLS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter")
OVERPASS_AGENT = "land-use-reference-script/1.0 (one-off research query)"  # the main server refuses requests without a client name
LAND_USE = ("industrial", "commercial", "retail", "residential")
CENTRE = (13.30, 52.48)  # longitude, latitude: Grunewald forest, the Havel lakes, and the western city
SIZE = 2048  # pixels of 10 m


def eurosat():
    path = DATA / "eurosat" / "EuroSAT.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != EUROSAT_MD5:
        urllib.request.urlretrieve(EUROSAT_URL, path)
    assert hashlib.md5(path.read_bytes()).hexdigest() == EUROSAT_MD5, "EuroSAT checksum mismatch"
    print("EuroSAT ready:", path)


def scene():
    folder = DATA / "scene"
    folder.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES"):
        with rasterio.open(SCENE_URL) as source:
            x, y = transform("EPSG:4326", source.crs, [CENTRE[0]], [CENTRE[1]])
            row, col = source.index(x[0], y[0])
            window = Window(col - SIZE // 2, row - SIZE // 2, SIZE, SIZE)
            image = source.read(window=window)
            profile = {"driver": "GTiff", "height": SIZE, "width": SIZE, "count": 3, "dtype": "uint8", "crs": source.crs,
                       "transform": source.window_transform(window), "compress": "deflate"}
        with rasterio.open(folder / "berlin.tif", "w", **profile) as out:
            out.write(image)
        with rasterio.open(WORLDCOVER_URL) as source:
            with WarpedVRT(source, crs=profile["crs"], transform=profile["transform"], width=SIZE, height=SIZE,
                           resampling=Resampling.nearest) as warped:
                cover = warped.read(1)
        with rasterio.open(folder / "worldcover.tif", "w", **{**profile, "count": 1}) as out:
            out.write(cover, 1)
    (folder / "scene.json").write_text(json.dumps({
        "sentinel2_item": SCENE_ID, "acquired": "2026-06-26", "centre_lon_lat": CENTRE, "size_pixels": SIZE,
        "pixel_size_m": 10, "crs": str(profile["crs"]), "worldcover": "ESA WorldCover 2021 v200, tile N51E012",
    }, indent=2) + "\n")
    values, counts = np.unique(cover, return_counts=True)
    print("scene ready:", image.shape, "mean RGB", image.reshape(3, -1).mean(1).round(1).tolist())
    print("WorldCover classes present:", dict(zip(values.tolist(), (100 * counts / counts.sum()).round(1).tolist())))


def osm():
    """Land-use polygons of the scene's window, as returned by Overpass (``out geom``: every way carries its coordinates)."""
    folder = DATA / "scene"
    with rasterio.open(folder / "berlin.tif") as source:
        west, south, east, north = transform_bounds(source.crs, "EPSG:4326", *source.bounds)
    box = f"({south:.5f},{west:.5f},{north:.5f},{east:.5f})"
    kinds = "|".join(LAND_USE)
    query = f'[out:json][timeout:180];(way["landuse"~"^({kinds})$"]{box};relation["landuse"~"^({kinds})$"]{box};);out geom;'
    body = urllib.parse.urlencode({"data": query}).encode()
    error = None
    for url in OVERPASS_URLS:
        try:
            request = urllib.request.Request(url, data=body, headers={"User-Agent": OVERPASS_AGENT})
            with urllib.request.urlopen(request, timeout=600) as response:
                raw = response.read()
            payload = json.loads(raw)
            break
        except Exception as problem:  # a busy server answers with an error page; try the next one
            error = problem
    else:
        raise RuntimeError(f"no Overpass server answered: {error}")
    (folder / "osm_landuse.json").write_bytes(raw)
    kinds = [element["tags"]["landuse"] for element in payload["elements"]]
    print("OpenStreetMap land use ready:", {k: kinds.count(k) for k in LAND_USE}, f"{len(raw) / 1e6:.1f} MB,",
          "data as of", payload.get("osm3s", {}).get("timestamp_osm_base"))


if __name__ == "__main__":
    steps = sys.argv[1:] or ["eurosat", "scene", "osm"]
    for step in steps:
        {"eurosat": eurosat, "scene": scene, "osm": osm}[step]()
