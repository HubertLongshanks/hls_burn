from __future__ import annotations

import os
from collections.abc import Collection, Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import odc.stac
from odc.geo.xr import rasterize
import planetary_computer
import rasterio
import shapely
import pystac
import pystac_client
import requests
import xarray as xr
import yaml
from odc.geo.geom import Geometry
from shapely import wkt
from shapely.geometry import mapping
import rioxarray
import pandas as pd

# A date bound: "YYYY-MM-DD" string, date/datetime (incl. pd.Timestamp), or None for open-ended.
DateLike = str | date | datetime | None

# Settings live in pc_config.yaml next to this file (override with $PC_UTILS_CONFIG).
CONFIG_PATH = Path(
    os.environ.get("PC_UTILS_CONFIG", Path(__file__).with_name("pc_config.yaml"))
)
_REQUIRED_KEYS = ("stac_url", "stac_cfg", "scales", "common_bands", "fmask_bad_bits")


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Read the pc_utils YAML config and check the required keys are present."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"pc_utils config not found: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    missing = [k for k in _REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"{path} is missing required keys: {missing}")
    return cfg


CONFIG = load_config()
PC_STAC_URL: str = CONFIG["stac_url"]
# dtype / nodata per asset for odc.stac.load (HLS items carry no raster metadata)
STAC_CFG: dict[str, Any] = CONFIG["stac_cfg"]
# per-band scale factors, keyed by collection
HLS_SCALES: dict[str, dict[str, float]] = CONFIG["scales"]
# bands shared by S30 and L30, mapped to common names
HLS_COMMON_BANDS: dict[str, dict[str, str]] = CONFIG["common_bands"]
# Fmask bits counted as cloud / shadow / snow when ranking scenes
FMASK_BAD_BITS: tuple[int, ...] = tuple(CONFIG["fmask_bad_bits"])
# nodata of the int16 reflectance assets (the "*" entry of hls_asset_types)
REFLECTANCE_NODATA: int = CONFIG["hls_asset_types"]["*"]["nodata"]


def _common_band_scales() -> dict[str, float]:
    """Scale factor per common band name (blue, ..., swir2), from `scales`.

    Fmask is unscaled and left out. Raises if S30 and L30 disagree, since the
    common names are meant to be interchangeable across collections.
    """
    out: dict[str, float] = {}
    for col, mapping in HLS_COMMON_BANDS.items():
        for code, name in mapping.items():
            scale = HLS_SCALES.get(col, {}).get(code)
            if scale is None:
                continue
            if out.setdefault(name, scale) != scale:
                raise ValueError(
                    f"common band {name!r} has different scales across collections"
                )
    return out


# reflectance scale per common band name, e.g. {"blue": 0.0001, ...}
COMMON_BAND_SCALES: dict[str, float] = _common_band_scales()


def search_pc(
    collection: str,
    wkt_polygon: str,
    start_date: DateLike,
    end_date: DateLike,
    query: dict[str, dict[str, Any]] | None = None,
    max_items: int | None = None,
) -> list[pystac.Item]:
    """Return STAC items from `collection` that intersect a WKT polygon.

    collection: Planetary Computer collection id, e.g. "sentinel-2-l2a",
        "landsat-c2-l2", "hls2-s30", "hls2-l30", "naip".
    wkt_polygon: polygon in WKT, lon/lat (EPSG:4326).
    start_date, end_date: "YYYY-MM-DD" strings or date/datetime objects.
        Both ends are inclusive (a date-only end_date covers that whole day).
        Pass None for an open-ended range.
    query: optional STAC property filter, {property: {operator: value}}.
        Operators: "eq", "neq", "lt", "lte", "gt", "gte", "in".
        e.g. {"eo:cloud_cover": {"lt": 20}}
             {"platform": {"in": ["sentinel-2b", "sentinel-2c"]}}
    max_items: optional cap on the number of results.
    """

    def _fmt(d: DateLike) -> str:
        if d is None:
            return ".."
        return d.isoformat() if hasattr(d, "isoformat") else str(d)

    # Search with the convex hull: detailed perimeters can exceed the API's
    # request size limit, and the hull covers the polygon so no tiles are missed.
    geom = wkt.loads(wkt_polygon).convex_hull
    if len(geom.exterior.coords) > 500:
        geom = geom.envelope

    catalog = pystac_client.Client.open(PC_STAC_URL)

    search = catalog.search(
        collections=[collection],
        intersects=mapping(geom),
        datetime=f"{_fmt(start_date)}/{_fmt(end_date)}",
        query=query,
        max_items=max_items,
    )
    return list(search.items())


def _fill_missing_proj(items: Iterable[pystac.Item]) -> None:
    """Add proj:shape / proj:transform to items that lack them (in place).

    Some Planetary Computer items (e.g. hls2-l30 from 2020) only carry
    proj:epsg, and odc-stac can't place them without shape + transform.
    """
    from pystac.extensions.projection import ProjectionExtension

    for item in items:
        p = item.properties
        if p.get("proj:shape") and p.get("proj:transform"):
            continue
        asset = next(a for a in item.assets.values() if "data" in (a.roles or []))
        with rasterio.open(planetary_computer.sign(asset.href)) as src:
            ProjectionExtension.ext(item, add_if_missing=True)
            p["proj:shape"] = [src.height, src.width]
            p["proj:transform"] = list(src.transform)[:6]
            # always use the file's CRS: some items are mislabelled (e.g. 2020-21
            # S30 tagged UTM south for northern tiles) and would load as all nodata
            p["proj:code"] = f"EPSG:{src.crs.to_epsg(confidence_threshold=20)}"


def load_pc(
    items: Iterable[pystac.Item],
    wkt_polygon: str,
    bands: Collection[str],
    crs: str = "utm",
    resolution: float = 30,
    groupby: str = "solar_day",
    scale_factor: float | Mapping[str, float] | None = None,
    clip: bool = False,
    chunks: dict[str, int] | None = None,
) -> xr.Dataset:
    """Load search results as an xarray Dataset covering a WKT polygon.

    Takes the list returned by search_pc. Tiles are mosaicked onto one grid,
    so polygons spanning several tiles (or UTM zones) come back seamless.
    Reads straight from the cloud; nothing is downloaded to disk.

    items: results of search_pc (one collection at a time, since band names
        differ between collections, e.g. NIR is "B8A" in hls2-s30, "B05" in hls2-l30).
    wkt_polygon: polygon in WKT, lon/lat (EPSG:4326).
    bands: asset keys to load, e.g. ["B8A", "B12", "Fmask"].
    crs: output CRS, e.g. "EPSG:32611"; "utm" picks the zone for the polygon.
    resolution: output pixel size in units of `crs` (meters for UTM).
    groupby: "solar_day" merges tiles from the same pass into one time step;
        "time" keeps every item as its own time step.
    scale_factor: how to convert stored integers to physical values.
        None (default): per-band HLS scales from HLS_SCALES (reflectance x0.0001,
            angles and L30 thermal x0.01); for other collections nothing is scaled.
        float: apply to every band. dict: {band: scale}.
        Scaled bands become float32 with nodata -> NaN; unscaled bands (e.g.
        Fmask) keep their native dtype and nodata value.
    clip: True sets pixels outside the polygon to NaN (nodata for unscaled
        bands, e.g. 255 for Fmask); False keeps the polygon's full bounding box.
    chunks: dask chunk sizes; None = load eagerly into memory.
        Pass {} for lazy loading with automatic chunks, then call .load().
    """
    items = list(items)
    if not items:
        raise ValueError("no items to load; check the search returned results")
    collections = {i.collection_id for i in items}
    if len(collections) > 1:
        raise ValueError(
            f"items span several collections {collections}; load each separately"
        )

    if scale_factor is None:
        scales = HLS_SCALES.get(collections.pop(), {})
    elif isinstance(scale_factor, Mapping):
        scales = dict(scale_factor)
    else:
        scales = {b: scale_factor for b in bands}

    # Fire perimeters are often slightly invalid (self-intersections); fix first.
    geom = Geometry(shapely.make_valid(wkt.loads(wkt_polygon)), crs="EPSG:4326")

    _fill_missing_proj(items)

    ds = odc.stac.load(
        items,
        bands=list(bands),
        geopolygon=geom,
        crs=crs,
        resolution=resolution,
        groupby=groupby,
        chunks=chunks,
        stac_cfg=STAC_CFG,
        patch_url=planetary_computer.sign,
    )

    inside = rasterize(geom, ds.odc.geobox) if clip else None

    for name in list(ds.data_vars):
        da = ds[name]
        nodata = da.attrs.get("nodata")
        if name not in scales:
            # Keep native dtype (e.g. uint8 bitmask); outside polygon -> nodata.
            if inside is not None and nodata is not None:
                da = da.where(inside, nodata).astype(ds[name].dtype)
                da.attrs["nodata"] = nodata
        else:
            da = da.astype("float32")
            if nodata is not None:
                da = da.where(da != nodata)  # nodata -> NaN
            da = da * scales[name]
            if inside is not None:
                da = da.where(inside)
            da.attrs = {}
        ds[name] = da
    return ds


def fmask_bad(
    fmask: xr.DataArray, bits: Iterable[int] = FMASK_BAD_BITS
) -> xr.DataArray:
    """True where a pixel is cloud / shadow / snow (per `bits`) or nodata (255)."""
    mask = sum(1 << b for b in bits)
    return ((fmask & mask) != 0) | (fmask == 255)


def clearest_hls_scenes(
    wkt_polygon: str,
    start_date: DateLike,
    end_date: DateLike,
    n: int = 3,
    collections: Iterable[str] = ("hls2-s30", "hls2-l30"),
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    clip: bool = False,
    prefer_latest: bool = False,
) -> tuple[list[tuple[xr.Dataset, dict[str, Any]]], int]:
    """Find the n least-obscured HLS days over a polygon and load them.

    Cloud cover is measured from Fmask *inside the polygon* (not the tile-wide
    eo:cloud_cover), counting cloud/shadow/snow and missing data as bad.
    S30 and L30 days are ranked together by bad fraction rounded to whole
    percent; ties go to the earliest date, or the latest with prefer_latest=True
    (use that for a pre-fire window so the scene is closest to the fire).
    Only Fmask is read for ranking; full bands are read for the n winners only.

    Returns ([(dataset, info), ...] best first, n_candidates). Each dataset has
    common band names (blue, green, red, nir, swir1, swir2, Fmask) as raw
    integers: reflectance int16 x0.0001 with nodata -9999, Fmask uint8 with
    nodata 255. clip=True sets pixels outside the polygon to nodata; clip=False
    keeps the full bounding box (use when the polygon is already a box).
    The list is shorter than n (or empty) when fewer scenes exist.
    """
    geom = Geometry(shapely.make_valid(wkt.loads(wkt_polygon)), crs="EPSG:4326")
    candidates: list[tuple[float, str, xr.Dataset]] = []

    for col in collections:
        items = search_pc(col, wkt_polygon, start_date, end_date)

        if not items:
            continue

        bands = HLS_COMMON_BANDS[col]

        ds = load_pc(
            items, wkt_polygon, list(bands), scale_factor={}, clip=clip, chunks={}
        ).rename(bands)

        inside = rasterize(geom, ds.odc.geobox)

        bad_frac = (
            fmask_bad(ds.Fmask, bad_bits).where(inside).mean(["y", "x"]).compute()
        )

        candidates += [
            (float(f), col, ds.isel(time=i)) for i, f in enumerate(bad_frac.values)
        ]

    # date order first, then a stable sort on rounded bad fraction: near-equal
    # scenes keep their date order
    candidates.sort(key=lambda c: c[2].time.values, reverse=prefer_latest)
    candidates.sort(key=lambda c: round(c[0], 2))

    scenes = []

    for frac, col, ds in candidates[:n]:
        ds = ds.load()
        scenes.append(
            (
                ds,
                {
                    "collection": col,
                    "date": str(ds.time.values)[:10],
                    "bad_frac": round(frac, 4),
                },
            )
        )
    return scenes, len(candidates)


def save_scene(
    ds: xr.Dataset, path: str | Path, tags: Mapping[str, Any] | None = None
) -> Path:
    """Write a clearest_hls_scenes dataset as one compressed int16 GeoTIFF.

    Read it back with open_scene(), which returns exactly the in-memory form
    (same dtypes, nodata values, coordinates and time), so downstream code only
    ever handles one representation.

    On disk (a GeoTIFF allows one dtype and one nodata value for all bands):
    bands in dataset order with names as band descriptions, all int16, nodata
    -9999 for every band (Fmask's 255 is remapped to -9999). Reflectance is
    stored x10000 (multiply by 0.0001). The acquisition time is kept in the
    "datetime" tag.
    """
    import rioxarray  # noqa: F401  (registers .rio)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = ds.copy()
    ds["Fmask"] = ds.Fmask.astype("int16").where(ds.Fmask != 255, -9999).astype("int16")
    names = list(ds.data_vars)
    arr = ds[names].to_array("band").astype("int16")
    arr.attrs = {"long_name": tuple(names)}
    arr = arr.rio.write_nodata(-9999)
    file_tags = {"reflectance_scale": 0.0001}
    if "time" in ds.coords and ds.time.size == 1:
        file_tags["datetime"] = str(ds.time.values)
    tmp = path.with_suffix(".part.tif")
    arr.rio.to_raster(
        tmp,
        compress="deflate",
        predictor=2,
        tiled=True,
        tags={**file_tags, **(tags or {})},
    )
    tmp.replace(path)
    return path


def open_scene(path: str | Path) -> xr.Dataset:
    """Read a save_scene GeoTIFF back into the same form clearest_hls_scenes returns.

    Variables blue, green, red, nir, swir1, swir2 as int16 (x0.0001, nodata
    -9999 in attrs) and Fmask as uint8 (nodata 255), on (y, x) with the file's
    CRS / transform, plus a scalar `time` coordinate. Use this instead of
    opening the GeoTIFFs directly so on-disk details (e.g. Fmask stored as
    -9999) never leak into analysis code.

    Files written before the "datetime" tag existed get time from the "date"
    tag (day precision).
    """

    da = rioxarray.open_rasterio(path)  # (band, y, x) int16
    names = da.attrs.get("long_name")
    if isinstance(names, str) or not names or len(names) != da.sizes["band"]:
        raise ValueError(f"{path}: band names missing; not a save_scene file?")
    with rasterio.open(path) as src:
        tags = src.tags()

    ds = da.assign_coords(band=list(names)).to_dataset("band")
    for name in list(ds.data_vars):
        v = ds[name]
        if name == "Fmask":
            v = v.where(v != -9999, 255).astype("uint8")
            v.attrs = {"nodata": 255}
        else:
            v = v.astype("int16")
            v.attrs = {"nodata": -9999}
        ds[name] = v
    ds.attrs = {}

    when = tags.get("datetime") or tags.get("date")
    if when:
        ds = ds.assign_coords(
            time=pd.Timestamp(when).to_datetime64().astype("datetime64[us]")
        )
    return ds
