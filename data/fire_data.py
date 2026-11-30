import datetime
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray
from shapely.geometry.base import BaseGeometry
from shapely.io import from_wkt, to_wkt

from hls_burn.utils.nbr_utils import (
    FMASK_WATER,
    _inside,
    _to_data_crs,
    compute_dnbr,
    compute_dnbr2,
    compute_nbr,
    compute_nbr2,
    compute_offset_dnbr,
    compute_rbr,
    compute_rdnbr,
)
from hls_burn.utils.pc_utils import (
    REFLECTANCE_NODATA,
    DateLike,
    clearest_hls_scenes,
    open_scene,
    save_scene,
)

Window = Literal["pre", "post"]
GeomLike = str | BaseGeometry  # WKT or shapely geometry, lon/lat (EPSG:4326)


def _as_geom(geom: GeomLike | None) -> BaseGeometry | None:
    """WKT -> shapely; shapely geometries and None pass through."""
    return from_wkt(geom) if isinstance(geom, str) else geom


class HLSFireData:
    """A fire's pre- and post-fire HLS scene, burn indices, and optionally a perimeter.

    The plain indices (calc_nbr, calc_dnbr, ...) need no perimeter. Offset
    indices need a perimeter or an unburned `reference` area, and label_mask()
    (training labels) needs a perimeter.

    Every calc_* method returns a DataArray (NaN where invalid) and also stores
    it in `computed_index`. Water is masked from the pre-fire scene only, since
    Fmask often flags fresh char as water in the post-fire scene.

    Example:
        >>> d = HLSFireData()
        >>> d.get_clearest_hls_scenes_pre_post(search_box, start, end)
        >>> d.calc_dnbr()
        >>> d.plot_computed_index()
        >>> d.show_scenes()

        >>> d = HLSFireData(perimeter=wkt)
        >>> d.load_scenes("pre_1.tif", "post_1.tif")
    """

    def __init__(self, perimeter: GeomLike | None = None):
        self.perimeter: BaseGeometry | None = _as_geom(perimeter)
        self.pre: xarray.Dataset | None = None
        self.post: xarray.Dataset | None = None
        self.computed_index: xarray.DataArray | None = None

    # ------------------------------------------------------------------ scenes
    def load_scenes(self, pre_path: str | Path, post_path: str | Path) -> None:
        """Load a pre and a post scene saved with save_scenes."""
        self.pre, self.post = open_scene(pre_path), open_scene(post_path)

    def save_scenes(self, pre_path: str | Path, post_path: str | Path) -> None:
        """Write the pre and post scenes as GeoTIFFs (see save_scene)."""

        assert (self.pre is not None) and (
            self.post is not None
        ), "Pre or post are undefined. Download the clearest available scenes within your timeframe first."

        save_scene(self.pre, path=pre_path)
        save_scene(self.post, path=post_path)

    def get_clearest_hls_scenes_pre_post(
        self,
        start_date: DateLike,
        end_date: DateLike,
        search_area: GeomLike | None = None,
        pre_offset_days: int = 30,
        post_offset_days: int = 30,
        max_nodata_frac: float = 0.25,
        **kwargs,
    ) -> None:
        """Download the clearest pre and post scene.
        If the fire has a perimeter from when you instsantiated it - that will be used to download.
        Otherwise, pass an AOI polygon as a shapely geom or WKT string to search.

        Pre window: [start_date - pre_offset_days, start_date].
        Post window: [end_date, end_date + post_offset_days].
        Among equally clear scenes, the one closest to the fire is chosen
        (latest pre, earliest post). Warns when a chosen scene is more than
        `max_nodata_frac` missing, cloud, shadow or snow (per Fmask) inside the
        search area, so you can widen the window.
        kwargs go to clearest_hls_scenes (collections, bad_bits, clip).

        Raises:
            ValueError: if a window has no scene.
        """
        area = _as_geom(search_area)

        if area is None and isinstance(self.perimeter, BaseGeometry):
            area = self.perimeter.convex_hull

        start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
        windows = {
            "pre": (start - datetime.timedelta(days=pre_offset_days), start),
            "post": (end, end + datetime.timedelta(days=post_offset_days)),
        }
        for name, (a, b) in windows.items():
            scenes, _ = clearest_hls_scenes(
                to_wkt(area), a, b, n=1, prefer_latest=name == "pre", **kwargs
            )
            if not scenes:
                raise ValueError(f"no {name} scene between {a} and {b}")
            ds, info = scenes[0]
            setattr(self, name, ds)

            # nodata = missing pixels (Fmask fill / reflectance nodata), plus what
            # clearest_hls_scenes counts as bad inside the search area (cloud,
            # shadow, snow and missing)
            missing = float(((ds.Fmask == 255) | (ds.nir == REFLECTANCE_NODATA)).mean())
            unusable = max(missing, float(info["bad_frac"]))
            if unusable > max_nodata_frac:
                days = pre_offset_days if name == "pre" else post_offset_days
                warnings.warn(
                    f"best {name} scene ({info['date']}, {info['collection']}) is "
                    f"{100 * unusable:.0f}% nodata/cloud ({100 * missing:.0f}% missing pixels) "
                    f"in the search area; window {a.date()} to {b.date()}. "
                    f"Consider a longer window, e.g. {name}_offset_days={2 * days}.",
                    stacklevel=2,
                )

    # ----------------------------------------------------------------- indices
    def _store(self, result, name: str, diverging: bool) -> xarray.DataArray:
        """index.where(valid) -> computed_index; offset info (if any) into attrs."""
        index, valid, *info = result
        out = index.where(valid).rename(name)
        if info:  # compute_offset_dnbr's info dict
            out.attrs.update(
                {k: v for k, v in info[0].items() if k != "reference_mask"}
            )
        out.attrs["diverging"] = diverging
        self.computed_index = out
        return out

    def _geom(self, perimeter, reference) -> dict:
        """perimeter/reference kwargs; self.perimeter when neither is given."""
        perimeter, reference = _as_geom(perimeter), _as_geom(reference)
        if perimeter is None and reference is None:
            perimeter = self.perimeter
        return {"perimeter": perimeter, "reference": reference}

    def _single_scene(self, fn, window: Window, kwargs: dict):
        """NBR / NBR2 of one scene. For the post scene, water comes from the pre
        scene (as in the dNBR family): Fmask often flags fresh char as water."""
        if (
            window == "pre"
            or not kwargs.get("strip_water", True)
            or not kwargs.get("mask_fmask", True)
        ):
            return fn(getattr(self, window), **kwargs)

        index, valid = fn(self.post, **{**kwargs, "strip_water": False})
        fm = self.pre["Fmask"]
        water_bits = sum(1 << b for b in kwargs.get("fmask_water", FMASK_WATER))
        pre_water = (fm.where(fm != 255, 0).astype("uint8") & water_bits) != 0
        valid = valid & ~pre_water
        return index.where(valid), valid

    def calc_nbr(self, window: Window = "post", **kwargs) -> xarray.DataArray:
        """NBR of the pre or post scene, named "nbr_<window>".

        For the post scene, water is masked using the pre scene's Fmask.
        kwargs go to compute_nbr.
        """
        return self._store(
            self._single_scene(compute_nbr, window, kwargs), f"nbr_{window}", False
        )

    def calc_nbr2(self, window: Window = "post", **kwargs) -> xarray.DataArray:
        """NBR2 of the pre or post scene, named "nbr2_<window>".

        For the post scene, water is masked using the pre scene's Fmask.
        kwargs go to compute_nbr2.
        """
        return self._store(
            self._single_scene(compute_nbr2, window, kwargs), f"nbr2_{window}", False
        )

    def calc_dnbr(self, **kwargs) -> xarray.DataArray:
        """dNBR = NBR_pre - NBR_post; water masked from the pre scene only.

        kwargs go to compute_dnbr.
        """
        return self._store(compute_dnbr((self.pre, self.post), **kwargs), "dnbr", True)

    def calc_offset_dnbr(
        self, perimeter=None, reference=None, **kwargs
    ) -> xarray.DataArray:
        """dNBR minus the median dNBR of an unburned reference area.

        Uses `self.perimeter` unless `perimeter` or `reference` is given.
        The offset and reference pixel count go into the result's attrs.
        kwargs go to compute_offset_dnbr.
        """
        result = compute_offset_dnbr(
            (self.pre, self.post), **self._geom(perimeter, reference), **kwargs
        )
        return self._store(result, "offset_dnbr", True)

    def calc_dnbr2(self, offset=False, perimeter=None, reference=None, **kwargs):
        """dNBR2 = NBR2_pre - NBR2_post, optionally offset-corrected.

        With `offset=True`, uses `self.perimeter` unless `perimeter` or
        `reference` is given. kwargs go to compute_dnbr2.
        """
        geom = self._geom(perimeter, reference) if offset else {}
        result = compute_dnbr2((self.pre, self.post), offset=offset, **geom, **kwargs)
        return self._store(result, "dnbr2", True)

    def calc_rbr(self, offset=False, perimeter=None, reference=None, **kwargs):
        """RBR = dNBR / (NBR_pre + 1.001), optionally offset-corrected.

        With `offset=True`, uses `self.perimeter` unless `perimeter` or
        `reference` is given. kwargs go to compute_rbr.
        """
        geom = self._geom(perimeter, reference) if offset else {}
        result = compute_rbr((self.pre, self.post), offset=offset, **geom, **kwargs)
        return self._store(result, "rbr", True)

    def calc_rdnbr(self, offset=False, perimeter=None, reference=None, **kwargs):
        """RdNBR = dNBR / sqrt(|NBR_pre|), optionally offset-corrected.

        With `offset=True`, uses `self.perimeter` unless `perimeter` or
        `reference` is given. kwargs go to compute_rdnbr.
        """
        geom = self._geom(perimeter, reference) if offset else {}
        result = compute_rdnbr((self.pre, self.post), offset=offset, **geom, **kwargs)
        return self._store(result, "rdnbr", True)

    # ------------------------------------------------------------------ labels
    def label_mask(self, buffer_m: float = 0.0) -> xarray.DataArray:
        """True inside the perimeter (optionally buffered, meters) on the scene grid."""
        if self.perimeter is None:
            raise RuntimeError(
                "label_mask needs a perimeter: HLSFireData(perimeter=...)"
            )
        like = self.post.nir
        geom = _to_data_crs(self.perimeter, "EPSG:4326", like.rio.crs)
        return _inside(geom.buffer(buffer_m) if buffer_m else geom, like).rename(
            "label"
        )

    # ------------------------------------------------------------ visualization
    def _outline(self, ax, crs, x, y, color):
        """Draw the perimeter (if any) on `ax` and fit the axes to the x/y grid."""
        import geopandas as gpd

        if self.perimeter is not None:
            gpd.GeoSeries([self.perimeter], crs="EPSG:4326").to_crs(crs).boundary.plot(
                ax=ax, color=color, linewidth=1
            )
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[-1], y[0])
        ax.set_axis_off()

    def show_scenes(self, bands: tuple[str, str, str] = ("red", "green", "blue")):
        """Pre and post scene side by side (2-98% stretch).

        Use bands=("swir2", "nir", "red") for a false-color burn view.
        Returns the two axes (pre, post); save with axes[0].figure.savefig(...).
        """
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        for ax, (name, ds) in zip(axes, (("pre", self.pre), ("post", self.post))):
            arr = np.stack([ds[b].values.astype("float32") for b in bands], -1)
            ok = (arr != REFLECTANCE_NODATA).all(-1)
            lo, hi = np.percentile(arr[ok], (2, 98)) if ok.any() else (0, 1)
            img = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
            img[~ok] = 1  # nodata white
            x, y = ds.x.values, ds.y.values
            ax.imshow(img, extent=[x[0], x[-1], y[-1], y[0]])
            ax.set_title(f"{name} {str(ds.time.values)[:10]}")
            self._outline(ax, ds.rio.crs, x, y, "#ff00ff")
        fig.tight_layout()
        return axes  # not the Figure: Jupyter would display a returned Figure twice

    def plot_computed_index(self, vmin=None, vmax=None, cmap=None, ax=None):
        """Plot `computed_index`. NaN is grey; differenced indices use a diverging
        map centred on 0 (burn red). Limits default to the 2-98th percentile."""
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize, TwoSlopeNorm

        da = self.computed_index
        values = da.values
        diverging = da.attrs.get("diverging", False)
        lo, hi = np.nanpercentile(values, [2, 98])
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
        cm = matplotlib.colormaps[
            cmap or ("RdYlGn_r" if diverging else "RdYlGn")
        ].copy()
        cm.set_bad("#bdbdbd")
        norm = (
            TwoSlopeNorm(0, vmin, vmax)
            if diverging and vmin < 0 < vmax
            else Normalize(vmin, vmax)
        )

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 8))
        x, y = da.x.values, da.y.values
        im = ax.imshow(values, extent=[x[0], x[-1], y[-1], y[0]], cmap=cm, norm=norm)
        ax.figure.colorbar(im, ax=ax, shrink=0.8, extend="both", label=da.name)
        ax.set_title(f"{da.name}  (median {np.nanmedian(values):.3f})")
        self._outline(ax, da.rio.crs, x, y, "black")
        return ax
