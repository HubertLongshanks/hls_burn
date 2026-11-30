from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import xarray
import geopandas as gp

from hls_burn.data.fire_data import HLSFireData
from hls_burn.segmenters.segmenter import NODATA, Segmenter
from hls_burn.utils.geom_utils import classify_raster, vectorize_raster
from hls_burn.utils.pc_utils import CONFIG

# default thresholds: `severity_bins` in utils/pc_config.yaml (USGS dNBR classes)
SEVERITY_BINS: tuple[float, ...] = tuple(float(b) for b in CONFIG["severity_bins"])
SUPPORTED_INDEXES = Literal[
    "nbr", "nbr2", "dnbr", "offset_dnbr", "dnbr2", "rbr", "rdnbr"
]

if list(SEVERITY_BINS) != sorted(SEVERITY_BINS):
    raise ValueError("pc_config.yaml severity_bins must be ascending")

# USGS dNBR severity class names / colors, one per class of the default bins
USGS_STYLES = [
    ("Enhanced regrowth, high", "#7a8737"),
    ("Enhanced regrowth, low", "#acbe4d"),
    ("Unburned", "#0ae042"),
    ("Low", "#fff70b"),
    ("Moderate-low", "#ffaf38"),
    ("Moderate-high", "#ff641b"),
    ("High", "#a41fd6"),
]


class ThresholdSegmenter(Segmenter):
    """Threshold one index into classes: median filter -> bins -> sieve.

    Defaults give the USGS severity classes on plain dNBR (bins from
    `severity_bins` in utils/pc_config.yaml; codes 0..6: regrowth high,
    regrowth low, unburned, low, moderate-low, moderate-high, high). For a
    burned / unburned mask pass a single threshold, e.g. bins=(0.1,) gives
    0 unburned, 1 burned.

    With a perimeter or an unburned reference area, offset dNBR removes
    between-date change unrelated to the fire:
    ThresholdSegmenter("offset_dnbr", index_kwargs={"reference": unburned_wkt}).

    Args:
        index (str, optional): HLSFireData index to threshold, called as
            fire.calc_<index>(). Defaults to "dnbr".
        bins (Sequence[float], optional): ascending class thresholds.
            Defaults to the USGS severity bins.
        index_kwargs (dict | None, optional): passed to fire.calc_<index>().
        **classify_kwargs: passed to classify_raster (median_filter,
            min_sieve_pixel_size, ...).

    Example:
        >>> fire = HLSFireData(); fire.load_scenes("pre.tif", "post.tif")
        >>> classes = ThresholdSegmenter().segment(fire)        # USGS classes
        >>> burned = ThresholdSegmenter(bins=(0.1,)).segment(fire)  # binary
    """

    def __init__(
        self,
        index: SUPPORTED_INDEXES = "dnbr",
        bins: Sequence[float] = SEVERITY_BINS,
        index_kwargs: dict[str, Any] | None = None,
        **classify_kwargs,
    ):
        self.index = index
        self.bins = tuple(float(b) for b in bins)
        self.index_kwargs = dict(index_kwargs or {})
        self.classify_kwargs = classify_kwargs

        self.polygons: gp.GeoDataFrame | None = None

    def polygonize(self, classes: Sequence[int] | None = None, **kwargs):
        """Polygons of the last segmentation, one row per connected patch.

        Args:
            classes (Sequence[int] | None, optional): class codes to trace.
                Defaults to the burned classes: those whose lower bin edge is
                > 0 (e.g. low..high for the USGS bins, 1 for bins=(0.1,)).
            **kwargs: passed to vectorize_raster (min_poly_size,
                simplify_tolerance, ...).

        Returns:
            gp.GeoDataFrame | None: polygons with a "class" column, also stored
            in `polygons`; None if nothing is burned.
        """
        assert (self.segmentation is not None) and (
            isinstance(self.segmentation, xarray.DataArray)
        ), "self.segmentation is undefined or not expected instance. You have to segment your computed index first to polygonize."

        if classes is None:  # class i covers [bins[i-1], bins[i])
            classes = [i for i in range(1, len(self.bins) + 1) if self.bins[i - 1] > 0]

        seg = self.segmentation.values
        self.polygons = vectorize_raster(
            raster=seg,
            mask=np.isin(seg, classes),  # NODATA and unburned classes excluded
            crs=self.segmentation.rio.crs,
            transform=self.segmentation.rio.transform(),
            **kwargs,
        )

        return self.polygons

    def segment(self, fire: HLSFireData) -> xarray.DataArray:
        """Class codes 0..len(bins) of the index on the scene grid, NODATA where
        the index is NaN."""

        da = getattr(fire, f"calc_{self.index}")(**self.index_kwargs)  # e.g. calc_dnbr

        values = da.values

        classes = classify_raster(
            values,
            ~np.isnan(values),
            bins=np.asarray(self.bins, dtype="float32"),
            nan_class=NODATA,
            **self.classify_kwargs,
        )

        return self._wrap(classes, da)

    def class_styles(self) -> dict[int, tuple[str, str]]:
        """USGS names/colors for the default severity bins, else value ranges."""

        if self.bins == SEVERITY_BINS and len(self.bins) == len(USGS_STYLES) - 1:
            return dict(enumerate(USGS_STYLES))

        import matplotlib.pyplot as plt

        edges = ["-inf", *(f"{b:g}" for b in self.bins), "inf"]

        cmap = plt.get_cmap("RdYlGn_r", len(edges) - 1)

        return {
            i: (f"{self.index} {edges[i]} to {edges[i + 1]}", cmap(i))
            for i in range(len(edges) - 1)
        }
