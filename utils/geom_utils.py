import cv2
from typing import Optional, Union
import geopandas as gpd
import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import shape
from scipy.ndimage import binary_fill_holes
from warnings import warn
from pyproj import CRS
from rasterio import features
from numpy.lib.stride_tricks import sliding_window_view
import warnings


def fill_holes_multi_edge(
    mask: np.ndarray,
    valid: np.typing.NDArray[np.bool],
    nodata: int,
    kernel_size: tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Close small gaps (morphological closing with a `kernel_size` rectangle),
    then fill enclosed holes in a binary mask. Returns the input dtype."""
    orig_dtype = mask.dtype

    binary_uint8 = ((mask > 0) & valid).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    closed = cv2.morphologyEx(binary_uint8, cv2.MORPH_CLOSE, kernel, iterations=1)

    filled = binary_fill_holes(closed)

    filled = filled.astype(orig_dtype)

    filled[~valid] = nodata

    return filled


def sieve_raster(
    raster: np.typing.NDArray[np.uint8],
    mask: np.typing.NDArray[np.bool],
    min_pixel_size: int = 10,
    connectivity: int = 8,
) -> np.typing.NDArray[np.uint8]:
    """Remove small patches from a class raster (minimum mapping unit).

    Connected patches of any class with fewer than `min_pixel_size` pixels are
    merged into their largest neighbouring patch (rasterio.features.sieve /
    GDAL sieve). Works on multiclass rasters, so no class conflicts arise.
    Pixels where `mask` is False are excluded: they are never sieved, never
    merged into, and keep their original value (e.g. a masked/no-data code).

    Args:
        raster (np.typing.NDArray[np.uint8]): 2D integer class raster. Must be
            uint8, uint16, int16 or int32; float, bool and int64 rasters are
            rejected by rasterio with a ValueError. Classify continuous indices
            (e.g. dNBR) before sieving.
        mask (np.typing.NDArray[np.bool]): 2D array, True for pixels to include
            in sieving (e.g. `raster > 0` when 0 marks masked pixels). Must be
            bool or uint8.
        min_pixel_size (int, optional): smallest patch size to keep, in pixels;
            patches with fewer pixels are merged away and patches of exactly
            this size are kept. At 30 m, 10 pixels = 0.9 ha. Defaults to 10.
        connectivity (int, optional): 8 (pixels touching at corners belong to
            the same patch) or 4 (edges only). Defaults to 8.

    Returns:
        np.typing.NDArray[np.uint8]: sieved raster, same shape and dtype as
        `raster`.

    Raises:
        ValueError: if `raster` or `mask` has an unsupported dtype.

    Examples:
        >>> classes = classify_raster(dnbr.values, valid.values, bins, sieve_filter=False)
        >>> sieved = sieve_raster(classes, mask=classes != 255, min_pixel_size=10)
    """

    return features.sieve(
        source=raster, size=min_pixel_size, mask=mask, connectivity=connectivity
    )


def nanmedian_filter(
    values: np.typing.NDArray[np.float32], size: int = 3, keep_nan=True
) -> np.typing.NDArray[np.float32]:
    """Median filter that ignores NaN neighbours.

    Each output pixel is the median of the non-NaN values in the size x size
    window around it (np.nanmedian over a sliding_window_view). Windows with
    no valid values give NaN, and edge pixels use only their real neighbours
    (the array is padded with NaN). With an even number of valid neighbours
    the two middle values are averaged, so use it on continuous values such
    as NBR / dNBR / RBR, not on class codes or bit masks (e.g. Fmask).

    Nodata must already be NaN: other sentinels such as -9999 in raw HLS bands
    are treated as real values, so convert them first (e.g.
    `band.where(band != -9999)`).

    Args:
        values (np.typing.NDArray[np.float32]): 2D array with NaN for nodata.
            An xarray DataArray is accepted, but the result is a plain numpy
            array (coordinates and CRS are not kept).
        size (int, optional): window size in pixels; must be odd. Defaults to 3.
        keep_nan (bool, optional): keep NaN input pixels NaN, so masked pixels
            (cloud, water, ...) are not filled from their neighbours. False
            fills them with the median of their valid neighbours. Defaults to
            True.

    Returns:
        np.typing.NDArray[np.float32]: filtered array, same shape as `values`.

    Raises:
        AssertionError: if `size` is even.

    Notes:
        Processes the whole array at once; memory peaks at roughly
        size**2 x the input size (about 480 MB for a 3660 x 3660 tile with
        size=3).

    Examples:
        >>> smoothed = nanmedian_filter(dnbr.values, size=3)
        >>> smoothed_da = dnbr.copy(data=smoothed)  # put back on the DataArray grid
    """

    assert size % 2 != 0, "Only odd kernel sizes supported."

    r = size // 2

    p = np.pad(values.astype("float32", copy=False), r, constant_values=np.nan)

    win = sliding_window_view(p, (size, size))  # (H, W, size, size)

    with warnings.catch_warnings():

        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows

        out = np.nanmedian(win, axis=(-2, -1))

    if keep_nan:
        out[np.isnan(values)] = np.nan

    return out


def classify_raster(
    raster: np.typing.NDArray[np.float32],
    valid_mask: np.typing.NDArray[np.bool],
    bins: np.ndarray[tuple[int], np.dtype[np.float32]],
    nan_class: int = 255,
    median_filter: bool = True,
    keep_nan: bool = True,
    median_kernel_size: int = 3,
    sieve_filter: bool = True,
    min_sieve_pixel_size: int = 10,  # 0.9 ha at 30 m
    sieve_connectivity: int = 8,
    flood_fill: bool = False,
) -> np.typing.NDArray[np.uint8]:
    """Classify a continuous raster (e.g. dNBR) into class codes.

    Runs, in order: optional NaN-aware median filter on the values, np.digitize
    against the sorted `bins`, then an optional sieve on the class codes.
    Pixels that are False in `valid_mask` or NaN get `nan_class` and are
    excluded from the sieve.

    Class codes: 0 below bins[0], i for bins[i-1] <= value < bins[i], and
    len(bins) at or above bins[-1].

    Args:
        raster (np.typing.NDArray[np.float32]): 2D values, NaN for nodata.
        valid_mask (np.typing.NDArray[np.bool]): 2D, True for usable pixels.
        bins (np.ndarray[tuple[int], np.dtype[np.float32]]): 1D thresholds;
            sorted internally.
        nan_class (int, optional): code for nodata; must fit uint8 and not
            collide with 0..len(bins). Defaults to 255.
        median_filter (bool, optional): median filter before classifying.
            Defaults to True.
        keep_nan (bool, optional): keep NaN pixels NaN in the median filter.
            Defaults to True.
        median_kernel_size (int, optional): odd median window size. Defaults to 3.
        sieve_filter (bool, optional): sieve after classifying. Defaults to True.
        min_sieve_pixel_size (int, optional): smallest patch to keep, in pixels.
            Defaults to 10.
        sieve_connectivity (int, optional): 8 or 4. Defaults to 8.
        flood_fill (bool, optional): Flood fill the mask so that there are no internal holes (all polygons will be convex). Currently only should be true on binary rasters - multiclass not currently supported.

    Returns:
        np.typing.NDArray[np.uint8]: class codes, `nan_class` where nodata.

    Raises:
        AssertionError: if `median_kernel_size` is even.

    Examples:
        `dnbr` and `valid` come from compute_offset_dnbr (DataArrays):

        >>> usgs = np.array([-0.25, -0.10, 0.10, 0.27, 0.44, 0.66], dtype="float32")
        >>> classes = classify_raster(dnbr.values, valid.values, bins=usgs)
        >>> classes_da = dnbr.copy(data=classes)  # back on the DataArray grid
    """

    bins = bins[np.argsort(bins)]

    if median_filter:
        raster = nanmedian_filter(
            values=raster, size=median_kernel_size, keep_nan=keep_nan
        )

    classified = np.digitize(x=raster, bins=bins).astype(np.uint8)

    not_nodata = valid_mask & ~(np.isnan(raster))

    classified[~not_nodata] = nan_class

    if flood_fill:
        classified = fill_holes_multi_edge(
            mask=classified, valid=not_nodata, nodata=nan_class
        )

    if sieve_filter:
        classified = sieve_raster(
            raster=classified,
            mask=not_nodata,
            min_pixel_size=min_sieve_pixel_size,
            connectivity=sieve_connectivity,
        )

    return classified


def vectorize_raster(
    raster: np.typing.NDArray[np.uint8],
    mask: np.typing.NDArray[np.bool],
    transform: Affine,
    crs: Optional[Union[str, int, object, CRS]],
    simplify_tolerance: Optional[float] = None,
    min_poly_size: int | float | None = None,
    max_poly_size: int | float | None = None,
) -> gpd.GeoDataFrame:
    """Trace the masked pixels of a class raster into polygons, with optional
    size filtering and smoothing.

    Pixels where `mask` is True are traced with rasterio.features.shapes using
    8-connectivity: each connected patch of one class value becomes a polygon,
    and pixels touching only at a corner join the same polygon. Enclosed pixels
    of other classes or outside the mask (e.g. unburned islands) become holes.
    Polygon edges follow pixel boundaries exactly, so areas match the pixel
    count unless `simplify_tolerance` is used.

    Args:
        raster (np.typing.NDArray[np.uint8]): 2D uint8 class raster; its
            values fill the "class" column.
        mask (np.typing.NDArray[np.bool_]): 2D boolean array, True for the
            pixels to vectorize, e.g. `np.isin(raster, burned_classes)`.
        transform (Affine): affine transform mapping pixel (col, row) to map
            (x, y) coordinates, e.g. `da.rio.transform()`.
        crs (str | int | CRS | None): coordinate reference system of
            `transform`, e.g. an EPSG code, WKT, pyproj.CRS or `da.rio.crs`.
            Use a projected CRS for meaningful areas and distances.
        simplify_tolerance (float, optional): smoothing distance in CRS units.
            Each polygon is buffered out and back in by this distance (closing,
            which fills gaps and holes narrower than about twice the distance
            and slightly increases area), then simplified with Douglas-Peucker
            at the same tolerance to remove staircase vertices. Applied after
            the size filters. Defaults to None (no smoothing).
        min_poly_size (float | int, optional): minimum polygon area, in CRS
            units, to keep; smaller polygons are dropped before smoothing.
            Defaults to None (no minimum).
        max_poly_size (float | int, optional): maximum polygon area, in CRS
            units, to keep; larger polygons are dropped before smoothing.
            Defaults to None (no maximum).

    Returns:
        gpd.GeoDataFrame | None: one row per polygon with "geometry" and "class"
        columns, in `crs`. None (with a warning for an empty mask) if the mask
        has no True pixels or no polygon passes the size filters.

    Raises:
        ValueError: if `raster` is not 2D.
        TypeError: if `raster` is not uint8.

    Examples:
        `seg` is a uint8 class DataArray, e.g. a Segmenter's `segmentation`:

        >>> polys = vectorize_raster(
        ...     seg.values, mask=seg.values == 1,
        ...     transform=seg.rio.transform(), crs=seg.rio.crs,
        ...     min_poly_size=900 * 10,  # drop polygons under 10 pixels (30 m)
        ... )
    """
    if raster.ndim != 2:
        raise ValueError(f"Expected a 2D array, but got shape {raster.shape}")

    if raster.dtype != np.uint8:
        raise TypeError(
            "Masks are expected to be of boolean datatype. try arr >= value as a mask to pass."
        )

    results = (
        {"geometry": shape(geom), "class": val}
        for geom, val in shapes(raster, mask=mask, transform=transform, connectivity=8)
    )

    try:
        gdf = gpd.GeoDataFrame(results)

        gdf = gdf.set_geometry("geometry")
        gdf = gdf.set_crs(crs)
    except:
        warn(
            "Building vector geometries for failed, this is usually because there were no detections."
        )
        return None

    if gdf.empty:
        return gdf

    if min_poly_size is not None:
        keep_mask = gdf.area >= min_poly_size

        gdf = gdf[keep_mask]

    if max_poly_size is not None:
        keep_mask = gdf.area <= max_poly_size

        gdf = gdf[keep_mask]

    # return None if we dropped all the geoms
    if len(gdf) == 0:
        return None

    # simplify staircase edges (reduces unnecessary pixel vertices)
    if simplify_tolerance and simplify_tolerance > 0:

        gdf.geometry = gdf.geometry.buffer(simplify_tolerance).buffer(
            -1 * simplify_tolerance
        )

        gdf["geometry"] = gdf["geometry"].simplify(
            simplify_tolerance, preserve_topology=True
        )

    return gdf
