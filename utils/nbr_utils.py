from collections.abc import Iterable
from typing import Any

import numpy as np
import shapely
import xarray
import rioxarray
from pyproj import CRS, Transformer
from rasterio.features import geometry_mask

from hls_burn.utils.pc_utils import (
    FMASK_BAD_BITS,
    load_config,
)  # read from pc_config.yaml (fmask_bad_bits)

FMASK_WATER = load_config()["fmask_water"]


def _to_data_crs(
    geom: shapely.Geometry | str, geom_crs: Any, data_crs: Any
) -> shapely.Geometry:
    """Parse WKT if needed, repair, and reproject a geometry into the raster's CRS."""
    if isinstance(geom, str):
        geom = shapely.from_wkt(geom)

    geom = shapely.make_valid(geom)

    src, dst = CRS.from_user_input(geom_crs), CRS.from_user_input(data_crs)

    if src == dst:
        return geom

    tf = Transformer.from_crs(src, dst, always_xy=True)

    return shapely.transform(geom, tf.transform, interleaved=False)


def _inside(geom: shapely.Geometry, like: xarray.DataArray) -> xarray.DataArray:
    """Boolean DataArray, True for pixels whose centre falls inside `geom`."""

    if geom.is_empty:
        return xarray.zeros_like(like, dtype=bool)

    out = ~geometry_mask(
        [geom], out_shape=like.shape, transform=like.rio.transform(), all_touched=False
    )

    return xarray.DataArray(out, coords=like.coords, dims=like.dims)


def fmask_valid(
    data: xarray.Dataset,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
    nodata: float = -9999,
    fmask_nodata: int = 255,
) -> xarray.DataArray:
    """True where the HLS Fmask band says a pixel is usable.

    A pixel is unusable if Fmask is missing (255 in data from clearest_hls_scenes /
    load_pc, -9999 in the saved GeoTIFFs, or NaN), if any of `bad_bits` is set, or,
    when `strip_water` is True, if any of `fmask_water` is set.

    HLS v2 Fmask bits: 0 cirrus (unused), 1 cloud, 2 adjacent to cloud/shadow,
    3 cloud shadow, 4 snow/ice, 5 water, 6-7 aerosol level (never masked here).

    Args:
        data (xarray.Dataset): dataset with an "Fmask" variable.
        bad_bits (Iterable[int], optional): bits that make a pixel unusable.
            Defaults to fmask_bad_bits in pc_config.yaml (1, 2, 3, 4).
        fmask_water (Iterable[int], optional): water bit(s). Defaults to
            fmask_water in pc_config.yaml (5).
        strip_water (bool, optional): also treat water as unusable (water has low
            NBR and can look burned). Defaults to True.
        nodata (float, optional): Fmask fill value in saved GeoTIFFs. Defaults to -9999.
        fmask_nodata (int, optional): native HLS Fmask fill value. Defaults to 255.

    Returns:
        xarray.DataArray: boolean mask, True = usable, on the same grid as `data`.
    """
    fm = data["Fmask"]
    missing = fm.isnull() | (fm == nodata) | (fm == fmask_nodata)
    bits = fm.where(~missing, 0).astype("uint8")  # safe for bit tests
    bad_mask = sum(1 << b for b in bad_bits)

    water_mask = sum(1 << b for b in fmask_water)

    if strip_water:
        bad_mask = bad_mask | water_mask

    return ~missing & ((bits & bad_mask) == 0)


def _normalized_difference(
    data: xarray.Dataset,
    band_a: str,
    band_b: str,
    nodata: float,
    mask_fmask: bool,
    bad_bits: Iterable[int],
    fmask_water: Iterable[int],
    strip_water: bool,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """(a - b) / (a + b) with the shared validity rules; returns (index, valid)."""
    a = data[band_a].astype("float32")
    b = data[band_b].astype("float32")

    # both bands > 0 keeps the index inside (-1, 1) (see compute_nbr)
    valid = (a != nodata) & (b != nodata) & (a > 0) & (b > 0)

    if mask_fmask:
        if "Fmask" not in data:
            raise KeyError(
                "mask_fmask=True needs an 'Fmask' variable; load it or pass mask_fmask=False"
            )
        valid = valid & fmask_valid(
            data,
            bad_bits=bad_bits,
            fmask_water=fmask_water,
            strip_water=strip_water,
            nodata=nodata,
        )

    # divide only where valid (NaN elsewhere) so zero denominators on masked
    # pixels don't raise numpy / dask "divide by zero" warnings
    index = (a - b) / (a + b).where(valid)
    ok = valid & np.isfinite(index)
    return index.where(ok, np.nan), ok


def _pre_minus_post(
    index_fn, data: tuple[xarray.Dataset, xarray.Dataset], **mask_kwargs
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """index(pre) - index(post), invalid where either scene is; checks the grids match.

    Water is taken from the pre-fire scene only: Fmask often flags fresh char
    (and shaded burned slopes) as water after a fire, so post-only "water" is
    kept, while water present before the fire is still dropped.
    """
    pre_idx, pre_valid = index_fn(data[0], **mask_kwargs)
    post_idx, post_valid = index_fn(data[1], **{**mask_kwargs, "strip_water": False})

    try:
        xarray.align(pre_idx, post_idx, join="exact")
    except ValueError as e:
        raise ValueError(
            "Your pre and post do not exist on the same grid - invalid comparison."
        ) from e

    diff = pre_idx - post_idx
    ok = pre_valid & post_valid
    return diff.where(ok & np.isfinite(diff), np.nan), ok


def _offset_correct(
    index: xarray.DataArray,
    valid: xarray.DataArray,
    perimeter: shapely.Geometry | str | None,
    perimeter_crs: Any,
    reference: shapely.Geometry | str | None,
    inner_buffer_m: float,
    outer_buffer_m: float | None,
    min_pixels: int,
) -> tuple[xarray.DataArray, dict[str, Any]]:
    """Subtract the median of `index` over the unburned reference area.

    Reference selection is documented in compute_offset_dnbr(). Returns
    (index - offset, info) with info = {"offset", "n_reference_pixels",
    "reference_mask"}.
    """
    if perimeter is None and reference is None:
        raise ValueError("give a fire `perimeter` or an unburned `reference` polygon")
    if (
        reference is None
        and outer_buffer_m is not None
        and outer_buffer_m <= inner_buffer_m
    ):
        raise ValueError(
            f"outer_buffer_m ({outer_buffer_m}) must be larger than inner_buffer_m ({inner_buffer_m})"
        )

    data_crs = index.rio.crs
    if data_crs is None:
        raise ValueError("scenes have no CRS; can't place the polygons on the grid")

    if reference is not None:
        # user-chosen unburned area, used exactly as given
        ref_mask = valid & _inside(
            _to_data_crs(reference, perimeter_crs, data_crs), index
        )
    else:
        if not CRS.from_user_input(data_crs).is_projected:
            raise ValueError(
                f"scenes must be in a projected CRS in meters (e.g. UTM) so buffers are in meters; got {data_crs}"
            )
        perim = _to_data_crs(perimeter, perimeter_crs, data_crs)
        ref_mask = valid & ~_inside(perim.buffer(inner_buffer_m), index)
        if outer_buffer_m is not None:
            ref_mask = ref_mask & _inside(perim.buffer(outer_buffer_m), index)

    n_ref = int(ref_mask.sum())
    if n_ref < min_pixels:
        raise ValueError(
            f"only {n_ref} valid unburned reference pixels (need {min_pixels}); "
            "scene may be too cloudy or the reference area too small"
        )

    # np.nanmedian on the loaded values: dask can't take a median over the whole
    # array in parallel, and the reference set is already computed above
    offset = float(np.nanmedian(index.where(ref_mask).values))
    info = {"offset": offset, "n_reference_pixels": n_ref, "reference_mask": ref_mask}
    return index - offset, info


def compute_nbr(
    data: xarray.Dataset,
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """Compute the Normalized Burn Ratio, NBR = (NIR - SWIR2) / (NIR + SWIR2).

    Works on raw HLS integers (the 0.0001 scale factor cancels) or scaled floats.
    Pixels are invalid (NaN) where NIR or SWIR2 is nodata or NaN, where NIR or
    SWIR2 is <= 0, and, if `mask_fmask` is True, where fmask_valid() is False.

    Dropping non-positive reflectance matters: HLS allows small negative values
    over very dark surfaces (water edges, shadow, char), which make NIR + SWIR2
    near zero or negative and push NBR far outside its range. With both bands
    > 0, NBR is guaranteed to lie in (-1, 1).

    Args:
        data (xarray.Dataset): HLS scene with "nir", "swir2" and, when
            `mask_fmask` is True, "Fmask" variables.
        nodata (float, optional): reflectance / Fmask fill value. Defaults to -9999.
        mask_fmask (bool, optional): also drop pixels Fmask flags as unusable.
            Defaults to True.
        bad_bits (Iterable[int], optional): Fmask bits treated as unusable.
            Defaults to fmask_bad_bits in pc_config.yaml.
        fmask_water (Iterable[int], optional): Fmask water bit(s). Defaults to
            fmask_water in pc_config.yaml.
        strip_water (bool, optional): also drop water pixels. Defaults to True.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray]: (nbr, valid). `nbr` is float32
        with NaN where invalid; `valid` is the boolean mask (True = usable).

    Raises:
        KeyError: if `mask_fmask` is True and `data` has no "Fmask" variable.
    """
    return _normalized_difference(
        data,
        "nir",
        "swir2",
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )


def compute_nbr2(
    data: xarray.Dataset,
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """Compute NBR2 = (SWIR1 - SWIR2) / (SWIR1 + SWIR2).

    A USGS Landsat spectral index. Being SWIR-only, it responds to moisture and
    char rather than green vegetation, which helps separate burns from bare
    soil, rock and dry grass, and stays informative after regrowth starts.
    Same validity rules as compute_nbr (nodata/NaN, SWIR1 or SWIR2 <= 0, Fmask),
    so NBR2 lies in (-1, 1).

    Args:
        data (xarray.Dataset): HLS scene with "swir1", "swir2" and, when
            `mask_fmask` is True, "Fmask" variables.
        nodata, mask_fmask, bad_bits, fmask_water, strip_water: as in compute_nbr.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray]: (nbr2, valid). `nbr2` is float32
        with NaN where invalid; `valid` is the boolean mask (True = usable).

    Raises:
        KeyError: if `mask_fmask` is True and `data` has no "Fmask" variable.

    Examples:
        `scene` is an xarray.Dataset with "swir1", "swir2" and "Fmask":

        >>> nbr2, valid = compute_nbr2(scene)
    """
    return _normalized_difference(
        data,
        "swir1",
        "swir2",
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )


def compute_offset_dnbr(
    data: tuple[xarray.Dataset, xarray.Dataset],
    perimeter: shapely.Geometry | str | None = None,
    perimeter_crs: Any = "EPSG:4326",
    reference: shapely.Geometry | str | None = None,
    inner_buffer_m: float = 300,
    outer_buffer_m: float | None = None,
    min_pixels: int = 100,
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
) -> tuple[xarray.DataArray, xarray.DataArray, dict[str, Any]]:
    """Compute offset-corrected dNBR: dNBR minus the median dNBR of unburned pixels.

    The offset removes change between the two dates that is unrelated to the
    fire (phenology, sun angle, sensor differences, residual haze), as in the
    MTBS / Key & Benson (2006) approach. The unburned reference area comes from
    one of two polygons; at least one must be given:

    - `reference`: the valid pixels inside it, used as-is; `perimeter` and the
      buffers are ignored, so make sure it contains no burned pixels.
    - otherwise `perimeter`: the valid pixels outside the perimeter buffered by
      `inner_buffer_m` (and, if set, inside it buffered by `outer_buffer_m`).
      The inner buffer skips pixels right next to the perimeter, since
      perimeters are imprecise and fires often creep past them.

    Args:
        data (tuple[xarray.Dataset, xarray.Dataset]): (pre, post) HLS scenes on the
            same grid, each with "nir", "swir2" and, when `mask_fmask` is True,
            "Fmask" variables. When deriving the reference from `perimeter` they
            must be in a projected CRS in meters (e.g. UTM) so buffers are in meters.
        perimeter (shapely.Geometry | str | None, optional): fire perimeter, as a
            geometry or WKT (e.g. meta.json "perimeter_wkt"). Required unless
            `reference` is given. Defaults to None.
        perimeter_crs (optional): CRS of `perimeter` and `reference`. Defaults to
            "EPSG:4326" (lon/lat, as stored in meta.json).
        reference (shapely.Geometry | str | None, optional): your own unburned
            reference polygon, used as-is (takes precedence over `perimeter`).
            Defaults to None.
        inner_buffer_m (float, optional): distance around the perimeter excluded
            from the reference, in meters. Ignored when `reference` is given.
            Defaults to 300.
        outer_buffer_m (float | None, optional): if set, only use reference
            pixels within this distance of the perimeter, in meters. Must be
            larger than `inner_buffer_m`. Ignored when `reference` is given.
            Defaults to None (no outer limit).
        min_pixels (int, optional): minimum number of valid reference pixels;
            fewer raises ValueError, since the offset would be unreliable.
            Defaults to 100.
        nodata, mask_fmask, bad_bits, fmask_water, strip_water: as in
            compute_dnbr; reference pixels must be valid there too.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray, dict]: (dnbr_offset, valid, info).
        `dnbr_offset` is float32 with NaN where invalid; `valid` is True where both
        scenes are usable; `info` has "offset" (the subtracted median),
        "n_reference_pixels" and "reference_mask" (boolean DataArray of the
        pixels used).

    Raises:
        ValueError: if neither `perimeter` nor `reference` is given, fewer than
            `min_pixels` reference pixels remain, or the pre and post scenes are
            not on the same grid; when using `perimeter`, also if the scenes are
            not in a projected CRS or `outer_buffer_m` <= `inner_buffer_m`.

    Examples:
        `pre` and `post` are xarray.Datasets with "nir", "swir2" and "Fmask" on
        the same UTM grid; `perimeter` is the fire perimeter as a shapely
        geometry (or WKT) in lon/lat.

        Reference area derived from the fire perimeter:

        >>> dnbr, valid, info = compute_offset_dnbr((pre, post), perimeter)
        >>> info["offset"], info["n_reference_pixels"]
        (0.0209, 1517510)

        Keep the reference close to the fire (300 m - 2 km ring), e.g. to avoid a
        neighbouring burn scar or different land cover further out:

        >>> dnbr, valid, info = compute_offset_dnbr(
        ...     (pre, post), perimeter, outer_buffer_m=2000
        ... )

        Your own unburned polygon, used exactly as given:

        >>> unburned = shapely.box(-119.72, 45.18, -119.64, 45.26)  # lon/lat
        >>> dnbr, valid, info = compute_offset_dnbr((pre, post), reference=unburned)
        >>> info["offset"], info["n_reference_pixels"]
        (0.0231, 62089)

        Check which pixels set the offset:

        >>> info["reference_mask"].plot()
    """
    if perimeter is None and reference is None:  # fail before computing dNBR
        raise ValueError("give a fire `perimeter` or an unburned `reference` polygon")

    dnbr, valid = compute_dnbr(
        data,
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )

    corrected, info = _offset_correct(
        dnbr,
        valid,
        perimeter=perimeter,
        perimeter_crs=perimeter_crs,
        reference=reference,
        inner_buffer_m=inner_buffer_m,
        outer_buffer_m=outer_buffer_m,
        min_pixels=min_pixels,
    )
    return corrected, valid, info


def compute_dnbr(
    data: tuple[xarray.Dataset, xarray.Dataset],
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """Compute the differenced Normalized Burn Ratio, dNBR = NBR_pre - NBR_post.

    Positive values mean vegetation loss (burned), negative values regrowth.
    A pixel is invalid (NaN) if it is invalid in either scene (see compute_nbr),
    with one exception: water is masked from the pre-fire scene only. Fmask
    often flags fresh char and shaded burned slopes as water after a fire, so
    post-fire water flags are ignored to keep those burned pixels.
    Both scenes must be on the same grid (same CRS and x/y coordinates).

    Args:
        data (tuple[xarray.Dataset, xarray.Dataset]): (pre, post) HLS scenes, each
            with "nir", "swir2" and, when `mask_fmask` is True, "Fmask" variables.
        nodata (float, optional): reflectance / Fmask fill value. Defaults to -9999.
        mask_fmask (bool, optional): drop pixels Fmask flags as unusable in either
            scene. Defaults to True.
        bad_bits (Iterable[int], optional): Fmask bits treated as unusable.
            Defaults to fmask_bad_bits in pc_config.yaml.
        fmask_water (Iterable[int], optional): Fmask water bit(s). Defaults to
            fmask_water in pc_config.yaml.
        strip_water (bool, optional): drop pixels flagged as water in the
            pre-fire scene. Defaults to True.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray]: (dnbr, valid). `dnbr` is float32
        with NaN where invalid; `valid` is True where both scenes are usable.

    Raises:
        ValueError: if the pre and post scenes are not on the same grid.
    """

    return _pre_minus_post(
        compute_nbr,
        data,
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )


def compute_dnbr2(
    data: tuple[xarray.Dataset, xarray.Dataset],
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
    offset: bool = False,
    perimeter: shapely.Geometry | str | None = None,
    perimeter_crs: Any = "EPSG:4326",
    reference: shapely.Geometry | str | None = None,
    inner_buffer_m: float = 300,
    outer_buffer_m: float | None = None,
    min_pixels: int = 100,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """Compute the differenced NBR2, dNBR2 = NBR2_pre - NBR2_post.

    Positive values mean drying / char after the fire. Validity and water
    masking (pre-fire scene only) follow compute_dnbr; both scenes must be on
    the same grid.

    With `offset=True`, the median dNBR2 of unburned reference pixels is
    subtracted, chosen exactly as in compute_offset_dnbr() (but from pixels
    valid for NBR2). The offset and reference pixel count are stored in the
    result's attrs ("dnbr2_offset", "n_reference_pixels").

    Args:
        data (tuple[xarray.Dataset, xarray.Dataset]): (pre, post) HLS scenes, each
            with "swir1", "swir2" and, when `mask_fmask` is True, "Fmask" variables.
        nodata, mask_fmask, bad_bits, fmask_water, strip_water: as in
            compute_dnbr.
        offset (bool, optional): offset-correct dNBR2. Requires `perimeter` or
            `reference`. Defaults to False.
        perimeter, perimeter_crs, reference, inner_buffer_m, outer_buffer_m,
            min_pixels: choose the unburned reference area when `offset` is
            True; see compute_offset_dnbr(). Ignored when `offset` is False.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray]: (dnbr2, valid). `dnbr2` is
        float32 with NaN where invalid; `valid` is True where both scenes are usable.

    Raises:
        ValueError: if the pre and post scenes are not on the same grid; with
            `offset=True`, also for the cases listed in compute_offset_dnbr().

    Examples:
        `pre` and `post` are xarray.Datasets with "swir1", "swir2" and "Fmask" on
        the same UTM grid; `perimeter` is the fire perimeter (shapely or WKT,
        lon/lat).

        >>> dnbr2, valid = compute_dnbr2((pre, post))
        >>> dnbr2, valid = compute_dnbr2((pre, post), offset=True, perimeter=perimeter)
        >>> dnbr2.attrs["dnbr2_offset"]
    """
    if offset and perimeter is None and reference is None:
        raise ValueError("give a fire `perimeter` or an unburned `reference` polygon")

    dnbr2, valid = _pre_minus_post(
        compute_nbr2,
        data,
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )

    if offset:
        dnbr2, info = _offset_correct(
            dnbr2,
            valid,
            perimeter=perimeter,
            perimeter_crs=perimeter_crs,
            reference=reference,
            inner_buffer_m=inner_buffer_m,
            outer_buffer_m=outer_buffer_m,
            min_pixels=min_pixels,
        )
        dnbr2.attrs.update(
            dnbr2_offset=info["offset"], n_reference_pixels=info["n_reference_pixels"]
        )

    return dnbr2, valid


def compute_rbr(
    data: tuple[xarray.Dataset, xarray.Dataset],
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
    denom_offset: float = 1.001,
    offset: bool = False,
    perimeter: shapely.Geometry | str | None = None,
    perimeter_crs: Any = "EPSG:4326",
    reference: shapely.Geometry | str | None = None,
    inner_buffer_m: float = 300,
    outer_buffer_m: float | None = None,
    min_pixels: int = 100,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """Compute the Relativized Burn Ratio, RBR = dNBR / (NBR_pre + 1.001).

    From Parks, Dillon & Miller (2014), Remote Sensing 6. Like RdNBR it scales
    the change by the amount of pre-fire vegetation, so sparse and dense
    vegetation are comparable, but its denominator never approaches zero
    because NBR_pre > -1. Validity follows compute_dnbr (water masked from the
    pre-fire scene only). Values are unscaled; published thresholds are often
    given x1000.

    With `offset=True`, the numerator is offset-corrected dNBR (as Parks et al.
    use): RBR = (dNBR - offset) / (NBR_pre + 1.001), where the offset is the
    median dNBR of unburned reference pixels from compute_offset_dnbr(). The
    offset and reference pixel count are stored in the result's attrs
    ("dnbr_offset", "n_reference_pixels").

    Args:
        data (tuple[xarray.Dataset, xarray.Dataset]): (pre, post) HLS scenes, each
            with "nir", "swir2" and, when `mask_fmask` is True, "Fmask" variables.
        nodata, mask_fmask, bad_bits, fmask_water, strip_water: as in
            compute_dnbr.
        denom_offset (float, optional): constant added to NBR_pre in the
            denominator. Parks et al. use 1.001; it must be > 1 so the
            denominator stays positive for every NBR_pre in (-1, 1).
            Defaults to 1.001.
        offset (bool, optional): offset-correct dNBR before relativizing.
            Requires `perimeter` or `reference`. Defaults to False.
        perimeter, perimeter_crs, reference, inner_buffer_m, outer_buffer_m,
            min_pixels: choose the unburned reference area when `offset` is
            True; see compute_offset_dnbr(). Ignored when `offset` is False.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray]: (rbr, valid). `rbr` is float32
        with NaN where invalid; `valid` is True where both scenes are usable.

    Raises:
        ValueError: if `denom_offset` <= 1, or the pre and post scenes are not on
            the same grid; with `offset=True`, also for the cases listed in
            compute_offset_dnbr() (no polygon given, too few reference pixels, ...).

    Examples:
        `pre` and `post` are xarray.Datasets with "nir", "swir2" and "Fmask" on
        the same UTM grid; `perimeter` is the fire perimeter as a shapely
        geometry (or WKT) in lon/lat.

        Plain RBR from a (pre, post) pair, summarised inside the fire perimeter:

        >>> rbr, valid = compute_rbr((pre, post))
        >>> perim = _to_data_crs(perimeter, "EPSG:4326", rbr.rio.crs)
        >>> float(rbr.where(_inside(perim, rbr)).median())
        0.24

        Offset-corrected RBR (as in Parks et al. 2014), reference area derived
        from the fire perimeter; the offset used is kept in the attrs:

        >>> rbr, valid = compute_rbr((pre, post), offset=True, perimeter=perimeter)
        >>> rbr.attrs
        {'dnbr_offset': 0.0209, 'n_reference_pixels': 1517510}
    """
    if denom_offset <= 1:
        raise ValueError(
            f"denom_offset must be > 1 so NBR_pre + denom_offset stays positive; got {denom_offset}"
        )

    mask_kwargs = dict(
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )

    info = None
    if offset:
        dnbr, valid_dnbr, info = compute_offset_dnbr(
            data,
            perimeter=perimeter,
            perimeter_crs=perimeter_crs,
            reference=reference,
            inner_buffer_m=inner_buffer_m,
            outer_buffer_m=outer_buffer_m,
            min_pixels=min_pixels,
            **mask_kwargs,
        )
    else:
        dnbr, valid_dnbr = compute_dnbr(data, **mask_kwargs)

    nbr_pre, valid_pre = compute_nbr(data[0], **mask_kwargs)

    rbr = dnbr / (nbr_pre + denom_offset)

    if info is not None:
        rbr.attrs.update(
            dnbr_offset=info["offset"], n_reference_pixels=info["n_reference_pixels"]
        )

    return rbr, valid_dnbr & valid_pre


def compute_rdnbr(
    data: tuple[xarray.Dataset, xarray.Dataset],
    nodata: float = -9999,
    mask_fmask: bool = True,
    bad_bits: Iterable[int] = FMASK_BAD_BITS,
    fmask_water: Iterable[int] = FMASK_WATER,
    strip_water: bool = True,
    min_abs_nbr_pre: float = 0.001,
    offset: bool = False,
    perimeter: shapely.Geometry | str | None = None,
    perimeter_crs: Any = "EPSG:4326",
    reference: shapely.Geometry | str | None = None,
    inner_buffer_m: float = 300,
    outer_buffer_m: float | None = None,
    min_pixels: int = 100,
) -> tuple[xarray.DataArray, xarray.DataArray]:
    """Compute the Relative dNBR, RdNBR = dNBR / sqrt(|NBR_pre|).

    From Miller & Thode (2007), Remote Sensing of Environment 109. Scales the
    change by the amount of pre-fire vegetation so severity is comparable
    across sparse and dense vegetation; MTBS distributes it alongside dNBR.
    The denominator approaches zero where pre-fire NBR is near 0 (sparse
    vegetation, bare ground), so |NBR_pre| is floored at `min_abs_nbr_pre`.
    Validity follows compute_dnbr (water masked from the pre-fire scene only).

    Values are unscaled. Miller & Thode work with NBR and dNBR x1000, i.e.
    dNBR*1000 / sqrt(|NBR_pre|); multiply this result by 1000 before applying
    their (or MTBS) RdNBR thresholds.

    With `offset=True`, the numerator is offset-corrected dNBR:
    RdNBR = (dNBR - offset) / sqrt(|NBR_pre|), offset from compute_offset_dnbr().
    The offset and reference pixel count are stored in the result's attrs
    ("dnbr_offset", "n_reference_pixels").

    Args:
        data (tuple[xarray.Dataset, xarray.Dataset]): (pre, post) HLS scenes, each
            with "nir", "swir2" and, when `mask_fmask` is True, "Fmask" variables.
        nodata, mask_fmask, bad_bits, fmask_water, strip_water: as in
            compute_dnbr.
        min_abs_nbr_pre (float, optional): floor for |NBR_pre| in the
            denominator, avoiding division by ~0. Must be > 0. Defaults to 0.001.
        offset (bool, optional): offset-correct dNBR before relativizing.
            Requires `perimeter` or `reference`. Defaults to False.
        perimeter, perimeter_crs, reference, inner_buffer_m, outer_buffer_m,
            min_pixels: choose the unburned reference area when `offset` is
            True; see compute_offset_dnbr(). Ignored when `offset` is False.

    Returns:
        tuple[xarray.DataArray, xarray.DataArray]: (rdnbr, valid). `rdnbr` is
        float32 with NaN where invalid; `valid` is True where both scenes are usable.

    Raises:
        ValueError: if `min_abs_nbr_pre` <= 0, or the pre and post scenes are not
            on the same grid; with `offset=True`, also for the cases listed in
            compute_offset_dnbr().

    Examples:
        `pre` and `post` are xarray.Datasets with "nir", "swir2" and "Fmask" on
        the same UTM grid; `perimeter` is the fire perimeter (shapely or WKT,
        lon/lat).

        >>> rdnbr, valid = compute_rdnbr((pre, post))
        >>> rdnbr, valid = compute_rdnbr((pre, post), offset=True, perimeter=perimeter)
        >>> rdnbr_x1000 = rdnbr * 1000  # Miller & Thode / MTBS scale
    """
    if min_abs_nbr_pre <= 0:
        raise ValueError(f"min_abs_nbr_pre must be > 0; got {min_abs_nbr_pre}")

    mask_kwargs = dict(
        nodata=nodata,
        mask_fmask=mask_fmask,
        bad_bits=bad_bits,
        fmask_water=fmask_water,
        strip_water=strip_water,
    )

    info = None
    if offset:
        dnbr, valid, info = compute_offset_dnbr(
            data,
            perimeter=perimeter,
            perimeter_crs=perimeter_crs,
            reference=reference,
            inner_buffer_m=inner_buffer_m,
            outer_buffer_m=outer_buffer_m,
            min_pixels=min_pixels,
            **mask_kwargs,
        )
    else:
        dnbr, valid = compute_dnbr(data, **mask_kwargs)

    nbr_pre, _ = compute_nbr(data[0], **mask_kwargs)

    # xarray clip handles NaN (invalid pixels) without numpy RuntimeWarnings
    denom = abs(nbr_pre).clip(min=min_abs_nbr_pre) ** 0.5
    rdnbr = (dnbr / denom).where(valid, np.nan)

    if info is not None:
        rdnbr.attrs.update(
            dnbr_offset=info["offset"], n_reference_pixels=info["n_reference_pixels"]
        )

    return rdnbr, valid
