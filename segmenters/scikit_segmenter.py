from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray
from scipy.ndimage import uniform_filter

from hls_burn.data.fire_data import HLSFireData
from hls_burn.segmenters.segmenter import NODATA, Segmenter
from hls_burn.utils.pc_utils import CONFIG
from hls_burn.utils.geom_utils import vectorize_raster, classify_raster

# default model inputs: `default_features` in utils/pc_config.yaml
DEFAULT_FEATURES: tuple[str, ...] = tuple(CONFIG["default_features"])
# bundled default model; `default_dec_tree.path` in pc_config.yaml is relative to this
# folder (hls_burn/segmenters), so it is found wherever the package is installed or run from
DEFAULT_TREE_PATH: Path = (
    Path(__file__).resolve().parent / CONFIG["default_dec_tree"]["path"]
)


class SklearnSegmenter(Segmenter):
    """Per-pixel classifier on stacked HLSFireData features (any sklearn-style model).
    Works on computed features (dnbr , nbr , ndbr) in a pixelwise manner (default decision tree pretrained),
    These kinds of models are usually outperformed in this instance by DeepLearningSegmenter, I would reccomend starting there.

    Each pixel's inputs are the `features` plus, by default, its neighbourhood:
    for every name in `context` and size in `windows`, the mean of that feature
    over a window x window square around the pixel (e.g. "dnbr_mean5"), counting
    only valid neighbours. Windows are in pixels (5 = 150 m at 30 m). Pass
    context=() for per-pixel features only.

    Training pixels are the valid pixels of each fire, labelled 1 inside the
    perimeter and 0 outside (fire.label_mask()). Pixels within `ignore_band_m`
    of the perimeter edge are left out of training.

    segment() calls a pixel burned when the model's P(burned) >= `cutoff`
    (after a 3x3 median and a sieve, see classify_raster). Raise it for tighter
    outlines with fewer filled-in unburned islands, lower it to catch more
    faint burn. The default 0.7 was tuned on 150 U.S. fires from roughly the
    past decade.

    Args:
        model: unfitted classifier with fit() and predict_proba(). If not set is the defualt trained model.
        features (Sequence[str], optional): HLSFireData index names, e.g.
            "dnbr", "nbr_post". Defaults to `default_features` in
            utils/pc_config.yaml.
        context (Sequence[str], optional): features to add neighbourhood
            means for; each must also be in `features`.
        windows (Sequence[int], optional): neighbourhood sizes in pixels.
        ignore_band_m (float, optional): width of the excluded band on each
            side of the perimeter, in meters. 0 keeps every pixel.
        max_pixels_per_fire (int | None, optional): random training sample
            per fire, so large fires don't dominate. None uses every pixel.
        random_state (int, optional): seed for that sampling.
        cutoff (float, optional): P(burned) threshold for segment().

    Example:
        >>> from sklearn.ensemble import HistGradientBoostingClassifier
        >>> seg = SklearnSegmenter(HistGradientBoostingClassifier())
        >>> seg.fit(train_fires)  # list of HLSFireData with scenes + perimeter
        >>> burned = seg.segment(test_fire)
    """

    def __init__(
        self,
        model: Any | None = None,
        features: Sequence[str] = DEFAULT_FEATURES,
        context: Sequence[str] = ("dnbr", "nbr_post"),
        windows: Sequence[int] = (5, 9),
        ignore_band_m: float = 60.0,
        max_pixels_per_fire: int | None = 50_000,
        random_state: int = 0,
        cutoff: float = 0.7,
    ):
        self.features = tuple(features)

        self.context = tuple(context)

        self.windows = tuple(windows)

        if model is None:
            from xgboost import XGBClassifier

            model = XGBClassifier()

            model.load_model(DEFAULT_TREE_PATH)

        self.model = model  # after loading the default, so it is never None

        missing = [c for c in self.context if c not in self.features]

        if missing:
            raise ValueError(f"context features {missing} must also be in `features`")

        self.ignore_band_m = ignore_band_m

        self.max_pixels_per_fire = max_pixels_per_fire

        self.random_state = random_state

        self.cutoff = cutoff

    # -- hooks for subclasses
    def _features(self, fire: HLSFireData) -> xarray.Dataset:
        """One variable per feature name, from fire.calc_<name>() with defaults,
        then the neighbourhood means of the `context` features.

        "nbr_pre" / "nbr2_post" call calc_nbr / calc_nbr2 with that window.
        """
        out = {}
        for name in self.features:

            stem, _, window = name.rpartition("_")

            if stem in ("nbr", "nbr2") and window in ("pre", "post"):

                da = getattr(fire, f"calc_{stem}")(window)

            else:
                da = getattr(fire, f"calc_{name}")()

            # drop per-scene scalar coords (e.g. time) so pre and post results stack
            out[name] = da.drop_vars(
                [c for c in da.coords if c not in da.dims and c != "spatial_ref"]
            )

        for name in self.context:
            v = out[name].values
            ok = ~np.isnan(v)
            filled = np.where(ok, v, 0).astype("float32")

            for w in self.windows:
                # mean over valid neighbours only, so cloud / water holes don't smear
                total = uniform_filter(filled, size=w, mode="constant")
                count = uniform_filter(ok.astype("float32"), size=w, mode="constant")
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean = np.where(count > 0, total / count, np.nan)
                out[f"{name}_mean{w}"] = out[name].copy(data=mean.astype("float32"))

        return xarray.Dataset(out)

    def _labels(self, fire: HLSFireData) -> tuple[np.ndarray, np.ndarray]:
        """(labels, usable) arrays; `usable` drops the uncertain edge band."""

        inside = fire.label_mask().values

        usable = np.ones_like(inside)

        if self.ignore_band_m:

            outer = fire.label_mask(self.ignore_band_m).values
            inner = fire.label_mask(-self.ignore_band_m).values
            usable = ~(outer & ~inner)

        return inside.astype(np.uint8), usable

    @staticmethod
    def _matrix(ds: xarray.Dataset) -> tuple[np.ndarray, np.ndarray]:
        """(n_pixels, n_features) matrix and the valid-pixel mask (no NaN in any feature)."""

        X = np.stack([ds[v].values for v in ds.data_vars], -1)

        valid = ~np.isnan(X).any(-1)

        return X, valid

    # -- Segmenter API
    def fit(self, fires: Iterable[HLSFireData]) -> "SklearnSegmenter":
        """Fit the model on usable pixels of fires with scenes and a perimeter."""

        rng = np.random.default_rng(self.random_state)

        Xs, ys = [], []

        for fire in fires:

            X, valid = self._matrix(self._features(fire))

            y, usable = self._labels(fire)

            idx = np.flatnonzero(valid & usable)

            if self.max_pixels_per_fire and idx.size > self.max_pixels_per_fire:
                idx = rng.choice(idx, self.max_pixels_per_fire, replace=False)

            Xs.append(X.reshape(-1, X.shape[-1])[idx])

            ys.append(y.ravel()[idx])

        if not Xs:
            raise ValueError("no fires given to fit")

        self.model.fit(np.concatenate(Xs), np.concatenate(ys))

        return self

    def segment(
        self, fire: HLSFireData, flood_fill: bool = False, **kwargs
    ) -> xarray.DataArray:
        """Burned (1) / unburned (0) / NODATA (255) on the scene grid.

        NODATA where any feature is missing. kwargs go to classify_raster
        (median_kernel_size, min_sieve_pixel_size, ...).
        """

        ds = self._features(fire)

        X, valid = self._matrix(ds)

        # P(burned), NaN where any feature is missing
        prob = np.full(valid.shape, np.nan, dtype="float32")

        if valid.any():
            prob[valid] = self.model.predict_proba(X[valid])[:, 1]

        classes = classify_raster(
            raster=prob,
            valid_mask=valid,
            bins=np.array([self.cutoff], "float32"),
            flood_fill=flood_fill,
            **kwargs,
        )

        return self._wrap(classes, ds[self.features[0]])

    def polygonize(self, **kwargs):
        """Polygons of the burned pixels of the last segmentation, one row per patch.

        Args:
            **kwargs: passed to vectorize_raster (min_poly_size,
                simplify_tolerance, ...).
        """
        assert (self.segmentation is not None) and (
            isinstance(self.segmentation, xarray.DataArray)
        ), "self.segmentation is undefined or not expected instance. You have to segment first to polygonize."

        seg = self.segmentation.values

        self.polygons = vectorize_raster(
            raster=seg,
            mask=np.isin(seg, [1]),  # NODATA and unburned classes excluded
            crs=self.segmentation.rio.crs,
            transform=self.segmentation.rio.transform(),
            **kwargs,
        )

        return self.polygons

    def class_styles(self) -> dict[int, tuple[str, str]]:
        """Unburned (0) / burned (1) names and colors."""

        return {0: ("Unburned", "#0ae042"), 1: ("Burned", "#d7301f")}
