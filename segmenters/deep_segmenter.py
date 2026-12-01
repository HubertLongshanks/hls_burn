import json
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import segmentation_models_pytorch as smp
import torch
import xarray
from huggingface_hub import hf_hub_download

from hls_burn.data.fire_data import HLSFireData
from hls_burn.segmenters.segmenter import Segmenter
from hls_burn.utils.geom_utils import classify_raster, vectorize_raster
from hls_burn.utils.nbr_utils import compute_dnbr
from hls_burn.utils.pc_utils import CONFIG

MODEL_TYPES: TypeAlias = Literal["UNET", "PRITHVI"]
UNET_REPO: str = CONFIG["deep_segmenter"]["unet_repo"]


def _load_unet() -> tuple[torch.nn.Module, dict]:
    """(model, preprocessing) from the UNET model repo on Hugging Face.
    Files are cached locally after the first download."""

    model = smp.from_pretrained(UNET_REPO)

    prep_path = hf_hub_download(UNET_REPO, "preprocessing.json")

    return model, json.loads(Path(prep_path).read_text())


def _taper(size: int) -> np.ndarray:
    """2D weight that is 1 in the middle of a tile and falls towards its edges, so
    overlapping tiles blend without seams (U-Net edges see less context)."""

    ramp = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1) / (size / 4)

    w = np.clip(ramp, 0.05, 1.0).astype(np.float32)

    return np.outer(w, w)


def _starts(n: int, tile: int, stride: int) -> list[int]:
    """Tile start offsets covering 0..n, the last one flush with the end."""
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile, stride))
    return starts + [n - tile]


def _native_bf16(device: torch.device) -> bool:
    """True for a CUDA GPU with hardware bf16 (compute capability 8.0+, e.g. A100, RTX
    30xx/40xx/Ada/Blackwell). Emulated bf16 on older GPUs is slower than float32."""
    if device.type != "cuda":
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older PyTorch without the argument
        return torch.cuda.get_device_capability(device)[0] >= 8


class DeepSegmenter(Segmenter):
    """Burn scar segmentation with a deep learning model on a fire's pre/post HLS scenes.

    UNET: the U-Net trained on ~6,000 pre/post pairs of WFIGS fires over 250 acres at
    varying time steps, with targets = inside the perimeter AND dNBR > 0. It is loaded
    from Hugging Face (`deep_segmenter.unet_repo` in pc_config.yaml, by default
    hughbertlongshanks/unet-burn-hls; downloaded once, then cached). Input is 12 channels
    (pre blue, green, red, nir, swir1, swir2, then the same for post), prepared as the
    repo's preprocessing.json says: reflectance clipped to 0-1, standardized with the
    Prithvi-EO-1.0 HLS mean/std (shared by pre and post), nodata -> 0.

    segment() calls a pixel burned when P(burned) >= `cutoff` (after a 3x3 median and a
    sieve, see classify_raster). Pixels without a valid dNBR (nodata, cloud, shadow or
    snow in either scene, or water in the pre-fire scene) are NODATA.
    The raw probabilities of the last call are kept in `probability`.

    Args:
        model_type ("UNET" | "PRITHVI", optional): only "UNET" is implemented at this time.
        device (str | None, optional): torch device; defaults to CUDA if available.
        cutoff (float | None, optional): P(burned) threshold for segment(); defaults to
            the repo's (0.5).
        tile (int | None, optional): inference window size in pixels; defaults to the
            training tile size (512).
        overlap (int, optional): pixels shared by neighbouring windows; < `tile`.
        batch_size (int, optional): windows per forward pass.

    Example:
        >>> seg = DeepSegmenter("UNET")  # hughbertlongshanks/unet-burn-hls
        >>> fire = HLSFireData()
        >>> fire.load_scenes("pre_1.tif", "post_1.tif")
        >>> seg.segment(fire)
        >>> seg.plot_segmentation(fire)
        >>> polys = seg.polygonize()
    """

    def __init__(
        self,
        model_type: MODEL_TYPES = "UNET",
        device: str | None = None,
        cutoff: float | None = None,
        tile: int | None = None,
        overlap: int = 128,
        batch_size: int = 8,
    ):
        super().__init__()
        if model_type == "PRITHVI":
            raise NotImplementedError("haven't added Prithvi support yet")
        if model_type != "UNET":
            raise ValueError(f"invalid model type passed: {model_type}.")

        self.repo = UNET_REPO

        self.model, self.preprocessing = _load_unet()

        prep = self.preprocessing

        cutoff = prep["cutoff"] if cutoff is None else cutoff

        tile = prep["tile_size"] if tile is None else tile

        if not 0 <= overlap < tile:
            raise ValueError("overlap must be in [0, tile)")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        # bf16 autocast only where the hardware supports it natively (Ampere+ CUDA GPUs);
        # everything else (older GPUs, CPU, MPS) runs in float32
        self.amp_dtype: torch.dtype | None = (
            torch.bfloat16 if _native_bf16(self.device) else None
        )
        self.cutoff, self.tile, self.overlap = cutoff, tile, overlap

        self.batch_size = batch_size

        self.probability: xarray.DataArray | None = None

        self.bands: list[str] = list(prep["bands"])

        self.mean = np.asarray(prep["mean"], np.float32)[:, None, None]

        self.std = np.asarray(prep["std"], np.float32)[:, None, None]

        self.val_iou: float | None = prep.get("val_iou")

        if len(self.mean) != 2 * len(self.bands):
            raise ValueError(
                f"{self.repo}: preprocessing.json needs one mean/std per channel"
            )

        self.model.to(self.device).eval()

    # ----------------------------------------------------------------- inputs
    def _inputs(self, fire: HLSFireData) -> np.ndarray:
        """(12, H, W) float32 model input, prepared as preprocessing.json says:
        reflectance = raw * scale clipped to [lo, hi], (r - mean) / std, nodata -> fill.
        """
        if fire.pre is None or fire.post is None:
            raise RuntimeError(
                "fire has no pre/post scenes; load or download them first"
            )

        p = self.preprocessing
        raw = np.stack(
            [s[b].values for s in (fire.pre, fire.post) for b in self.bands]
        ).astype(np.float32)

        nodata = (raw == p["nodata"]) | np.isnan(raw)

        r = np.clip(raw * p["reflectance_scale"], *p["clip"])

        x = (r - self.mean) / self.std

        return np.where(nodata, p["nodata_fill"], x).astype(np.float32)

    # -------------------------------------------------------------- inference
    @torch.inference_mode()
    def predict_proba(self, fire: HLSFireData) -> np.ndarray:
        """P(burned) for every pixel of the scene (H, W), via blended sliding windows."""

        x = self._inputs(fire)

        _, h, w = x.shape

        t = self.tile

        ph, pw = max(t - h, 0), max(t - w, 0)  # small scenes: pad around, as nodata

        x = np.pad(x, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)))

        H, W = x.shape[1:]

        stride = t - self.overlap

        windows = [(r, c) for r in _starts(H, t, stride) for c in _starts(W, t, stride)]

        weight = _taper(t)

        prob_sum = np.zeros((H, W), np.float32)

        weight_sum = np.zeros((H, W), np.float32)

        for i in range(0, len(windows), self.batch_size):

            batch = windows[i : i + self.batch_size]

            xb = torch.from_numpy(
                np.stack([x[:, r : r + t, c : c + t] for r, c in batch])
            )

            with torch.autocast(
                self.device.type,
                dtype=self.amp_dtype or torch.float32,
                enabled=self.amp_dtype is not None,
            ):
                logits = self.model(xb.to(self.device))

            probs = torch.sigmoid(logits[:, 0].float()).cpu().numpy()

            for (r, c), p in zip(batch, probs):

                prob_sum[r : r + t, c : c + t] += p * weight

                weight_sum[r : r + t, c : c + t] += weight

        prob = prob_sum / weight_sum

        return prob[ph // 2 : ph // 2 + h, pw // 2 : pw // 2 + w]

    def segment(
        self, fire: HLSFireData, flood_fill: bool = False, **kwargs
    ) -> xarray.DataArray:
        """Burned (1) / unburned (0) / NODATA (255) on the scene grid.

        Also stores the masked probabilities in `probability`. kwargs go to
        classify_raster (median_kernel_size, min_sieve_pixel_size, ...).
        """

        prob = self.predict_proba(fire)

        _, valid = compute_dnbr((fire.pre, fire.post))  # same validity as training

        valid = valid.values & np.isfinite(prob)

        like = fire.post[self.bands[0]]

        self.probability = xarray.DataArray(
            np.where(valid, prob, np.nan).astype(np.float32),
            coords=like.coords,
            dims=like.dims,
            name="p_burned",
        )

        classes = classify_raster(
            raster=self.probability.values,
            valid_mask=valid,
            bins=np.array([self.cutoff], "float32"),
            flood_fill=flood_fill,
            **kwargs,
        )

        return self._wrap(classes, like)

    # ----------------------------------------------------------------- output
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
            mask=seg == 1,  # NODATA and unburned excluded
            crs=self.segmentation.rio.crs,
            transform=self.segmentation.rio.transform(),
            **kwargs,
        )

        return self.polygons

    def class_styles(self) -> dict[int, tuple[str, str]]:
        """Unburned (0) / burned (1) names and colors."""
        return {0: ("Unburned", "#0ae042"), 1: ("Burned", "#d7301f")}
