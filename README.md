# hls-burn

![false colour mapping in notebooks](false_colour.png)

![burn segmentation in notebooks](segment.png)

Map burn scars from a pre-fire and a post-fire scene of NASA's Harmonized Landsat
Sentinel-2 (HLS, 30 m). Scenes are searched and read from Microsoft Planetary Computer and we only pick the clearest ones in a given date range for your AOI,
so all you need is an area and the fire's dates.

This library is intended to be a full-cycle solution for moderately technical staff.
we support the full workflow from getting the best imagery available to segmentation and editing of the burn scar.
Because the library is built to work off of bi-temporal image pairs and automatically ignores
water, snow, ice and other such occlusions. We can offer performance that typically exceeds single image methods without adding significant user complexity.
You can go from AOI to vector boundary in under a minute.

There are three segmenters, and they all work the same way: `segment()` gives a class
raster, `polygonize()` gives a GeoDataFrame. You can also export results as raster masks.

| segmenter | method | classes |
|---|---|---|
| `ThresholdSegmenter` | thresholds on a burn index (dNBR by default) | USGS-style severity, or your own bins |
| `SklearnSegmenter` | bundled XGBoost model on burn indices, trained on ~1,000 US fires | burned / unburned |
| `DeepSegmenter` | 24M-param [U-Net](https://huggingface.co/hughbertlongshanks/unet-burn-hls), trained on ~6,000 US pre/post pairs | burned / unburned |

## Install

```bash
pip install hls-burn              # threshold + XGBoost
pip install "hls-burn[deep]"      # + U-Net (PyTorch)
pip install "hls-burn[map]"       # + polygon editor for notebooks
pip install "hls-burn[all]"
```

Python 3.11+.

## Usage

The steps below follow `examples.ipynb`, which maps a February 2026 fire near Lake
Okeechobee. If you're curious, follow along with that notebook as a guide for the library. 

### Get scenes

```python
import shapely
from hls_burn.data.fire_data import HLSFireData

fire = HLSFireData()
fire.get_clearest_hls_scenes_pre_post(
    search_area=shapely.Point(-80.88, 27.11).buffer(0.1),  # lon/lat; a shapely geom or WKT
    start_date="2026-02-12",
    end_date="2026-02-15",
    pre_offset_days=30,   # search this far before start_date for a clear scene
    post_offset_days=30,  # and this far after end_date
)
fire.show_scenes()                               # true colour
fire.show_scenes(bands=("swir2", "nir", "red"))  # false colour: burns show up red
```

If either scene is mostly cloud, shadow or snow you get a warning.

### Burn index

```python
fire.calc_dnbr()
fire.plot_computed_index(vmin=0, vmax=0.5)
```

There are other indices too. Some of them need a perimeter or an unburned reference
area.

### Threshold segmentation

```python
from hls_burn.segmenters.classical_segmenter import ThresholdSegmenter

seg = ThresholdSegmenter(index="dnbr")  # default bins: 6 USGS-style severity classes
seg.segment(fire)
seg.plot_segmentation()

seg.bins = (0.1,)                       # binary: dNBR > 0.1 is burned
seg.segment(fire)
seg.export_raster("mask.tif", crs=5070)
```

You'll usually have to tune the thresholds for each fire. The pretrained models don't
need that.

### Pretrained models

```python
from hls_burn.segmenters.scikit_segmenter import SklearnSegmenter
from hls_burn.segmenters.deep_segmenter import DeepSegmenter   # needs [deep]

xgb = SklearnSegmenter()          # bundled model; or pass your own scikit-learn estimator
xgb.segment(fire)

unet = DeepSegmenter(cutoff=0.6)  # probability threshold
unet.segment(fire)
unet.plot_segmentation()
```

Unusable pixels (cloud, nodata) come back as 255.

### Polygons

```python
gdf = unet.polygonize()                 # one row per connected patch
gdf.explore(tiles="Esri.WorldImagery")  # it's a plain GeoDataFrame
unet.export_polygons("burned.fgb", crs=5070)
```

The polygons are also stored on the segmenter, and every call replaces them.

### Edit polygons in a notebook (`[map]`)

```python
unet.edit_polygons(fire=fire, window="post")                  # false colour by default
unet.edit_polygons(fire=fire, bands=("red", "green", "blue"))
```

This opens a map with the scene under the polygons. You can move vertices, reshape
polygons or delete them, then call `export_polygons()` when you're done.

## Model Performance 
The library currently ships with access to two pretrained models as shown above.

The XGBoost model performs better than untuned thresholding in 
most cases and has an IOU of ~70%. It tends to fail in scenes where having a lot of context would be beneficial.
e.g. fields. Its reliance on computed features (dnbr, rbr, etc...) 
also limit it. A good model, and cheap to run.

The UNET was trained on multi temporal image pairs.
(3 best pairs within ~90-120 days pre/post and all their valid permutations)
It tends to perform very well and was measured with a 88% IOU
on held out fires. it was only trained on fires greater than 100 acres. Note that fires commonly occur in similar areas over the years - this means it's quite a pain to separate a split geographically. On a smaller fully disjoint set where we evaluate on the whole scene (very wide AOI) we got closer to 80% IOU. So the model does very well on tighter AOIs but you may find some degradation on very wide AOIs - this is mostly landcover change (tillage, forest removal). 

Both models used refined WFIGS perimeters. by taking a rough final perimeter and 
refining it using dnbr we can more readily isolate the positive burn signal and reduce unburned island noise inherent in field perimeters.

## License

MIT
