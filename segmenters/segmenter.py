import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
import geopandas as gp

import numpy as np
import xarray

from hls_burn.data.fire_data import HLSFireData

from pathlib import Path

import rioxarray  # noqa: F401  (registers .rio)
from rasterio.enums import Resampling

from pyproj import CRS

NODATA = 255  # class code for invalid pixels in every segment() output


class Segmenter(ABC):
    """Base class for burn segmenters.

    Subclasses implement segment() and polygonize(). segment() stores its
    result in `segmentation` and polygonize() stores its result in `polygons`,
    which the geometry, export and plotting helpers here read.
    """

    segmentation: xarray.DataArray | None = None  # last segment() result
    polygons: gp.GeoDataFrame | None = None  # last polygonize() result

    @abstractmethod
    def segment(self, fire: HLSFireData) -> xarray.DataArray:
        """uint8 class codes on the scene grid, NODATA where invalid; also
        stored in `segmentation`."""

    @abstractmethod
    def polygonize(self) -> gp.GeoDataFrame:
        """Polygons of the last segment() result; also stored in `polygons`."""

    def export_raster(self, path: Path | str, crs: None | CRS | int = None) -> None:
        """Write `segmentation` to a single-band uint8 GeoTIFF (NODATA marked as
        nodata), reprojected to `crs` if given. Reprojection uses nearest
        neighbour so class codes are never blended."""

        assert (self.segmentation is not None) and (
            isinstance(self.segmentation, xarray.DataArray)
        ), "no segmentation currently stored/unexpected type, run segment() first."

        tmp = self.segmentation.rio.write_nodata(NODATA)

        if crs is not None:
            if tmp.rio.crs is None:
                raise ValueError("segmentation has no CRS, so it can't be reprojected")

            tmp = tmp.rio.reproject(crs, resampling=Resampling.nearest, nodata=NODATA)

        tmp.rio.to_raster(path, driver="GTiff", dtype="uint8", compress="deflate")

        return

    def get_boundaries(self):
        """Boundary lines of the union of `polygons` (shapely geometry)."""

        assert (self.polygons is not None) and (
            isinstance(self.polygons, gp.GeoDataFrame)
        ), "no polygons currently stored/unexpected type, run polygonize() on your segmentation first."

        return self.polygons.union_all().boundary

    def get_convex_hull(self):
        """Convex hull of the union of `polygons` (shapely geometry).

        Outlines the total affected area as one polygon, at the expense of
        detail (unburned gaps and concave edges are filled in).
        """

        assert (self.polygons is not None) and (
            isinstance(self.polygons, gp.GeoDataFrame)
        ), "no polygons currently stored/unexpected type, run polygonize() on your segmentation first."

        return self.polygons.union_all().convex_hull

    def export_polygons(self, path: Path | str, crs: None | CRS | int = None) -> None:
        """Write `polygons` to a vector file (.shp, .fgb, .geojson, ...; format
        from the extension), reprojected to `crs` if given."""

        assert (self.polygons is not None) and (
            isinstance(self.polygons, gp.GeoDataFrame)
        ), "no polygons currently stored/unexpected type, run polygonize() on your segmentation first."

        tmp = self.polygons

        if crs is not None:
            tmp = self.polygons.to_crs(crs)

        tmp.to_file(filename=path)

        return

    # ------------------------------------------------------- analyst editing
    def _editable_polygons(self, simplify_m: float | None) -> gp.GeoDataFrame:
        """`polygons` as single-part lon/lat polygons for the map editors; remembers
        the original CRS so edits are converted back to it."""
        assert (self.polygons is not None) and (
            isinstance(self.polygons, gp.GeoDataFrame)
        ), "no polygons currently stored/unexpected type, run polygonize() on your segmentation first."

        self._edit_crs = self.polygons.crs
        gdf = self.polygons.explode(index_parts=False).reset_index(drop=True)
        gdf = gdf[gdf.geom_type == "Polygon"]
        if simplify_m:
            gdf = gdf.set_geometry(gdf.simplify(simplify_m, preserve_topology=True))
        return gdf.to_crs(4326)

    def _polygons_from_geojson(self, gdf: gp.GeoDataFrame) -> gp.GeoDataFrame:
        """Edited lon/lat polygons -> `polygons`: repaired, single-part, `class` kept
        (1 for newly drawn shapes), in the CRS the polygons had before editing."""
        if gdf.crs is None:
            gdf = gdf.set_crs(4326)  # GeoJSON from the browser is lon/lat
        gdf = gdf.drop(columns=["style", "type"], errors="ignore")  # map styling
        gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        gdf["geometry"] = gdf.geometry.make_valid()
        gdf = gdf.explode(index_parts=False)
        gdf = gdf[gdf.geom_type == "Polygon"]
        if "class" not in gdf:
            gdf["class"] = 1
        gdf["class"] = gdf["class"].fillna(1).astype(int)
        crs = getattr(self, "_edit_crs", None) or (
            self.segmentation.rio.crs if self.segmentation is not None else None
        )
        if crs is not None:
            gdf = gdf.to_crs(crs)
        self.polygons = gdf.reset_index(drop=True)
        return self.polygons

    @staticmethod
    def _scene_overlay(
        fire: HLSFireData,
        window: str,
        bands: tuple[str, str, str],
        stretch: tuple[float, float],
        opacity: float,
    ):
        """An HLS scene as an RGB ipyleaflet ImageOverlay: per-band percentile stretch,
        reprojected to Web Mercator (the map's projection) so it lines up with the
        basemap, nodata transparent."""
        import base64
        import io

        import ipyleaflet
        from PIL import Image
        from pyproj import Transformer

        if window not in ("pre", "post"):
            raise ValueError("window must be 'pre' or 'post'")
        ds = getattr(fire, window)
        if ds is None:
            raise RuntimeError(f"fire has no {window} scene; load or download it first")
        missing = [b for b in bands if b not in ds.data_vars or b == "Fmask"]
        if len(bands) != 3 or missing:
            options = [b for b in ds.data_vars if b != "Fmask"]
            raise ValueError(f"bands must be 3 of {options}; got {bands}")

        rgb = ds[list(bands)].to_array("band").astype("float32")
        nodata = [ds[b].attrs.get("nodata", -9999) for b in bands]
        valid = np.stack([(rgb[i] != nd).values for i, nd in enumerate(nodata)])
        rgb = rgb.where(valid.all(0)).rio.write_nodata(np.nan)
        rgb = rgb.rio.reproject(
            "EPSG:3857", nodata=np.nan
        )  # nearest: keeps pixels crisp

        values = rgb.values
        ok = np.isfinite(values).all(0)
        out = np.zeros((*ok.shape, 4), np.uint8)
        for i in range(3):
            lo, hi = np.nanpercentile(values[i][ok], stretch) if ok.any() else (0, 1)
            scaled = (values[i] - lo) / max(hi - lo, 1e-9)
            out[..., i] = (np.clip(np.nan_to_num(scaled), 0, 1) * 255).astype(np.uint8)
        out[..., 3] = ok * 255

        buf = io.BytesIO()
        Image.fromarray(out, "RGBA").save(buf, format="PNG", optimize=True)
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        left, bottom, right, top = rgb.rio.bounds()
        to_ll = Transformer.from_crs(3857, 4326, always_xy=True)
        (west, east), (south, north) = to_ll.transform([left, right], [bottom, top])
        date = str(ds.time.values)[:10] if "time" in ds.coords else ""
        return ipyleaflet.ImageOverlay(
            url=url,
            bounds=((south, west), (north, east)),
            opacity=opacity,
            name=f"{window} {date} ({'/'.join(bands)})".replace("  ", " "),
        )

    def edit_polygons(
        self,
        fire: HLSFireData | None = None,
        window: str = "post",
        bands: tuple[str, str, str] = ("swir2", "nir", "red"),
        opacity: float = 0.9,
        stretch: tuple[float, float] = (2, 98),
        basemap: str = "Esri.WorldImagery",
        simplify_m: float | None = 15.0,
        color: str = "#00e5ff",
        height: str = "600px",
    ):
        """Live map editor in the notebook (an ipyleaflet Map; display it as a cell's
        output). Every edit updates `polygons` immediately, in its original CRS, so
        get_boundaries(), export_polygons(), etc. use the edited version.

        Toolbar (Leaflet-Geoman): edit layers (drag vertices, drag an edge midpoint
        to add a vertex, right-click a vertex to delete it), drag whole polygons,
        cut holes/pieces, remove polygons, and draw new polygons (class 1).

        Pass the `fire` (HLSFireData) to show its `window` scene ("pre" or "post")
        between the basemap and the polygons. `bands` picks the red/green/blue
        channels: the default swir2/nir/red false colour shows burn scars dark
        red-magenta and healthy vegetation green; ("red", "green", "blue") is true
        colour. Each band is stretched between its `stretch` percentiles. A layer
        switcher (top right) toggles the scene; the slider sets its opacity.

        `basemap` is an xyzservices name (e.g. "Esri.WorldImagery",
        "OpenStreetMap.Mapnik"). `simplify_m` (meters, in the polygons' CRS) removes
        pixel-staircase vertices so large fires stay responsive (15 = half an HLS
        pixel; None keeps every vertex). Multi-part polygons are split into parts.
        """
        import ipyleaflet
        from ipywidgets import FloatSlider, Layout, jslink
        from xyzservices import providers

        gdf = self._editable_polygons(simplify_m)
        style = {"color": color, "weight": 2, "fillOpacity": 0.15}
        features = json.loads(gdf.to_json(drop_id=True))["features"]
        for f in features:
            f["properties"]["style"] = style

        west, south, east, north = gdf.total_bounds
        m = ipyleaflet.Map(
            basemap=providers.query_name(basemap),
            center=((south + north) / 2, (west + east) / 2),
            zoom=12,
            scroll_wheel_zoom=True,
            layout=Layout(height=height),
        )
        m.fit_bounds([[south, west], [north, east]])
        if (
            fire is not None
        ):  # added before the draw control, so it sits under the polygons
            overlay = self._scene_overlay(fire, window, tuple(bands), stretch, opacity)
            m.add(overlay)
            slider = FloatSlider(
                value=opacity,
                min=0,
                max=1,
                step=0.05,
                description="scene",
                readout_format=".2f",
                layout=Layout(width="220px"),
            )
            jslink((slider, "value"), (overlay, "opacity"))
            m.add(ipyleaflet.WidgetControl(widget=slider, position="bottomright"))
            m.add(ipyleaflet.LayersControl(position="topright"))
        control = ipyleaflet.GeomanDrawControl(
            data=features,
            polygon={"pathOptions": style},
            polyline={},  # empty = tool hidden
            circlemarker={},
            circle={},
            rectangle={},
            marker={},
            rotate=False,
        )
        m.add(control)
        m.add(ipyleaflet.ScaleControl(position="bottomleft"))

        def _sync(change):  # the browser re-sends every shape after each edit
            feats = change["new"]
            if feats:
                self._polygons_from_geojson(
                    gp.GeoDataFrame.from_features(feats, crs=4326)
                )
            else:
                self.polygons = self.polygons.iloc[0:0]

        control.observe(_sync, names="data")
        self._edit_control = control
        return m

    def edit_polygons_html(
        self,
        tiles: str = "Esri.WorldImagery",
        simplify_m: float | None = 15.0,
        filename: str = "edited_polygons.geojson",
        save_html: Path | str | None = None,
        color: str = "#ff3b30",
    ):
        """Standalone editor for sharing (a folium.Map; save it with `save_html` and
        open it in any browser, no Python needed). Edits are NOT live:
        click "Save" on the edit toolbar, then "Export" (top right) to download
        `filename`, which load_edited_polygons() reads back. For editing inside the
        notebook use edit_polygons().

        On the map: pan/zoom; the edit button (pencil) drags vertices, the middle
        handles of each edge add vertices, clicking a vertex deletes it; the delete
        button (bin) removes whole polygons; the polygon button draws new ones.
        `simplify_m` as in edit_polygons().
        """
        import folium
        from folium.plugins import Draw

        gdf = self._editable_polygons(simplify_m)

        west, south, east, north = gdf.total_bounds
        m = folium.Map(tiles=tiles, control_scale=True)
        m.fit_bounds([[south, west], [north, east]])
        editable = folium.FeatureGroup(name="polygons").add_to(m)

        js = []  # attach each row's attributes so Export keeps them
        props = gdf.drop(columns="geometry")
        for geom, (_, row) in zip(gdf.geometry, props.iterrows()):
            rings = [geom.exterior, *geom.interiors]
            poly = folium.Polygon(
                [[(y, x) for x, y in ring.coords] for ring in rings],
                color=color,
                weight=2,
                fill=True,
                fill_opacity=0.15,
            ).add_to(editable)
            attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
            js.append(
                f"{poly.get_name()}.feature = {{type: 'Feature', properties: {json.dumps(attrs, default=str)}}};"
            )

        Draw(
            export=True,
            feature_group=editable,
            filename=filename,
            show_geometry_on_click=False,
            draw_options={
                "polygon": {"allowIntersection": False, "showArea": True},
                "polyline": False,
                "rectangle": False,
                "circle": False,
                "marker": False,
                "circlemarker": False,
            },
            edit_options={"poly": {"allowIntersection": False}},
        ).add_to(m)

        script = folium.MacroElement()
        script._template = folium.template.Template(
            "{% macro script(this, kwargs) %}" + "\n".join(js) + "{% endmacro %}"
        )
        m.add_child(script)
        if save_html is not None:
            m.save(str(save_html))
        return m

    def load_edited_polygons(self, path: Path | str) -> gp.GeoDataFrame:
        """Read the GeoJSON exported from edit_polygons_html() back into `polygons`,
        in the CRS the polygons had before editing. New polygons drawn on the map
        get class 1 (burned). Invalid shapes from editing (e.g. self-touching
        rings) are repaired."""
        return self._polygons_from_geojson(gp.read_file(path))

    def class_styles(self) -> dict[int, tuple[str, str]]:
        """{class code: (label, color)} for plotting; subclasses override."""
        return {}

    def _wrap(self, classes: np.ndarray, like: xarray.DataArray) -> xarray.DataArray:
        """Put a uint8 class array on `like`'s grid, store it in `segmentation`."""
        out = xarray.DataArray(
            classes.astype(np.uint8), coords=like.coords, dims=like.dims, name="classes"
        )
        out.attrs = {"nodata": NODATA}
        if like.rio.crs is not None:
            out = out.rio.write_crs(like.rio.crs)
        self.segmentation = out
        return out

    def plot_segmentation(self, fire: HLSFireData | None = None, ax=None):
        """Plot the last segment() result with a legend (% of valid pixels).

        Pass the `fire` to draw its perimeter outline, if it has one. NODATA
        pixels are grey. Returns the axes.
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        seg = self.segmentation

        if seg is None:
            raise RuntimeError("nothing to plot; call segment(fire) first")

        values = seg.values

        valid = values != NODATA

        codes = sorted(int(c) for c in np.unique(values[valid]))

        styles = self.class_styles()

        fallback = plt.get_cmap("tab10")

        style = {c: styles.get(c, (f"class {c}", fallback(c % 10))) for c in codes}

        # map each code to a slot in a listed colormap; NaN (NODATA) drawn grey
        lut = np.full(256, np.nan)

        lut[codes] = np.arange(len(codes))

        cmap = ListedColormap([style[c][1] for c in codes] or ["white"])

        cmap.set_bad("#bdbdbd")

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 8))

        x, y = seg.x.values, seg.y.values

        ax.imshow(
            np.where(valid, lut[values], np.nan),
            extent=[x[0], x[-1], y[-1], y[0]],
            cmap=cmap,
            vmin=-0.5,
            vmax=max(len(codes), 1) - 0.5,
            interpolation="nearest",
        )

        n = max(int(valid.sum()), 1)

        handles = [
            Patch(
                color=style[c][1],
                label=f"{style[c][0]} ({100 * np.sum(values == c) / n:.1f}%)",
            )
            for c in codes
        ]

        if (~valid).any():
            handles.append(Patch(color="#bdbdbd", label="no data"))

        ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.85)

        if fire is not None:
            fire._outline(ax, seg.rio.crs, x, y, "black")
        else:
            ax.set_axis_off()

        ax.set_title(type(self).__name__)

        return ax
