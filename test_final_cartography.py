import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from affine import Affine
from shapely.geometry import box

from scripts.final_cartography import (
    add_scale_bar,
    export_figure,
    load_style,
    plot_integrated,
    plot_panel,
    plot_single,
    read_raster,
    select_band_by_return_period,
    spatial_masks,
)


class FinalCartographyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.crs = "EPSG:6368"
        self.boundary = gpd.GeoDataFrame({"name": ["test"]}, geometry=[box(0, 0, 200, 100)], crs=self.crs)
        self.a = self._raster("a.tif", np.array([[0, 1, 2, -9999], [2, 1, 0, -9999]], dtype="float32"), Affine(50, 0, 0, 0, -50, 100))
        self.b = self._raster("b.tif", np.array([[.2, .4], [.6, .8]], dtype="float32"), Affine(100, 0, 0, 0, -50, 100))

    def tearDown(self):
        plt.close("all")
        self.tmp.cleanup()

    def _raster(self, name, arr, transform):
        path = self.root / name
        with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                           count=1, dtype=arr.dtype, crs=self.crs, transform=transform, nodata=-9999) as ds:
            ds.write(arr, 1)
        return path

    def test_read_preserves_extent_dimensions_and_nodata(self):
        data = read_raster(self.a)
        self.assertEqual((data["width"], data["height"]), (4, 2))
        self.assertEqual(data["extent"], (0.0, 200.0, 0.0, 100.0))
        self.assertEqual(data["resolution"], (50.0, 50.0))
        self.assertTrue(np.ma.getmaskarray(data["data"])[0, 3])
        self.assertEqual(data["crs"].to_epsg(), 6368)

    def test_single_map_has_equal_spatial_aspect_and_nodata_legend(self):
        fig, meta = plot_single(self.a, self.boundary, title="Mapa", variable="X", units="m", source="test")
        ax = fig.axes[0]
        self.assertAlmostEqual(ax.get_aspect(), 1.0)
        self.assertTrue(any(t.get_text() == "Sin datos (interior)" for t in ax.get_legend().get_texts()))
        self.assertEqual(meta["raster"]["extent"], (0.0, 200.0, 0.0, 100.0))

    def test_categorical_legend_and_nodata_are_distinct(self):
        cats = {0: {"label": "Clase cero", "color": "#2255aa"}, 1: {"label": "Clase uno", "color": "#cc3300"}, 2: {"label": "Clase dos", "color": "#33aa55"}}
        fig, _ = plot_single(self.a, self.boundary, title="Clases", variable="Clase", units="código", source="test",
                             kind="classified", categories=cats)
        labels = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
        self.assertEqual(labels, ["Clase cero", "Clase uno", "Clase dos", "Sin datos (interior)"])

    def test_panel_has_shared_continuous_scale_and_no_empty_panels(self):
        fig, meta = plot_panel([{"path": self.a, "title": "A"}, {"path": self.b, "title": "B"},
                                {"path": self.a, "title": "C"}], self.boundary, title="Panel", ncols=2)
        self.assertEqual(meta["limits"], [0.0, 2.0])
        self.assertEqual(meta["panel_count"], 3)
        self.assertEqual((meta["rows"], meta["columns"]), (2, 2))
        self.assertFalse(fig.axes[3].get_visible())
        self.assertTrue(all(ax.get_aspect() == 1.0 for ax in fig.axes[:3]))

    def test_discrete_panel_uses_explicit_codes(self):
        cats = {0: {"label": "Cero", "color": "#2255aa"}, 1: {"label": "Uno", "color": "#cc3300"}, 2: {"label": "Dos", "color": "#33aa55"}}
        fig, _ = plot_panel([{"path": self.a, "title": "Categorías"}], self.boundary, title="Panel categórico",
                            kind="classified", categories=cats)
        self.assertTrue(any(t.get_text() == "Cero" for t in fig.legends[0].get_texts()))

    def test_scale_bar_and_export_png_pdf_svg(self):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 1000); ax.set_ylim(0, 500)
        self.assertEqual(add_scale_bar(ax, 200, label="200 m"), 200)
        for ext in ("png", "pdf", "svg"):
            path = export_figure(fig, self.root / f"map.{ext}", dpi=300)
            self.assertGreater(path.stat().st_size, 0)

    def test_visual_log_scale_keeps_source_values_and_separates_zero_from_nodata(self):
        fig, meta = plot_single(self.a, self.boundary, title="Acumulación", variable="Flujo", units="celdas",
                                source="test", visual_log=True)
        self.assertEqual(float(meta["raster"]["data"][0, 0]), 0.0)
        labels = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
        self.assertEqual(labels, ["Cero (escala logarítmica)", "Sin datos (interior)"])

    def test_reuse_across_different_grid_and_boundary(self):
        other = gpd.GeoDataFrame(geometry=[box(0, 0, 100, 100)], crs=self.crs)
        fig, meta = plot_single(self.b, other, title="Otra cuadrícula", variable="Y", units="mm", source="otra fuente")
        self.assertEqual(meta["raster"]["width"], 2)
        self.assertAlmostEqual(fig.axes[0].get_aspect(), 1.0)

    def test_integrated_map_accepts_configurable_zoom_and_context_layers(self):
        streams = gpd.GeoDataFrame(geometry=[box(20, 20, 180, 80).boundary], crs=self.crs)
        points = gpd.GeoDataFrame({"NOMBRE": ["Localidad"]}, geometry=[box(90, 45, 90, 45).centroid], crs=self.crs)
        fig, meta = plot_integrated(self.b, self.boundary, title="Integrado", variable="P", units="mm/24 h",
                                    source="test", zoom_bounds=(25, 175, 20, 80), streams=streams, localities=points)
        self.assertEqual(meta["zoom_bounds"], [25, 175, 20, 80])
        self.assertEqual(len(fig.axes), 3)  # two map axes and shared colorbar
        self.assertEqual([t.get_text() for t in fig.axes[0].get_legend().get_texts()],
                         ["Límite municipal", "Exterior municipal", "Sin datos (interior)",
                          "Corrientes municipales", "Localidades INEGI"])

    def test_style_json_loads(self):
        style = load_style(Path(__file__).parent / "config" / "cartography_style.json")
        self.assertEqual(style["continuous_indices"]["vmin"], 0)
        self.assertEqual(len(style["classes"]["susceptibility_0_1"]), 5)

    def test_five_integer_classes_keep_codes_and_mask_zero_nodata(self):
        path = self.root / "five_classes.tif"
        data = np.array([[1, 0, 2, 3, 4, 5, 1], [2, 3, 4, 5, 1, 2, 3]], dtype="uint8")
        with rasterio.open(path, "w", driver="GTiff", width=7, height=2, count=1,
                           dtype="uint8", crs=self.crs, transform=Affine(30, 0, 0, 0, -50, 100),
                           nodata=0) as ds:
            ds.write(data, 1)
        cats = {i: {"label": f"Clase {i}", "color": color} for i, color in enumerate(
            ["#ffffcc", "#ffffcc", "#ffeda0", "#feb24c", "#f03b20", "#bd0026"]) if i}
        boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 180, 100)], crs=self.crs)
        fig, meta = plot_single(path, boundary, title="IST T2", variable="Clase", units="clase",
                                source="synthetic", kind="classified", categories=cats)
        image = fig.axes[0].images[0]
        self.assertEqual(image.norm.boundaries.tolist(), [.5, 1.5, 2.5, 3.5, 4.5, 5.5])
        self.assertEqual(np.ma.asarray(image.get_array()).compressed().tolist(), [1, 2, 3, 4, 5, 2, 3, 4, 5, 1, 2])
        self.assertEqual([image.get_cmap()(image.norm(i))[:3] for i in range(1, 6)],
                         [matplotlib.colors.to_rgba(cats[i]["color"])[:3] for i in range(1, 6)])
        self.assertEqual(meta["raster"]["nodata"], 0)

    def test_continuous_integer_raster_with_nodata_renders(self):
        path = self.root / "continuous_integer.tif"
        data = np.array([[10, 20, -9999, 40], [15, 25, 35, 45]], dtype="int16")
        with rasterio.open(path, "w", driver="GTiff", width=4, height=2, count=1,
                           dtype="int16", crs=self.crs, transform=Affine(50, 0, 0, 0, -50, 100),
                           nodata=-9999) as ds:
            ds.write(data, 1)
        fig, meta = plot_single(path, self.boundary, title="Entero", variable="Altitud", units="m",
                                source="synthetic", cmap="terrain")
        self.assertEqual(meta["raster"]["dtype"], "int16")
        self.assertTrue(np.ma.getmaskarray(fig.axes[0].images[0].get_array())[0, 2])

    def test_interior_nodata_and_exterior_are_separate(self):
        path = self.root / "mask_classes.tif"
        data = np.array([[1, 0, 2, 3, 4, 5, 1], [2, 3, 4, 5, 1, 2, 3]], dtype="uint8")
        with rasterio.open(path, "w", driver="GTiff", width=7, height=2, count=1,
                           dtype="uint8", crs=self.crs, transform=Affine(30, 0, 0, 0, -50, 100),
                           nodata=0) as ds:
            ds.write(data, 1)
        raster = read_raster(path)
        boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 180, 100)], crs=self.crs)
        inside, valid = spatial_masks(raster, boundary)
        self.assertTrue(inside[:, :6].all())
        self.assertFalse(inside[:, 6].any())
        self.assertFalse(valid[0, 1])
        self.assertTrue(valid[0, 0])
        fig, _ = plot_single(path, boundary, title="Mask", variable="Clase", units="clase",
                             source="synthetic", kind="classified",
                             categories={i: {"label": str(i), "color": f"#{i:02x}{i:02x}{i:02x}"} for i in range(1, 6)})
        ax = fig.axes[0]
        self.assertEqual(len(ax.images), 2)  # class image plus interior-NoData overlay
        self.assertEqual(tuple(ax.images[0].get_cmap().get_bad()[:3]), matplotlib.colors.to_rgba("#f4f4f4")[:3])
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        self.assertIn("Sin datos (interior)", labels)
        self.assertIn("Exterior municipal", labels)

    def test_categorical_legend_can_use_compact_multiple_columns(self):
        cats = {i: {"label": f"Categoría {i}", "color": matplotlib.colormaps["tab20"](i-1)}
                for i in range(1, 13)}
        path = self._raster("many_classes.tif", np.array([[i for i in range(1, 7)],
                                                           [i for i in range(7, 13)]], dtype="int16"),
                            Affine(30, 0, 0, 0, -50, 100))
        fig, _ = plot_single(path, self.boundary, title="Categorías", variable="Suelo",
            units="categoría", source="synthetic", kind="categorical", categories=cats,
            figsize=(16, 9), legend_columns=2, legend_fontsize=6)
        self.assertEqual(fig.axes[0].get_legend()._ncols, 2)

    def test_return_period_band_selected_from_descriptions_and_manifest(self):
        path = self.root / "periods.tif"
        with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=6,
                           dtype="float32", crs=self.crs, transform=Affine(100, 0, 0, 0, -50, 100),
                           nodata=-9999) as ds:
            for band, period in enumerate((2, 5, 10, 25, 50, 100), 1):
                ds.write(np.full((2, 2), period, dtype="float32"), band)
                ds.set_band_description(band, f"IPH_P1_T{period}")
        selected = select_band_by_return_period(path, 100, [2, 5, 10, 25, 50, 100])
        self.assertEqual(selected["band"], 6)
        self.assertEqual(selected["description"], "IPH_P1_T100")
        self.assertEqual(selected["method"], "descripción de banda")
        self.assertEqual(float(read_raster(path, selected["band"])["data"][0, 0]), 100.0)
        with self.assertRaises(ValueError):
            select_band_by_return_period(path, 100, [2, 5, 10, 25, 50, 50])

    def test_panel_title_and_metadata_identify_selected_t100_band(self):
        path = self.root / "period_panel.tif"
        with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=6,
                           dtype="float32", crs=self.crs, transform=Affine(100, 0, 0, 0, -50, 100),
                           nodata=-9999) as ds:
            for band, period in enumerate((2, 5, 10, 25, 50, 100), 1):
                ds.write(np.full((2, 2), period / 100, dtype="float32"), band)
                ds.set_band_description(band, f"IPH_P1_T{period}")
        selection = select_band_by_return_period(path, 100, [2, 5, 10, 25, 50, 100])
        fig, meta = plot_panel([{"path": path, "band": selection["band"], "title": "SSP119 · T100"}],
                               self.boundary, title="T100", vmin=0, vmax=1)
        self.assertEqual(meta["bands"][0]["band"], 6)
        self.assertEqual(meta["bands"][0]["description"], "IPH_P1_T100")
        self.assertIn("T100", fig.axes[0].get_title())


if __name__ == "__main__":
    unittest.main()
