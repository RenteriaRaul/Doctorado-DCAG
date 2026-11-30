from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import box

from scripts.integrated_cartography import (
    area_summary, classify_index, combine_masks, high_hazard_mask,
    index_scenario_products, rasterize_urban, scenario_coincidence, shared_period_limits,
    write_aligned_raster,
)


class IntegratedCartographyTests(unittest.TestCase):
    def test_scenario_coincidence_requires_all_seven_and_preserves_zero(self):
        arrays = [np.array([[5, 2], [4, 5]], dtype=np.uint8) for _ in range(7)]
        valid = [np.ones((2, 2), bool) for _ in range(7)]
        valid[6][1, 0] = False
        count, frac, common = scenario_coincidence(arrays, valid, threshold=4)
        self.assertEqual(int(count[0, 0]), 7)
        self.assertEqual(float(frac[0, 0]), 1.0)
        self.assertEqual(int(count[0, 1]), 0)
        self.assertEqual(float(frac[0, 1]), 0.0)
        self.assertFalse(common[1, 0])
        self.assertEqual(int(count[1, 0]), 255)
        self.assertTrue(np.isnan(frac[1, 0]))

    def test_existing_class_breaks_and_nodata_are_distinct(self):
        x = np.array([[0.0, 0.2, 0.6, 1.0], [0.4, 0.8, 0.0, 0.0]])
        valid = np.ones(x.shape, bool); valid[1, 3] = False
        classes, actual = classify_index(x, valid)
        np.testing.assert_array_equal(classes[0], [1, 2, 4, 5])
        self.assertEqual(classes[1, 3], 0)
        self.assertFalse(actual[1, 3])
        high, high_valid = high_hazard_mask(classes, actual)
        self.assertTrue(high[0, 2])
        self.assertFalse(high[1, 3])
        self.assertTrue(high_valid[1, 2])

    def test_mask_intersection_keeps_common_validity(self):
        a = np.array([[True, True], [False, True]])
        b = np.array([[True, False], [True, True]])
        va = np.ones((2, 2), bool); va[1, 1] = False
        result, valid = combine_masks([a, b], [va, np.ones((2, 2), bool)])
        np.testing.assert_array_equal(result, [[True, False], [False, False]])
        self.assertFalse(valid[1, 1])

    def test_surface_statistics_use_pixel_area_and_valid_domain(self):
        mask = np.array([[True, False], [True, True]])
        valid = np.array([[True, True], [False, True]])
        stats = area_summary(mask, valid, cell_area_m2=225, domain_mask=np.ones((2, 2), bool))
        self.assertEqual(stats["celdas_objetivo"], 2)
        self.assertAlmostEqual(stats["superficie_objetivo_km2"], 0.00045)
        self.assertEqual(stats["porcentaje_dominio"], 50.0)
        self.assertEqual(stats["porcentaje_cobertura_valida"], 75.0)

    def test_urban_polygon_rasterization_on_reference_transform(self):
        mask = rasterize_urban([box(0, 0, 20, 20)], shape=(2, 2),
                               transform=from_origin(0, 20, 10, 10))
        np.testing.assert_array_equal(mask, np.ones((2, 2), dtype=bool))

    def test_aligned_geotiff_preserves_grid_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory(dir=r"C:\Doctorado-DCAG\inventario") as tmp:
            import rasterio
            ref = Path(tmp) / "ref.tif"
            out = Path(tmp) / "derived.tif"
            profile = {"driver": "GTiff", "width": 2, "height": 2, "count": 1,
                       "dtype": "uint8", "crs": "EPSG:6368", "transform": from_origin(0, 30, 15, 15),
                       "nodata": 255}
            with rasterio.open(ref, "w", **profile) as dst:
                dst.write(np.zeros((2, 2), np.uint8), 1)
            arr = np.array([[7, 0], [0, 255]], np.uint8)
            valid = arr != 255
            write_aligned_raster(out, arr, ref, valid=valid, nodata=255, dtype="uint8",
                                 description="synthetic coincidence", lineage=["ref.tif"])
            with rasterio.open(ref) as a, rasterio.open(out) as b:
                self.assertEqual((a.crs, a.transform, a.shape), (b.crs, b.transform, b.shape))
                self.assertEqual(b.nodata, 255)
                self.assertEqual(int(b.read(1)[0, 0]), 7)
                self.assertEqual(int(b.read(1)[1, 1]), 255)
            with self.assertRaises(FileExistsError):
                write_aligned_raster(out, arr, ref, valid=valid, nodata=255, dtype="uint8",
                                     description="retry", lineage=[])

    def test_scenario_window_return_period_keys_use_metadata(self):
        rows = [{"variable": "IPH", "scenario": "SSP119", "window": "1981–2010",
                 "return_period_years": 25, "band": 4},
                {"variable": "IPH", "scenario": "SSP119", "window": "2051–2080",
                 "return_period_years": 25, "band": 4}]
        index = index_scenario_products(rows, variable="IPH")
        self.assertEqual(index[("SSP119", "1981–2010", 25)]["band"], 4)
        self.assertIn(("SSP119", "2051–2080", 25), index)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            index_scenario_products(rows + [rows[0]], variable="IPH")

    def test_shared_color_limits_cover_every_window_and_scenario(self):
        index = {(f"SSP{i}", w, 25): {"vmin":0, "vmax":v}
                 for i, v in ((1, 50), (2, 70)) for w in ("hist", "near", "far")}
        self.assertEqual(shared_period_limits(index, 25), (0.0, 70.0))
        with self.assertRaisesRegex(ValueError, "Missing documented"):
            shared_period_limits({("SSP1", "hist", 25): {}}, 25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
