import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from scripts.precipitation_hazard import (
    daily_exceedance, validate_return_levels, normalize_common,
    integrate_hazard, classify_hazard, compare_scenarios, write_float_raster,
)


class HazardHelpersTests(unittest.TestCase):
    def test_daily_probability_uses_valid_denominator_and_inclusive_threshold(self):
        result = daily_exceedance([0, 50, 80, np.nan], [1, 1, 0, 1], 50)
        self.assertEqual((result["valid_days"], result["events"]), (2, 1))
        self.assertEqual(result["probability"], .5)

    def test_return_levels_must_be_complete_and_nondecreasing(self):
        self.assertTrue(validate_return_levels([100, 2, 10, 5, 25, 50], [120, 30, 60, 45, 80, 100])["valid"])
        self.assertFalse(validate_return_levels([2, 5], [30, 40])["valid"])
        self.assertFalse(validate_return_levels([2, 5, 10, 25, 50, 100], [30, 40, 35, 80, 100, 120])["valid"])

    def test_common_normalization_keeps_nodata_and_clips(self):
        result = normalize_common({"a": np.array([0, 5, np.nan]), "b": np.array([10, 15, 20])}, 5, 15)
        np.testing.assert_allclose(result["a"][:2], [0, 0])
        self.assertTrue(np.isnan(result["a"][2]))
        np.testing.assert_allclose(result["b"], [0.5, 1, 1])

    def test_three_integrations_preserve_common_mask(self):
        s = np.array([[.2, .8], [.5, np.nan]], dtype=np.float32)
        p = np.array([[.5, .25], [.1, .5]], dtype=np.float32)
        expected = {"P1": [[.1, .2], [.05, np.nan]],
                    "P2": [[np.sqrt(.1), np.sqrt(.2)], [np.sqrt(.05), np.nan]],
                    "P3": [[.35, .525], [.3, np.nan]]}
        for method, values in expected.items():
            actual = integrate_hazard(s, p, method)
            np.testing.assert_allclose(actual, values, equal_nan=True)

    def test_shared_classification_and_scenario_comparison(self):
        values = np.array([0, .2, .4, .6, .8, 1, np.nan])
        np.testing.assert_array_equal(classify_hazard(values), [1, 2, 3, 4, 5, 5, 0])
        metrics = compare_scenarios([0, .5, 1], [0, .4, 1], threshold=.1)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(.1**2 / 3))
        self.assertEqual(metrics["difference_gt_threshold_pct"], 0)

    def test_raster_write_preserves_grid_nodata_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "out.tif"
            transform = from_origin(100, 200, 15, 15)
            values = np.array([[.2, np.nan], [.4, .6]], dtype=np.float32)
            valid = np.isfinite(values)
            with rasterio.open(Path(temp) / "ref.tif", "w", driver="GTiff", width=2, height=2,
                               count=1, dtype="float32", crs="EPSG:6368", transform=transform) as ref:
                write_float_raster(path, values, ref, valid)
            with rasterio.open(path) as ds:
                self.assertEqual(ds.crs.to_epsg(), 6368)
                self.assertEqual(ds.transform, transform)
                self.assertEqual(ds.nodata, -9999)
                self.assertEqual(ds.read(1)[0, 1], -9999)
                with self.assertRaises(FileExistsError):
                    write_float_raster(path, values, ds, valid)


if __name__ == "__main__":
    unittest.main()
