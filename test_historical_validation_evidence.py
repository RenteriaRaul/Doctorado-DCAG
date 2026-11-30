import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, box

from scripts.historical_validation_evidence import point_coverage, polygon_coverage, plot_point_evidence_map


class HistoricalEvidenceCoverageTests(unittest.TestCase):
    def setUp(self):
        self.boundary = gpd.GeoDataFrame({"name": ["municipality"]},
            geometry=[box(0, 0, 100, 100)], crs="EPSG:6368")

    def test_point_coverage_preserves_point_support(self):
        points = gpd.GeoDataFrame({"label": ["inside", "outside"]},
            geometry=[Point(50, 50), Point(130, 50)], crs="EPSG:6368")
        result = point_coverage(points, self.boundary)
        self.assertEqual(result.inside_municipality.tolist(), [True, False])
        self.assertEqual(result.distance_to_municipality_m.tolist(), [0.0, 30.0])

    def test_polygon_coverage_uses_intersection_area(self):
        evidence = gpd.GeoDataFrame(geometry=[box(0, 0, 50, 100)], crs="EPSG:6368")
        result = polygon_coverage(evidence, self.boundary)
        self.assertAlmostEqual(result["coverage_pct"], 50.0)
        self.assertAlmostEqual(result["intersection_area_m2"], 5000.0)

    def test_empty_polygon_evidence_is_zero_documented_coverage(self):
        evidence = gpd.GeoDataFrame(geometry=[], crs="EPSG:6368")
        result = polygon_coverage(evidence, self.boundary)
        self.assertEqual(result["coverage_pct"], 0.0)
        self.assertEqual(result["n_evidence_polygons"], 0)

    def test_map_writes_point_map_without_area_rasterization(self):
        points = gpd.GeoDataFrame({"label": ["site"], "evidence_type": ["event_grid_point"]},
            geometry=[Point(50, 50)], crs="EPSG:6368")
        with tempfile.TemporaryDirectory() as tmp:
            target = plot_point_evidence_map(self.boundary, points, Path(tmp) / "map.png",
                title="Synthetic evidence", note="point only", label_column="label")
            self.assertTrue(target.exists())
            self.assertGreater(target.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
