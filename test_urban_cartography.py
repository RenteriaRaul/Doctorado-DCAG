import unittest

import geopandas as gpd
import numpy as np
from affine import Affine
from shapely.geometry import box

from scripts.urban_cartography import (categorical_area_summary, center_mask,
    connected_components, pixel_center_xy, reproject_clip, select_by_geostat_keys)


class UrbanCartographyTests(unittest.TestCase):
    def test_geo_keys_preserve_zero_padding_and_attributes(self):
        frame = gpd.GeoDataFrame({"CVE_ENT": ["06", "06"], "CVE_MUN": ["010", "011"],
                                  "name": ["target", "other"]}, geometry=[box(0,0,1,1), box(2,2,3,3)], crs=6368)
        got = select_by_geostat_keys(frame, {"CVE_ENT": "06", "CVE_MUN": "010"})
        self.assertEqual(got.name.tolist(), ["target"])
        self.assertEqual(got.columns.tolist(), frame.columns.tolist())

    def test_reproject_and_intersection_keeps_source_fields(self):
        frame = gpd.GeoDataFrame({"CVEGEO": ["a", "b"]}, geometry=[box(0,0,2,2), box(5,5,6,6)], crs=6368)
        got = reproject_clip(frame, 6368, box(1,1,3,3))
        self.assertEqual(got.CVEGEO.tolist(), ["a"])
        self.assertEqual(got.geometry.iloc[0].area, 1)

    def test_center_mask_uses_pixel_centers(self):
        transform = Affine(1,0,0,0,-1,2)
        mask = center_mask([box(0,1,1,2)], (2,2), transform)
        self.assertEqual(int(mask.sum()), 1)
        self.assertTrue(mask[0,0])

    def test_area_summary_keeps_zero_and_nodata_distinct(self):
        values = np.array([[0,1],[0,9]])
        domain = np.ones((2,2), dtype=bool)
        valid = np.array([[1,1],[1,0]], dtype=bool)
        rows = categorical_area_summary(values, valid, domain, cell_area_m2=225)
        self.assertEqual([r["category"] for r in rows], [0,1,"NoData"])
        self.assertEqual(rows[0]["cells"], 2)
        self.assertEqual(rows[-1]["cells"], 1)
        self.assertEqual(rows[-1]["area_km2"], 0.000225)

    def test_connected_components_4_and_8(self):
        mask = np.array([[1,0],[0,1]], dtype=bool)
        self.assertEqual(len(connected_components(mask, connectivity=4)[1]), 2)
        self.assertEqual(len(connected_components(mask, connectivity=8)[1]), 1)

    def test_pixel_center_coordinates(self):
        x, y = pixel_center_xy(Affine(15,0,100,0,-15,200), 1, 2)
        self.assertEqual((x,y), (137.5,177.5))


if __name__ == "__main__":
    unittest.main()
