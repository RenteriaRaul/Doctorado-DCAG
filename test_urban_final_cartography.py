import unittest

from scripts.urban_final_cartography import (
    metric_tick_formatter, point_categories, short_sector_label, validate_legend_contract,
)


class UrbanFinalCartographyTests(unittest.TestCase):
    def test_ssp_fraction_requires_dimensionless_unit_and_zero_one_scale(self):
        result=validate_legend_contract("ssp_fraction",units="adimensional",vmin=0.0,vmax=1.0)
        self.assertIn("0–1",result["label"])
        with self.assertRaises(ValueError):
            validate_legend_contract("ssp_fraction",units="m",vmin=0.0,vmax=1.0)

    def test_overlap_percent_requires_zero_to_one_hundred(self):
        result=validate_legend_contract("priority_percent_vector",units="%",vmin=0.0,vmax=100.0)
        self.assertEqual(result["label"],"Superficie coincidente (%)")
        with self.assertRaises(ValueError):
            validate_legend_contract("priority_percent_vector",units="%",vmin=0.0,vmax=1.0)

    def test_hand_requires_meter_unit_and_increasing_visual_limits(self):
        self.assertEqual(validate_legend_contract("hand",units="m",vmin=1.0,vmax=8.0)["units"],"m")
        with self.assertRaises(ValueError):
            validate_legend_contract("hand",units="adimensional",vmin=0.0,vmax=1.0)

    def test_sector_short_label_preserves_three_digit_suffix(self):
        self.assertEqual(short_sector_label("VA_2051_2080_T100_S007"),"S007")
        with self.assertRaises(ValueError):
            short_sector_label("not-a-sector")

    def test_point_translation_preserves_multiple_criteria(self):
        labels=point_categories("road_stream_intersection_candidate;nearest_stream_to_sector_candidate")
        self.assertEqual(len(labels),2)
        self.assertIn("Cruce geométrico vialidad–cauce",labels)
        self.assertIn("Punto del cauce próximo al sector",labels)

    def test_axis_formatter_uses_decimal_metric_labels(self):
        formatter=metric_tick_formatter()
        self.assertEqual(formatter(2135000,0),"2.135.000")


if __name__=="__main__":
    unittest.main()
