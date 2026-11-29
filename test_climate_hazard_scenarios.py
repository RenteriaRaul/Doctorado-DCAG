import numpy as np
import pandas as pd
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.climate_hazard_scenarios import (
    common_change, normalize_common, parse_point, summarize_period,
    transition_matrix, run_tables,
)


class ClimateHazardScenarioTests(unittest.TestCase):
  def test_only_years_with_90_percent_daily_coverage_enter_gev_sample(self):
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    df = pd.DataFrame({"date": dates, "rain": np.zeros(len(dates))})
    df = df.loc[~df.date.between("2000-01-01", "2000-04-30")]
    result = summarize_period(df, "rain", 2000, 2001)
    self.assertEqual(result["years_with_maximum"], 1)
    self.assertEqual(result["gev_sample_category"], "D")

  def test_period_window_counts_valid_dates_and_threshold_events(self):
    df = pd.DataFrame({"date": pd.to_datetime(["2000-01-01", "2000-01-02", "2001-01-01"]),
                       "rain": [0.0, 50.0, 10.0]})
    result = summarize_period(df, "rain", 2000, 2001)
    self.assertEqual(result["valid_days"], 3)
    self.assertEqual(result["e50_events"], 1)
    self.assertEqual(result["years_with_maximum"], 0)
    self.assertEqual(result["years_at_90pct_completeness"], 0)
    self.assertEqual(result["gev_sample_category"], "D")
    self.assertTrue(np.isnan(result["return_levels_mm"]["100"]))


  def test_common_normalization_saturates_and_preserves_nodata(self):
    result = normalize_common({"x": np.array([-1., .5, 2., np.nan])}, 0, 1)["x"]
    np.testing.assert_allclose(result[:3], [0, .5, 1])
    self.assertTrue(np.isnan(result[3]))


  def test_common_change_uses_intersection_only(self):
    delta, valid = common_change(np.array([1., np.nan, 3.]), np.array([2., 5., np.nan]))
    np.testing.assert_array_equal(valid, [True, False, False])
    self.assertEqual(delta[0], 1)
    self.assertTrue(np.isnan(delta[1:]).all())


  def test_transition_matrix_and_point_parser(self):
    matrix = transition_matrix(np.array([1, 2, 3]), np.array([2, 2, 1]), classes=3)
    self.assertEqual(matrix[0, 1], 1)
    self.assertEqual(matrix[1, 1], 1)
    self.assertEqual(matrix[2, 0], 1)
    self.assertEqual(parse_point("ID-1803_18.4_-104.0Total__SSP245__mm"), "18.4_-104.0Total")


  def test_invalid_normalization_limits_rejected(self):
    with self.assertRaises(ValueError):
        normalize_common({"x": np.array([1])}, 2, 1)

  def test_run_tables_discovers_all_catalogued_ssp_scenarios(self):
    scenarios = ["SSP119", "SSP126", "SSP245", "SSP370", "SSP434", "SSP460", "SSP585"]
    names = [f"19.0_-104.0Total__{name}__mm.csv" for name in scenarios]
    names.append("19.0_-104.0Total__ERA5__mm.csv")
    catalog = pd.DataFrame({
      "ruta_copia": [f"C:/fixture/BY_SCENARIO/{name}" for name in names],
      "nombre": names, "ruta_original": names, "sha256": ["synthetic"] * len(names)
    })
    dates = pd.to_datetime(["1981-01-01", "1981-01-02"])
    series = pd.DataFrame({"date": dates, "rain": [0.0, 1.0], "lat": [19.0, 19.0], "lon": [-104.0, -104.0]})
    with TemporaryDirectory() as tmp, patch("scripts.climate_hazard_scenarios._preparar_serie_proyeccion", return_value=(series, "rain")):
      path = f"{tmp}/catalog.csv"
      catalog.to_csv(path, index=False)
      result = run_tables(path, tmp, "BY_SCENARIO")
    self.assertEqual(set(result.scenario), set(scenarios + ["ERA5"]))
    self.assertEqual(len(result), len(scenarios) * 3 + 1)


if __name__ == "__main__":
    unittest.main()
