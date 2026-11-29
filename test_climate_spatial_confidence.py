import unittest
import numpy as np

from scripts.climate_spatial_confidence import (
    classify_ice, discover_scenarios, error_metrics, ice_index, ice_geometric, ice_local_global,
    normalize_asymptotic, idw_predict, inside_convex_hull,
    leave_one_out_predictions, linear_predict, rbf_predict, validate_return_levels,
)


class SpatialClimateConfidenceTests(unittest.TestCase):
  def test_scenario_discovery_is_dynamic_and_era5_is_separate(self):
    result = discover_scenarios(["ERA5", "SSP245", "SSP999", "SSP119"])
    self.assertEqual(result["ssp"], ["SSP119", "SSP245", "SSP999"])
    self.assertTrue(result["era5_present"])

  def test_idw_exact_point_and_bounded_weighted_mean(self):
    p = np.array([[0., 0.], [1., 0.], [0., 1.]])
    v = np.array([2., 4., 6.])
    result = idw_predict(p, v, np.array([[0., 0.], [.3, .3]]))
    self.assertEqual(result[0], 2.)
    self.assertTrue(2. <= result[1] <= 6.)


  def test_linear_keeps_outside_hull_missing(self):
    p = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    v = np.array([0., 1., 1., 2.])
    q = np.array([[.5, .5], [2., 2.]])
    result = linear_predict(p, v, q)
    self.assertTrue(np.isfinite(result[0]))
    self.assertTrue(np.isnan(result[1]))
    self.assertEqual(inside_convex_hull(p, q).tolist(), [True, False])


  def test_rbf_reproduces_training_values_and_is_finite(self):
    p = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    v = np.array([1., 2., 3., 4.])
    pred = rbf_predict(p, v, p)
    self.assertTrue(np.all(np.isfinite(pred)))
    self.assertTrue(np.allclose(pred, v, atol=1e-8))


  def test_return_level_checks_do_not_repair_values(self):
    ok = validate_return_levels({"2": 10., "5": 20., "10": 30., "25": 40., "50": 50., "100": 60.})
    bad = validate_return_levels({"2": -1., "5": 20., "10": 15., "25": 40., "50": 50., "100": 60.})
    self.assertTrue(ok["finite"] and ok["nonnegative"] and ok["monotone"])
    self.assertFalse(bad["nonnegative"])
    self.assertFalse(bad["monotone"])
    self.assertEqual(bad["values"][0], -1.)


  def test_ice_equal_weights_sensitivity_and_classes(self):
    components = {k: np.array([.2, .8, np.nan]) for k in
                  ("proximity", "support", "cv_performance", "method_concordance")}
    result = ice_index(components)
    self.assertTrue(np.allclose(result[:2], [.2, .8]))
    self.assertTrue(np.isnan(result[2]))
    weighted = ice_index(components, {"proximity": .4, "support": .2,
                                      "cv_performance": .2, "method_concordance": .2})
    self.assertTrue(np.allclose(weighted[:2], [.2, .8]))
    self.assertEqual(classify_ice(np.array([0., .2, .4, .6, .8, 1., np.nan])).tolist(), [1, 2, 3, 4, 5, 5, 0])

  def test_asymptotic_normalization_uses_common_threshold_and_preserves_missing(self):
    result = normalize_asymptotic(np.array([0., 50., 50.+100., 50.+300., np.nan]), threshold=50., k=100.)
    np.testing.assert_allclose(result[:4], [0., 0., .5, .75])
    self.assertTrue(np.isnan(result[4]))

  def test_geometric_and_local_global_ice_formulations(self):
    components = {"proximity": np.array([.2, 0., np.nan]),
                  "support": np.array([.4, .5, .2]),
                  "cv_performance": np.array([.8, .8, .8]),
                  "method_concordance": np.array([.9, .9, .9])}
    geometric = ice_geometric(components)
    separated = ice_local_global(components)
    self.assertAlmostEqual(float(geometric[0]), (.2*.4*.8*.9)**.25, places=6)
    self.assertEqual(float(geometric[1]), 0.)
    self.assertAlmostEqual(float(separated[0]), ((.2+.4)/2)*((.8+.9)/2), places=6)
    self.assertTrue(np.isnan(geometric[2]) and np.isnan(separated[2]))


  def test_error_metrics_counts_only_finite_pairs(self):
    m = error_metrics([1., 2., np.nan], [2., 0., 9.])
    self.assertEqual(m["n_valid"], 2)
    self.assertEqual(m["mae"], 1.5)
    self.assertEqual(m["bias"], -.5)

  def test_loo_flags_missing_linear_predictions_and_hull_support(self):
    p = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [.5, .5]])
    v = p[:, 0] + p[:, 1]
    result = leave_one_out_predictions(p, v, "linear")
    self.assertTrue(np.isfinite(result["predictions"]).any())
    self.assertTrue(np.isnan(result["predictions"]).any())
    idw = leave_one_out_predictions(p, v, "idw")
    self.assertTrue(np.isfinite(idw["predictions"]).all())


if __name__ == '__main__':
    unittest.main()

