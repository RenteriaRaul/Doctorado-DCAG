import unittest

import numpy as np

from scripts.municipal_d8_contribution import trace_upstream_seeds


class MunicipalD8TraceTests(unittest.TestCase):
    def test_single_east_outlet_traces_only_its_upstream_chain(self):
        # Native Whitebox D8 code 2 flows east; 0 is terminal.
        d = np.array([[2, 2, 0, 255], [2, 0, 0, 255]], dtype=np.uint8)
        mask, count = trace_upstream_seeds(d.ravel(), [2], width=4, height=2, batch_size=2)
        expected = np.array([[1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(mask.reshape(2, 4), expected)
        self.assertEqual(count, 3)

    def test_multiple_outlets_collect_distinct_upstream_branches_once(self):
        # Two cells below the outlets flow north-east into different seeds.
        d = np.array([[0, 0, 0], [1, 1, 0], [255, 255, 255]], dtype=np.uint8)
        mask, count = trace_upstream_seeds(d.ravel(), [1, 2], width=3, height=3, batch_size=1)
        self.assertEqual(count, int(mask.sum()))
        np.testing.assert_array_equal(mask.reshape(3, 3),
                                      [[0, 1, 1], [1, 1, 0], [0, 0, 0]])

    def test_invalid_and_nodata_seed_are_rejected(self):
        d = np.array([2, 255], dtype=np.uint8)
        with self.assertRaises(ValueError):
            trace_upstream_seeds(d, [2], width=2, height=1)
        with self.assertRaises(ValueError):
            trace_upstream_seeds(d, [1], width=2, height=1)


if __name__ == "__main__":
    unittest.main()
