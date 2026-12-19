import unittest
import numpy as np
from trading.uncertainty import paired_block_interval


class UncertaintyTests(unittest.TestCase):
    def test_identical_paired_assets_have_zero_difference(self):
        a = np.random.default_rng(1).normal(0, .01, (80, 3))
        result = paired_block_interval(a, a, block=10, replications=100)
        self.assertEqual(result['percentile_95_interval_percentage_points'], [0., 0.])
        self.assertEqual(result['observed_difference_percentage_points'], 0.)

    def test_compounding_equal_initial_capital_and_reproducibility(self):
        a = np.full((20, 2), .01)
        b = np.zeros_like(a)
        result = paired_block_interval(a, b, block=5, replications=100)
        self.assertAlmostEqual(result['observed_difference_percentage_points'], ((1.01 ** 20) - 1) * 100)
        self.assertTrue(result['interval_entirely_above_zero'])
        self.assertEqual(result, paired_block_interval(a, b, block=5, replications=100))

    def test_duplicated_assets_do_not_artificially_narrow_interval(self):
        a = np.random.default_rng(5).normal(.001, .01, (80, 1))
        b = np.zeros_like(a)
        one = paired_block_interval(a, b, block=10, replications=200)
        many = paired_block_interval(np.repeat(a, 11, axis=1), np.repeat(b, 11, axis=1), block=10, replications=200)
        np.testing.assert_allclose(one['percentile_95_interval_percentage_points'], many['percentile_95_interval_percentage_points'])
