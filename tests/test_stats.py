"""
Unit Tests for Pure-Python Statistical Utilities (cloud_resource_allocation.core.stats).
Covers descriptive statistics, Student's t-distribution p-values, paired t-test scale-aware
constant-diff guards, exact small-n Wilcoxon signed-rank test (with/without ties), and
asymptotic large-n Wilcoxon signed-rank test.
"""

from __future__ import annotations

import math
import unittest

from cloud_resource_allocation.core import stats


class TestCoreStats(unittest.TestCase):
    """Comprehensive unit tests for cloud_resource_allocation.core.stats."""

    def test_descriptive_stats(self) -> None:
        self.assertEqual(stats.calculate_mean([]), 0.0)
        self.assertEqual(stats.calculate_sample_std([]), 0.0)
        self.assertEqual(stats.calculate_sample_std([7.5]), 0.0)
        self.assertAlmostEqual(stats.calculate_mean([10.0, 20.0, 30.0]), 20.0, places=9)
        self.assertAlmostEqual(stats.calculate_sample_std([10.0, 20.0, 30.0]), 10.0, places=9)

    def test_t_distribution_boundaries(self) -> None:
        self.assertEqual(stats.t_distribution_two_tailed_p(0.0, 10), 1.0)
        self.assertEqual(stats.t_distribution_two_tailed_p(2.0, 0), 1.0)
        self.assertEqual(stats.t_distribution_two_tailed_p(math.inf, 10), 0.0)
        self.assertEqual(stats.t_distribution_two_tailed_p(-math.inf, 10), 0.0)
        with self.assertRaises(ValueError):
            stats.t_distribution_two_tailed_p(math.nan, 10)

    def test_paired_t_test_alias_and_scale_aware_guard(self) -> None:
        self.assertIs(stats.paired_t_test, stats.paired_student_t_test)

        # Empty / single sample
        res0 = stats.paired_t_test([], [])
        self.assertEqual(res0["n"], 0)
        self.assertEqual(res0["p_value"], 1.0)

        res1 = stats.paired_t_test([5.0], [1.0])
        self.assertEqual(res1["n"], 1)
        self.assertEqual(res1["p_value"], 1.0)

        # Identical samples
        res_eq = stats.paired_t_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(res_eq["t_stat"], 0.0)
        self.assertEqual(res_eq["p_value"], 1.0)
        self.assertFalse(res_eq["significant_p05"])

        # Constant positive difference at large scale (float representation noise safe)
        res_large = stats.paired_t_test([1e9 + 5.0, 2e9 + 5.0, 3e9 + 5.0, 4e9 + 5.0], [1e9, 2e9, 3e9, 4e9])
        self.assertGreater(res_large["t_stat"], 1e6)
        self.assertEqual(res_large["p_value"], 0.0)
        self.assertTrue(res_large["significant_p01"])

        # Constant negative difference
        res_neg = stats.paired_t_test([1.0, 1.0, 1.0], [4.0, 4.0, 4.0])
        self.assertLess(res_neg["t_stat"], -1e6)
        self.assertEqual(res_neg["p_value"], 0.0)

    def test_wilcoxon_exact_small_n_with_and_without_ties_and_asymptotic(self) -> None:
        # Zero effective differences
        w0 = stats.wilcoxon_signed_rank_test([2.0, 3.0], [2.0, 3.0])
        self.assertEqual(w0["n_effective"], 0)
        self.assertEqual(w0["p_value"], 1.0)

        # n_r = 1: exact p = 2 / 2^1 = 1.0
        w1 = stats.wilcoxon_signed_rank_test([1.0, 5.0], [1.0, 2.0])
        self.assertEqual(w1["n_effective"], 1)
        self.assertAlmostEqual(w1["p_value"], 1.0, places=6)

        # n_r = 4 with all ties (equal non-zero diffs): ranks all 2.5, total_2=20, obs_2=0 -> 2/16 = 0.125
        w4_ties = stats.wilcoxon_signed_rank_test([2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(w4_ties["n_effective"], 4)
        self.assertAlmostEqual(w4_ties["p_value"], 2.0 / 16.0, places=6)
        self.assertFalse(w4_ties["significant_p05"])

        # n_r = 6 without ties: 2 / 64 = 0.03125
        w6 = stats.wilcoxon_signed_rank_test([1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12])
        self.assertEqual(w6["n_effective"], 6)
        self.assertAlmostEqual(w6["p_value"], 2.0 / 64.0, places=6)
        self.assertTrue(w6["significant_p05"])

        # n_r = 15 asymptotic with all tied differences
        w15_ties = stats.wilcoxon_signed_rank_test([10.0] * 15, [5.0] * 15)
        self.assertEqual(w15_ties["n_effective"], 15)
        self.assertLess(w15_ties["p_value"], 0.01)
        self.assertTrue(w15_ties["significant_p05"])


if __name__ == "__main__":
    unittest.main()
