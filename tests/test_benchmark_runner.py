"""
Unit and Integration Tests for Benchmark Runner Engine (Milestone 3).
Verifies nanosecond timing, GC isolation, regression curve fitting (linear, power law, exponential),
statistical aggregation, and JSON/CSV persistence.
"""

from __future__ import annotations
import csv
import math
import os
import shutil
import tempfile
import unittest

from cloud_resource_allocation.core.benchmark_runner import (
    fit_linear_scale,
    fit_affine_scale,
    fit_power_law,
    fit_exponential,
    measure_execution_time,
    aggregate_measurements,
    ScalingBenchmarkSuite,
    BenchmarkMeasurement,
    CurveFitResult,
)


class TestBenchmarkRunner(unittest.TestCase):
    """Test suite for high-precision benchmarking and curve fitting."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_fit_linear_scale(self) -> None:
        """Linear fit y = c * x recovers exact slope and R2=1.0 for perfect line."""
        x_vals = [10.0, 20.0, 30.0, 40.0, 50.0]
        y_vals = [2.5 * x for x in x_vals]
        c, r2, rmse = fit_linear_scale(x_vals, y_vals)
        self.assertAlmostEqual(c, 2.5, places=4)
        self.assertAlmostEqual(r2, 1.0, places=4)
        self.assertAlmostEqual(rmse, 0.0, places=4)

    def test_fit_power_law(self) -> None:
        """Power law fit y = a * x^k recovers exponent k and scaling factor a."""
        x_vals = [10.0, 20.0, 50.0, 100.0, 200.0]
        k_true = 1.5
        a_true = 0.02
        y_vals = [a_true * (x ** k_true) for x in x_vals]
        a, k, r2, rmse = fit_power_law(x_vals, y_vals)
        self.assertAlmostEqual(k, k_true, places=3)
        self.assertAlmostEqual(a, a_true, places=3)
        self.assertGreater(r2, 0.999)

    def test_fit_exponential(self) -> None:
        """Exponential fit y = a * 2^(k*x) recovers growth parameter."""
        x_vals = [5.0, 6.0, 7.0, 8.0, 9.0]
        k_true = 1.0
        a_true = 0.005
        y_vals = [a_true * (2 ** (k_true * x)) for x in x_vals]
        a, k, r2, rmse = fit_exponential(x_vals, y_vals)
        self.assertAlmostEqual(k, k_true, places=3)
        self.assertAlmostEqual(a, a_true, places=3)
        self.assertGreater(r2, 0.999)

    def test_measure_execution_time(self) -> None:
        """measure_execution_time executes warmup and returns non-negative nanoseconds."""
        counter = {"runs": 0}

        def dummy_job():
            counter["runs"] += 1
            return sum(i * i for i in range(1000))

        timings, last_val = measure_execution_time(dummy_job, warmup_runs=2, timed_trials=3)
        # Total runs = 2 warmup + 3 timed
        self.assertEqual(counter["runs"], 5)
        self.assertEqual(len(timings), 3)
        for t in timings:
            self.assertGreater(t, 0)
        self.assertIsInstance(last_val, int)

    def test_aggregate_measurements(self) -> None:
        """aggregate_measurements computes exact mean, standard deviation, and gap %."""
        timings = [1_000_000, 2_000_000, 3_000_000]  # 1ms, 2ms, 3ms
        m = aggregate_measurements(
            param_name="n",
            param_val=10.0,
            timings_ns=timings,
            obj_val=90.0,
            opt_val=100.0,
        )
        self.assertEqual(m.runs, 3)
        self.assertEqual(m.mean_ns, 2_000_000.0)
        self.assertAlmostEqual(m.mean_ms, 2.0, places=3)
        self.assertAlmostEqual(m.optimality_gap_pct, 10.0, places=3)

    def test_micro_benchmark_suite(self) -> None:
        """Suite executes small sweeps and persists valid JSON and CSV outputs."""
        suite = ScalingBenchmarkSuite(base_seed=123, trials=2, warmup=1)
        res_bf = suite.run_bruteforce_scaling([5, 6])
        self.assertEqual(len(res_bf["measurements"]), 2)
        self.assertIn("curve_fit", res_bf)

        suite.results = {"benchmarks": {"bruteforce_scaling": res_bf}}
        json_path, csv_path = suite.save_results(self.temp_dir)

        self.assertTrue(os.path.exists(json_path))
        self.assertTrue(os.path.exists(csv_path))
        self.assertGreater(os.path.getsize(json_path), 50)
        self.assertGreater(os.path.getsize(csv_path), 50)

    def test_fit_affine_scale(self) -> None:
        """Affine fit y = c * x + b recovers slope, intercept, R2, and RMSE."""
        x_vals = [10.0, 20.0, 30.0, 40.0]
        y_vals = [2.5 * x + 10.0 for x in x_vals]
        c, b, r2, rmse = fit_affine_scale(x_vals, y_vals)
        self.assertAlmostEqual(c, 2.5, places=6)
        self.assertAlmostEqual(b, 10.0, places=6)
        self.assertAlmostEqual(r2, 1.0, places=6)
        self.assertAlmostEqual(rmse, 0.0, places=6)

        c1, b1, r2_1, rmse_1 = fit_affine_scale([5.0], [12.0])
        self.assertEqual(c1, 0.0)
        self.assertEqual(b1, 12.0)
        self.assertEqual(r2_1, 1.0)
        self.assertEqual(rmse_1, 0.0)

    def test_extended_sweeps_and_full_csv_export(self) -> None:
        """Verifies affine diagnostics, 5th distribution, Pareto solvers, Track B sweeps, and full CSV export."""
        suite = ScalingBenchmarkSuite(base_seed=42, trials=2, warmup=0)
        dp_n = suite.run_dp_scaling_vs_n([20, 40], fixed_w=100)
        self.assertIn("affine_diagnostics", dp_n["curve_fit"])
        self.assertIsNotNone(dp_n["curve_fit"]["affine_diagnostics"])

        gap_sweep = suite.run_distribution_gap_sweep()
        self.assertIn("inverse-strongly-correlated", gap_sweep["distributions"])
        sample_dist = gap_sweep["distributions"]["inverse-strongly-correlated"]
        self.assertIn("value_greedy_gap_pct", sample_dist)
        self.assertIn("weight_greedy_gap_pct", sample_dist)

        alpha_sweep = suite.run_capacity_alpha_sweep()
        self.assertIn("inverse-strongly-correlated", alpha_sweep["data"])

        pareto = suite.run_pareto_sweep(n=20)
        algo_names = {p["algorithm"] for p in pareto["points"]}
        for expected in (
            "Fractional LP (Upper Bound)",
            "Modified Greedy",
            "Density Greedy",
            "Value Greedy",
            "Weight Greedy",
            "FPTAS (eps=0.1)",
            "Branch & Bound",
            "0/1 Knapsack DP (1D)",
            "0/1 Knapsack DP (2D)",
        ):
            self.assertIn(expected, algo_names)

        tb_part = suite.run_track_b_partitioning_scaling_vs_n([20, 40])
        self.assertIsNotNone(tb_part["curve_fit"]["affine_diagnostics"])

        tb_match = suite.run_track_b_greedy_match_sweep(n=20)
        self.assertIn("density", tb_match["workloads"]["uniform"])
        self.assertIn("uniform_unweighted", tb_match["workloads"])

        suite.results = {
            "metadata": {"base_seed": 42, "trials": 2, "warmup_runs": 0},
            "benchmarks": {
                "dp_scaling_vs_n": dp_n,
                "track_b_partitioning_scaling_vs_n": tb_part,
                "track_b_greedy_match_sweep": tb_match,
                "distribution_gap_sweep": gap_sweep,
                "capacity_alpha_sweep": alpha_sweep,
                "pareto_sweep": pareto,
            },
        }
        _, csv_path = suite.save_results(self.temp_dir)
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        exported_sections = {r["benchmark_name"] for r in rows}
        for sec in (
            "dp_scaling_vs_n",
            "track_b_partitioning_scaling_vs_n",
            "track_b_greedy_match_sweep",
            "distribution_gap_sweep",
            "capacity_alpha_sweep",
            "pareto_sweep",
        ):
            self.assertIn(sec, exported_sections)

    def test_suite_validation_and_degenerate_affine_fit(self) -> None:
        """ScalingBenchmarkSuite rejects invalid trials/warmup; fit_affine_scale handles constant x."""
        for bad_kwargs in ({"trials": 0}, {"trials": -2}, {"trials": True}, {"warmup": -1}, {"warmup": True}):
            with self.assertRaises(ValueError):
                ScalingBenchmarkSuite(**bad_kwargs)  # type: ignore[arg-type]

        c, b, r2, rmse = fit_affine_scale([5.0, 5.0, 5.0], [2.0, 4.0, 6.0])
        self.assertEqual(c, 0.0)
        self.assertAlmostEqual(b, 4.0, places=6)
        self.assertEqual(r2, 0.0)
        self.assertGreater(rmse, 0.0)


if __name__ == "__main__":
    unittest.main()
