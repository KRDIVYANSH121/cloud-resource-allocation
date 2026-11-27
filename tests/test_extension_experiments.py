"""
Unit and Integration Tests for Milestone 2: Advanced-Tier Extension Experiments.
Verifies generator enhancements, statistical significance calculations,
experiment benchmark execution, CSV/JSON schema validity, and CLI integration.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from cloud_resource_allocation.core import stats as core_stats
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
    generate_inverse_strongly_correlated,
    generate_strongly_correlated,
    generate_weakly_correlated,
    generate_uncorrelated,
    generate_subset_sum,
)
from cloud_resource_allocation.track_b.generators import (
    generate_interval_instance,
    generate_uniform_intervals,
    generate_pareto_intervals,
    generate_correlated_intervals,
)
from benchmarks.run_extension_experiments import (
    calculate_mean,
    calculate_sample_std,
    t_distribution_two_tailed_p,
    paired_student_t_test,
    paired_t_test,
    wilcoxon_signed_rank_test,
    run_all_experiments,
    parse_seeds_arg,
    TRACK_B_GREEDY_RULES,
    DEFAULT_SEEDS,
    QUICK_SEEDS,
)


class TestExtensionGenerators(unittest.TestCase):
    """Test suite for generator suite enhancements."""

    def test_inverse_strongly_correlated_properties(self) -> None:
        """Verifies v_i ~ U[1, R] and w_i = v_i + K for inverse strongly correlated instances."""
        r_range = 100
        offset = 10
        inst = generate_knapsack_instance(
            n=50,
            distribution="inverse_strongly_correlated",
            r_range=r_range,
            offset=offset,
            seed=42,
        )
        self.assertEqual(len(inst.requests), 50)
        self.assertGreater(inst.capacity, 0)

        for req in inst.requests:
            # Value is float representation of integer in [1, r_range]
            self.assertGreaterEqual(req.value, 1.0)
            self.assertLessEqual(req.value, float(r_range))
            # Demand is value + offset
            expected_demand = int(req.value) + offset
            self.assertEqual(req.demand, expected_demand)
            # Density v/w is strictly less than 1.0
            self.assertLess(req.value / req.demand, 1.0)

    def test_inverse_strongly_correlated_aliases(self) -> None:
        """Verifies that all distribution string aliases work identically."""
        seed = 999
        inst1 = generate_knapsack_instance(n=20, distribution="inverse_strongly_correlated", seed=seed)
        inst2 = generate_knapsack_instance(n=20, distribution="inverse-strongly-correlated", seed=seed)
        inst3 = generate_knapsack_instance(n=20, distribution="inverse_strong", seed=seed)
        inst4 = generate_inverse_strongly_correlated(n=20, seed=seed)

        self.assertEqual(inst1.capacity, inst2.capacity)
        self.assertEqual(inst1.capacity, inst3.capacity)
        self.assertEqual(inst1.capacity, inst4.capacity)

        for r1, r2, r3, r4 in zip(inst1.requests, inst2.requests, inst3.requests, inst4.requests):
            self.assertEqual(r1.demand, r2.demand)
            self.assertEqual(r1.value, r2.value)
            self.assertEqual(r1.demand, r3.demand)
            self.assertEqual(r1.value, r3.value)
            self.assertEqual(r1.demand, r4.demand)
            self.assertEqual(r1.value, r4.value)

    def test_track_a_all_distributions_determinism(self) -> None:
        """All 5 Martello-Toth & Pisinger distributions must be deterministic under SeedManager."""
        distributions = [
            "uncorrelated",
            "weakly_correlated",
            "strongly_correlated",
            "inverse_strongly_correlated",
            "subset_sum",
        ]
        for dist in distributions:
            for seed in [42, 137, 2024]:
                inst_a = generate_knapsack_instance(n=25, distribution=dist, seed=seed)
                inst_b = generate_knapsack_instance(n=25, distribution=dist, seed=seed)
                self.assertEqual(inst_a.capacity, inst_b.capacity)
                for r_a, r_b in zip(inst_a.requests, inst_b.requests):
                    self.assertEqual(r_a.demand, r_b.demand)
                    self.assertEqual(r_a.value, r_b.value)

    def test_track_b_workloads_validity_and_determinism(self) -> None:
        """Track B generators ('uniform', 'bursty', 'pareto', 'correlated') produce valid intervals and are deterministic."""
        workloads = ["uniform", "bursty", "pareto", "burst", "correlated"]
        for wl in workloads:
            for seed in [42, 777]:
                inst1 = generate_interval_instance(n=30, distribution=wl, seed=seed)
                inst2 = generate_interval_instance(n=30, distribution=wl, seed=seed)

                self.assertEqual(len(inst1.jobs), 30)
                for j1, j2 in zip(inst1.jobs, inst2.jobs):
                    self.assertEqual(j1.start, j2.start)
                    self.assertEqual(j1.finish, j2.finish)
                    self.assertEqual(j1.weight, j2.weight)
                    # Validity check: start < finish, weight > 0
                    self.assertLess(j1.start, j1.finish)
                    self.assertGreater(j1.weight, 0.0)


class TestStatisticalCalculations(unittest.TestCase):
    """Test suite for pure-Python statistical significance testing utilities."""

    def test_mean_and_sample_std(self) -> None:
        """Verifies mean and sample standard deviation against known values."""
        data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        # sum = 40, mean = 5.0
        self.assertAlmostEqual(calculate_mean(data), 5.0, places=6)
        # sample variance = 32 / 7 = 4.571428..., std = 2.1380899...
        self.assertAlmostEqual(calculate_sample_std(data), 2.1380899, places=5)

    def test_mean_and_std_edge_cases(self) -> None:
        """Empty and single-element edge cases return 0.0."""
        self.assertEqual(calculate_mean([]), 0.0)
        self.assertEqual(calculate_sample_std([]), 0.0)
        self.assertEqual(calculate_sample_std([42.0]), 0.0)

    def test_paired_student_t_test_identical_samples(self) -> None:
        """Identical paired samples produce t_stat = 0.0 and p_value = 1.0."""
        s1 = [1.0, 2.0, 3.0, 4.0, 5.0]
        s2 = [1.0, 2.0, 3.0, 4.0, 5.0]
        res = paired_student_t_test(s1, s2)
        self.assertEqual(res["mean_diff"], 0.0)
        self.assertEqual(res["t_stat"], 0.0)
        self.assertEqual(res["p_value"], 1.0)
        self.assertFalse(res["significant_p05"])

    def test_paired_student_t_test_significant_difference(self) -> None:
        """Samples with consistent positive differences produce high t_stat and p < 0.05."""
        s1 = [10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 11.0, 13.0, 12.0, 15.0]
        s2 = [2.0, 3.0, 2.5, 3.0, 2.0, 3.5, 2.0, 3.0, 2.5, 3.0]
        res = paired_student_t_test(s1, s2)
        self.assertGreater(res["mean_diff"], 8.0)
        self.assertGreater(res["t_stat"], 10.0)
        self.assertLess(res["p_value"], 0.001)
        self.assertTrue(res["significant_p05"])
        self.assertTrue(res["significant_p01"])

    def test_t_distribution_known_critical_values(self) -> None:
        """Verifies t-distribution p-value calculation against standard statistical tables."""
        # df=9, t=2.262 yields two-tailed p ~ 0.05
        p1 = t_distribution_two_tailed_p(2.262157, 9)
        self.assertAlmostEqual(p1, 0.05, places=3)
        # df=9, t=3.250 yields two-tailed p ~ 0.01
        p2 = t_distribution_two_tailed_p(3.249836, 9)
        self.assertAlmostEqual(p2, 0.01, places=3)

    def test_wilcoxon_signed_rank_test(self) -> None:
        """Wilcoxon test detects significant shift between paired samples."""
        s1 = [10.0, 12.0, 11.0, 13.0, 12.0, 14.0, 11.0, 13.0, 12.0, 15.0]
        s2 = [2.0, 3.0, 2.5, 3.0, 2.0, 3.5, 2.0, 3.0, 2.5, 3.0]
        # Verify Wilcoxon test detects significant shift between paired samples
        res = wilcoxon_signed_rank_test(s1, s2)
        self.assertEqual(res["w_stat"], 0.0)  # All differences strictly positive
        self.assertLess(res["p_value"], 0.01)
        self.assertTrue(res["significant_p05"])

    def test_core_stats_alias_constant_diff_and_exact_small_n_wilcoxon(self) -> None:
        """Verifies core.stats alias, scale-aware constant-diff guard, and exact 2^n Wilcoxon."""
        self.assertIs(core_stats.paired_t_test, core_stats.paired_student_t_test)
        self.assertIs(paired_t_test, paired_student_t_test)

        # Constant non-zero diffs: non-zero finite t_stat and p_value == 0.0
        res_const = core_stats.paired_t_test([10.0, 10.0, 10.0, 10.0], [5.0, 5.0, 5.0, 5.0])
        self.assertGreater(res_const["t_stat"], 1e6)
        self.assertEqual(res_const["p_value"], 0.0)
        self.assertTrue(res_const["significant_p05"])

        # n <= 1
        res_single = core_stats.paired_t_test([1.0], [2.0])
        self.assertEqual(res_single["p_value"], 1.0)
        self.assertEqual(res_single["t_stat"], 0.0)

        # Exact Wilcoxon for nr=0, nr=5 (2/32=0.0625), nr=6 (2/64=0.03125), and nr>=15 asymptotic
        w0 = core_stats.wilcoxon_signed_rank_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(w0["n_effective"], 0)
        self.assertEqual(w0["p_value"], 1.0)

        w5 = core_stats.wilcoxon_signed_rank_test([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0])
        self.assertEqual(w5["n_effective"], 5)
        self.assertAlmostEqual(w5["p_value"], 2.0 / 32.0, places=6)
        self.assertFalse(w5["significant_p05"])

        w6 = core_stats.wilcoxon_signed_rank_test([1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12])
        self.assertEqual(w6["n_effective"], 6)
        self.assertAlmostEqual(w6["p_value"], 2.0 / 64.0, places=6)
        self.assertTrue(w6["significant_p05"])

        w16 = core_stats.wilcoxon_signed_rank_test(list(range(1, 17)), [x + 2.0 for x in range(1, 17)])
        self.assertEqual(w16["n_effective"], 16)
        self.assertLess(w16["p_value"], 0.001)
        self.assertTrue(w16["significant_p05"])


class TestExperimentExecutionAndArtifacts(unittest.TestCase):
    """Integration test suite for extension experiments execution and artifact generation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="cloud_alloc_test_exp_")

    def tearDown(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_run_quick_experiments_generates_valid_artifacts(self) -> None:
        """Running with quick=True creates all 4 required artifacts with valid headers and data."""
        summary = run_all_experiments(
            track="both",
            seeds=[42, 137],
            quick=True,
            output_dir=self.temp_dir,
        )

        corr_csv = os.path.join(self.temp_dir, "track_a_correlation_gaps.csv")
        cap_csv = os.path.join(self.temp_dir, "track_a_capacity_scaling.csv")
        tb_csv = os.path.join(self.temp_dir, "track_b_greedy_match_rates.csv")
        sum_json = os.path.join(self.temp_dir, "summary_statistics.json")

        for path in [corr_csv, cap_csv, tb_csv, sum_json]:
            self.assertTrue(os.path.isfile(path), f"File {path} must exist.")
            self.assertGreater(os.path.getsize(path), 0, f"File {path} must not be empty.")

        # Verify Track A Correlation CSV headers and rows
        with open(corr_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            required_a_headers = [
                "seed", "distribution", "n", "capacity_ratio", "capacity", "algorithm",
                "total_value", "opt_value", "abs_gap", "pct_gap", "approx_ratio",
                "exact_match", "total_demand", "admitted_count", "execution_time_ns",
            ]
            for h in required_a_headers:
                self.assertIn(h, headers)

            rows = list(reader)
            self.assertGreater(len(rows), 0)
            # Verify mathematical invariants
            for r in rows:
                algo = r["algorithm"]
                val = float(r["total_value"])
                opt = float(r["opt_value"])
                ratio = float(r["approx_ratio"])
                if algo == "modified_greedy":
                    self.assertGreaterEqual(val, 0.4999 * opt, "Modified greedy must be >= 0.5 * OPT")
                    self.assertLessEqual(val, opt + 1e-6)
                elif algo == "fractional":
                    self.assertGreaterEqual(val, opt - 1e-6, "Fractional LP must be upper bound")

        # Verify Track B Greedy Match CSV headers and rows
        with open(tb_csv, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            required_b_headers = [
                "seed", "workload", "n", "algorithm", "total_weight", "opt_weight",
                "weight_gap", "pct_gap", "weight_ratio", "exact_match",
                "num_selected", "execution_time_ns",
            ]
            for h in required_b_headers:
                self.assertIn(h, headers)

            rows = list(reader)
            self.assertGreater(len(rows), 0)
            for r in rows:
                algo = r["algorithm"]
                wt = float(r["total_weight"])
                opt_wt = float(r["opt_weight"])
                self.assertLessEqual(wt, opt_wt + 1e-6, "Heuristic weight cannot exceed DP optimum")

        # Verify Summary JSON structure
        with open(sum_json, encoding="utf-8") as f:
            data = json.load(f)
            self.assertIn("metadata", data)
            self.assertIn("track_a_correlation_summary", data)
            self.assertIn("track_a_capacity_scaling_summary", data)
            self.assertIn("track_a_significance_tests", data)
            self.assertIn("track_b_greedy_summary", data)
            self.assertIn("track_b_significance_tests", data)

    def test_determinism_across_repeated_runs(self) -> None:
        """Running experiments twice with identical seeds produces byte-identical CSV data."""
        dir1 = os.path.join(self.temp_dir, "run1")
        dir2 = os.path.join(self.temp_dir, "run2")

        run_all_experiments(track="both", seeds=[42], quick=True, output_dir=dir1)
        run_all_experiments(track="both", seeds=[42], quick=True, output_dir=dir2)

        for filename in ["track_a_correlation_gaps.csv", "track_a_capacity_scaling.csv", "track_b_greedy_match_rates.csv"]:
            p1 = os.path.join(dir1, filename)
            p2 = os.path.join(dir2, filename)

            with open(p1, "r", encoding="utf-8") as f1, open(p2, "r", encoding="utf-8") as f2:
                rows1 = [row for row in csv.reader(f1)]
                rows2 = [row for row in csv.reader(f2)]
                self.assertEqual(len(rows1), len(rows2))
                # Compare all algorithmic values (excluding timing column which is dynamic)
                for r1, r2 in zip(rows1, rows2):
                    self.assertEqual(r1[:-1], r2[:-1])


class TestCLIExperimentSubcommand(unittest.TestCase):
    """End-to-End CLI invocation tests for 'experiment' subcommand."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="cloud_alloc_test_cli_exp_")

    def tearDown(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_cli_experiment_subcommand_execution(self) -> None:
        """'cloud-alloc experiment --quick' executes successfully with exit code 0."""
        cmd = [
            sys.executable,
            "-m",
            "cloud_resource_allocation.cli",
            "experiment",
            "--quick",
            "--output-dir",
            self.temp_dir,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"CLI experiment failed: {proc.stderr}")
        self.assertIn("Extension Experiments", proc.stdout)

        # Confirm artifacts exist
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "track_a_correlation_gaps.csv")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "track_b_greedy_match_rates.csv")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "summary_statistics.json")))

    def test_cli_experiment_track_filtering(self) -> None:
        """'cloud-alloc experiment --track a' executes only Track A."""
        track_a_dir = os.path.join(self.temp_dir, "track_a_only")
        cmd = [
            sys.executable,
            "-m",
            "cloud_resource_allocation.cli",
            "experiment",
            "--track",
            "a",
            "--quick",
            "--output-dir",
            track_a_dir,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(os.path.exists(os.path.join(track_a_dir, "track_a_correlation_gaps.csv")))
        self.assertFalse(os.path.exists(os.path.join(track_a_dir, "track_b_greedy_match_rates.csv")))

    def test_density_rule_seed_parsing_and_scaling_script_cli(self) -> None:
        """Verifies density in TRACK_B_GREEDY_RULES, parse_seeds_arg, and scaling runner argparse."""
        self.assertIn("density", TRACK_B_GREEDY_RULES)

        seeds_15 = parse_seeds_arg("15")
        self.assertIsNotNone(seeds_15)
        self.assertEqual(len(seeds_15), 15)
        self.assertEqual(len(set(seeds_15)), 15)

        self.assertEqual(parse_seeds_arg("42, 137"), [42, 137])
        for bad in ("0", "-3", "abc", "", "42,"):
            with self.assertRaises(ValueError):
                parse_seeds_arg(bad)

        proc_help = subprocess.run(
            [sys.executable, "benchmarks/run_scaling_benchmarks.py", "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_help.returncode, 0, proc_help.stderr)
        self.assertIn("--output-dir", proc_help.stdout)

        proc_bad = subprocess.run(
            [sys.executable, "benchmarks/run_scaling_benchmarks.py", "--trials", "0"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
