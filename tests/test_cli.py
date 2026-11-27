"""
End-to-End CLI Invocation Tests.
Executes the CLI harness via subprocess and verifies exit codes, stdout formatting, and JSON schemas.
"""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from cloud_resource_allocation import cli


class TestCLI(unittest.TestCase):
    """Integration test suite for the unified CLI harness."""

    def tearDown(self) -> None:
        """Clean up temporary test output directories."""
        for path in ["data/test_cli_benchmarks", "paper/test_cli_figures"]:
            if os.path.exists(path):
                shutil.rmtree(path, ignore_errors=True)

    def run_cli(self, args: list[str]) -> subprocess.CompletedProcess:
        """Executes the CLI with the current python interpreter."""
        cmd = [sys.executable, "-m", "cloud_resource_allocation.cli"] + args
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )

    def test_cli_help(self) -> None:
        """CLI --help exits with 0 and prints usage."""
        proc = self.run_cli(["--help"])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("usage: cloud-alloc", proc.stdout)
        self.assertIn("track-a", proc.stdout)
        self.assertIn("track-b", proc.stdout)
        self.assertIn("verify", proc.stdout)

    def test_track_a_text(self) -> None:
        """track-a command in text format exits with 0 and outputs summary."""
        proc = self.run_cli([
            "track-a",
            "--algorithm", "dp",
            "--n", "15",
            "--capacity", "150",
            "--distribution", "weakly-correlated",
            "--seed", "42",
        ])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Track A: Spatial Capacity Packing", proc.stdout)
        self.assertIn("Host Capacity:    150", proc.stdout)
        self.assertIn("Exact Solution:   True", proc.stdout)

    def test_track_a_json(self) -> None:
        """track-a command in JSON format outputs valid parseable JSON."""
        proc = self.run_cli([
            "track-a",
            "--algorithm", "modified-greedy",
            "--n", "20",
            "--format", "json",
            "--seed", "99",
        ])
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["track"], "A")
        self.assertEqual(data["algorithm"], "modified-greedy")
        self.assertEqual(data["n"], 20)
        self.assertIn("total_demand", data)
        self.assertIn("total_value", data)
        self.assertIsInstance(data["selected_ids"], list)

    def test_track_b_text(self) -> None:
        """track-b command in text format exits with 0 and outputs summary."""
        proc = self.run_cli([
            "track-b",
            "--algorithm", "dp",
            "--n", "15",
            "--distribution", "uniform",
            "--seed", "42",
        ])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Track B: Temporal Conflict Scheduling", proc.stdout)
        self.assertIn("Total Jobs (n):   15", proc.stdout)
        self.assertIn("Exact Solution:   True", proc.stdout)

    def test_track_b_partitioning_json(self) -> None:
        """track-b partitioning command in JSON format outputs valid allocation mapping."""
        proc = self.run_cli([
            "track-b",
            "--algorithm", "partitioning",
            "--n", "25",
            "--format", "json",
            "--seed", "42",
        ])
        self.assertEqual(proc.returncode, 0)
        data = json.loads(proc.stdout)
        self.assertEqual(data["track"], "B")
        self.assertEqual(data["algorithm"], "partitioning")
        self.assertGreater(data["machines_required"], 0)
        self.assertIn("allocations", data)

    def test_verify_command(self) -> None:
        """verify command executes automated brute-force oracle verification suite."""
        proc = self.run_cli([
            "verify",
            "--track", "both",
            "--instances", "3",
            "--max-n", "8",
            "--seed", "42",
        ])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("ALL ORACLE & INVARIANT VERIFICATION CHECKS PASSED SUCCESSFULLY", proc.stdout)

    def test_benchmark_command(self) -> None:
        """benchmark command runs quick benchmark sweep and exits 0."""
        proc = self.run_cli([
            "benchmark",
            "--suite", "bruteforce",
            "--sizes", "5", "6",
            "--trials", "2",
            "--warmup", "1",
            "--output", "data/test_cli_benchmarks",
        ])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Benchmark results successfully saved", proc.stdout)

    def test_plot_command(self) -> None:
        """plot command renders publication figures from saved benchmark data."""
        proc = self.run_cli([
            "plot",
            "--input", "data/benchmarks/scaling_benchmarks.json",
            "--output-dir", "paper/test_cli_figures",
        ])
        self.assertEqual(proc.returncode, 0)
        self.assertIn("Publication Figures Successfully Exported", proc.stdout)

    def test_plot_missing_file_error(self) -> None:
        """plot command outputs error when benchmark input file does not exist."""
        proc = self.run_cli([
            "plot",
            "--input", "data/nonexistent_file.json",
        ])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Error: Benchmark input file not found", proc.stderr)

    def test_invalid_subcommand(self) -> None:
        """Invalid subcommand exits with non-zero exit code."""
        proc = self.run_cli(["invalid-command"])
        self.assertNotEqual(proc.returncode, 0)

    def test_track_a_new_solvers_all_and_input_file(self) -> None:
        """track-a supports fptas, branch-and-bound, all, and --input-file."""
        for algo in ("fptas", "branch-and-bound", "all"):
            proc = self.run_cli([
                "track-a", "--algorithm", algo, "--n", "8", "--capacity", "50",
                "--seed", "42", "--format", "json",
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["track"], "A")
            self.assertEqual(data["algorithm"], algo)
            if algo == "all":
                self.assertIn("fptas", data["results"])
                self.assertIn("branch-and-bound", data["results"])
                self.assertIn("brute-force", data["results"])

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, "knapsack.json")
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump({
                    "capacity": 8,
                    "requests": [
                        {"id": 1, "demand": 2, "value": 3.0},
                        {"id": 2, "demand": 3, "value": 4.0},
                        {"id": 3, "demand": 5, "value": 8.0},
                    ],
                }, f)
            proc_in = self.run_cli([
                "track-a", "--input-file", in_path, "--algorithm", "dp", "--format", "json",
            ])
            self.assertEqual(proc_in.returncode, 0, proc_in.stderr)
            res = json.loads(proc_in.stdout)
            self.assertEqual(res["n"], 3)
            self.assertAlmostEqual(res["total_value"], 12.0, places=4)

            proc_missing = self.run_cli(["track-a", "--input-file", os.path.join(tmpdir, "missing.json")])
            self.assertNotEqual(proc_missing.returncode, 0)
            self.assertNotIn("Traceback", proc_missing.stderr)

    def test_track_b_rule_all_partitioning_and_input_file(self) -> None:
        """track-b exposes rule in JSON, detailed partitioning metrics, all, and --input-file."""
        proc_g = self.run_cli([
            "track-b", "--algorithm", "greedy", "--rule", "mwf",
            "--n", "10", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(proc_g.returncode, 0, proc_g.stderr)
        data_g = json.loads(proc_g.stdout)
        self.assertEqual(data_g["rule"], "mwf")

        proc_p = self.run_cli([
            "track-b", "--algorithm", "partitioning", "--n", "15", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(proc_p.returncode, 0, proc_p.stderr)
        data_p = json.loads(proc_p.stdout)
        self.assertIn("max_concurrency", data_p)
        self.assertIn("utilization", data_p)
        self.assertEqual(data_p["num_machines"], data_p["machines_required"])

        proc_all = self.run_cli([
            "track-b", "--algorithm", "all", "--n", "8", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(proc_all.returncode, 0, proc_all.stderr)
        data_all = json.loads(proc_all.stdout)
        self.assertIn("density", data_all["results"])
        self.assertIn("partitioning", data_all)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, "intervals.json")
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump({
                    "jobs": [
                        {"id": 1, "start": 0.0, "finish": 2.0, "weight": 5.0},
                        {"id": 2, "start": 1.0, "finish": 3.0, "weight": 4.0},
                        {"id": 3, "start": 2.0, "finish": 4.0, "weight": 6.0},
                    ]
                }, f)
            proc_in = self.run_cli([
                "track-b", "--input-file", in_path, "--algorithm", "dp", "--format", "json",
            ])
            self.assertEqual(proc_in.returncode, 0, proc_in.stderr)
            res = json.loads(proc_in.stdout)
            self.assertAlmostEqual(res["total_weight"], 11.0, places=4)

    def test_verify_detects_oracle_failure_and_rejects_bad_bounds(self) -> None:
        """verify must fail when OracleVerifier returns passed=False and reject n<=0 or n>20."""
        fake_report = {"passed": False, "errors": ["Injected DP mismatch"], "details": {}}
        args = cli.build_parser().parse_args(["verify", "--track", "a", "--instances", "1", "--n", "5"])
        buf = io.StringIO()
        with mock.patch.object(cli.OracleVerifier, "verify_track_a", return_value=fake_report):
            with mock.patch.object(sys, "stdout", buf):
                rc = cli.run_verify(args)
        out = buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("[Track A] FAIL:", out)
        self.assertNotIn("[Track A] PASS:", out)
        self.assertIn("Injected DP mismatch", out)

        for bad_args in (
            ["verify", "--n", "0"],
            ["verify", "--max-n", "0"],
            ["verify", "--instances", "0"],
            ["verify", "--n", "21", "--instances", "1"],
            ["verify", "--max-n", "25", "--instances", "1"],
        ):
            proc = self.run_cli(bad_args)
            self.assertNotEqual(proc.returncode, 0, f"Expected failure for {bad_args}")
            self.assertNotIn("ZeroDivisionError", proc.stderr)

    def test_compare_and_serve_and_validation(self) -> None:
        """compare outputs JSON; serve validates port; benchmark/experiment reject bad args."""
        proc_cmp = self.run_cli(["compare", "--n", "8", "--seed", "42", "--format", "json"])
        self.assertEqual(proc_cmp.returncode, 0, proc_cmp.stderr)
        cmp_data = json.loads(proc_cmp.stdout)
        self.assertIn("track_a", cmp_data)
        self.assertIn("track_b", cmp_data)

        proc_srv = self.run_cli(["serve", "--help"])
        self.assertEqual(proc_srv.returncode, 0)
        self.assertIn("--port", proc_srv.stdout)

        proc_bad_port = self.run_cli(["serve", "--port", "70000"])
        self.assertNotEqual(proc_bad_port.returncode, 0)

        for bad_exp in (["experiment", "--seeds", "0"], ["experiment", "--seeds", "bad_seed"]):
            proc_e = self.run_cli(bad_exp)
            self.assertNotEqual(proc_e.returncode, 0)
            self.assertNotIn("Traceback", proc_e.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            proc_bm = self.run_cli([
                "benchmark", "--suite", "dp", "--sizes", "10", "20",
                "--trials", "1", "--warmup", "0", "--output-dir", tmpdir,
            ])
            self.assertEqual(proc_bm.returncode, 0, proc_bm.stderr)
            with open(os.path.join(tmpdir, "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
                bm_json = json.load(f)
            self.assertIn("metadata", bm_json)

            proc_bm_bad = self.run_cli([
                "benchmark", "--suite", "bruteforce", "--sizes", "25", "--output-dir", tmpdir,
            ])
            self.assertNotEqual(proc_bm_bad.returncode, 0)

            proc_bm_trials0 = self.run_cli([
                "benchmark", "--suite", "dp", "--trials", "0", "--output-dir", tmpdir,
            ])
            self.assertNotEqual(proc_bm_trials0.returncode, 0)

            proc_tb_part = self.run_cli([
                "benchmark", "--suite", "track-b-partitioning", "--sizes", "20", "40",
                "--trials", "1", "--warmup", "0", "--output-dir", tmpdir,
            ])
            self.assertEqual(proc_tb_part.returncode, 0, proc_tb_part.stderr)
            with open(os.path.join(tmpdir, "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
                tb_json = json.load(f)
            self.assertIn("metadata", tb_json)
            self.assertIn("track_b_partitioning_scaling_vs_n", tb_json["benchmarks"])

    def test_track_a_b_additional_variants_and_compare_text(self) -> None:
        """Verifies dp-1d, value-greedy, weight-greedy, track-b --unweighted, and compare text."""
        for algo in ("dp-1d", "value-greedy", "weight-greedy"):
            proc = self.run_cli([
                "track-a", "--algorithm", algo, "--n", "10", "--seed", "42", "--format", "json",
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["algorithm"], algo)

        proc_unw = self.run_cli([
            "track-b", "--algorithm", "eft", "--unweighted", "--n", "8", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(proc_unw.returncode, 0, proc_unw.stderr)
        data_unw = json.loads(proc_unw.stdout)
        self.assertEqual(data_unw["rule"], "eft")
        self.assertEqual(data_unw["total_weight"], float(len(data_unw["selected_ids"])))

        proc_cmp_txt = self.run_cli(["compare", "--track", "a", "--n", "8", "--seed", "42"])
        self.assertEqual(proc_cmp_txt.returncode, 0, proc_cmp_txt.stderr)
        self.assertIn("Side-by-Side Solver Comparison", proc_cmp_txt.stdout)

    def test_additional_cli_edge_cases(self) -> None:
        """Covers Track B failure mock, invalid epsilon, malformed JSON, --input-file --unweighted, and warmup/sizes checks."""
        fake_b = {"passed": False, "errors": ["Injected WIS mismatch"], "details": {}}
        args_b = cli.build_parser().parse_args(["verify", "--track", "b", "--instances", "1", "--n", "5"])
        buf_b = io.StringIO()
        with mock.patch.object(cli.OracleVerifier, "verify_track_b", return_value=fake_b):
            with mock.patch.object(sys, "stdout", buf_b):
                rc_b = cli.run_verify(args_b)
        self.assertEqual(rc_b, 1)
        self.assertIn("[Track B] FAIL:", buf_b.getvalue())
        self.assertNotIn("[Track B] PASS:", buf_b.getvalue())

        proc_eps = self.run_cli(["track-a", "--algorithm", "fptas", "--epsilon", "-0.1", "--n", "5"])
        self.assertNotEqual(proc_eps.returncode, 0)
        self.assertNotIn("Traceback", proc_eps.stderr)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_json = os.path.join(tmpdir, "bad.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{invalid")
            proc_bad_a = self.run_cli(["track-a", "--input-file", bad_json])
            self.assertNotEqual(proc_bad_a.returncode, 0)
            self.assertNotIn("Traceback", proc_bad_a.stderr)

            tb_in = os.path.join(tmpdir, "tb_unw.json")
            with open(tb_in, "w", encoding="utf-8") as f:
                json.dump({"intervals": [{"start": 0, "finish": 2}, {"start": 2, "finish": 4}]}, f)
            proc_tb = self.run_cli([
                "track-b", "--input-file", tb_in, "--unweighted", "--algorithm", "eft", "--format", "json",
            ])
            self.assertEqual(proc_tb.returncode, 0, proc_tb.stderr)
            tb_res = json.loads(proc_tb.stdout)
            self.assertAlmostEqual(tb_res["total_weight"], 2.0, places=4)
            self.assertEqual(tb_res["rule"], "eft")

            for bad_bm in (
                ["benchmark", "--warmup", "-1", "--output-dir", tmpdir],
                ["benchmark", "--sizes", "0", "--output-dir", tmpdir],
            ):
                p = self.run_cli(bad_bm)
                self.assertNotEqual(p.returncode, 0)


if __name__ == "__main__":
    unittest.main()
