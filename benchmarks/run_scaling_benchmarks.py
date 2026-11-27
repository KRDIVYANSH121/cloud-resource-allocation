"""
High-Precision Empirical Runtime Scaling Benchmark Runner.
Invokes the core ScalingBenchmarkSuite to measure nanosecond runtimes,
suppress GC pauses, fit theoretical complexity models, and persist JSON/CSV data.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional

from cloud_resource_allocation.core.benchmark_runner import ScalingBenchmarkSuite


def _default_output_dir() -> str:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(project_root, "data", "benchmarks")


def build_parser() -> argparse.ArgumentParser:
    """Builds argument parser for standalone scaling benchmark execution."""
    parser = argparse.ArgumentParser(
        description="Execute Empirical Scaling Benchmarks for Cloud Resource Allocation"
    )
    parser.add_argument(
        "--track",
        choices=["a", "b", "both"],
        default="both",
        help="Track to benchmark (default: both)",
    )
    parser.add_argument(
        "--suite",
        choices=[
            "all",
            "bruteforce",
            "dp",
            "greedy",
            "wis",
            "track-b-partitioning",
            "track-b-greedy",
            "distributions",
            "capacity",
            "pareto",
        ],
        default="all",
        help="Benchmark suite to execute (default: all)",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=None,
        help="Custom problem sizes for scaling sweeps",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of timed trials per configuration (default: 5)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of untimed warmup runs (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (default: 42)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast subset of benchmark sizes and reduced trials/warmup",
    )
    parser.add_argument(
        "--output-dir",
        "--output",
        dest="output_dir",
        type=str,
        default=_default_output_dir(),
        help="Output directory for JSON and CSV artifacts (default: data/benchmarks)",
    )
    return parser


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses CLI arguments for scaling benchmark runner."""
    return build_parser().parse_args(args)


def run_benchmarks_cli(opts: argparse.Namespace) -> int:
    """Validates options, executes requested benchmark suites, and saves outputs."""
    if opts.trials <= 0:
        print(f"Error: --trials must be a positive integer, got {opts.trials}", file=sys.stderr)
        return 1
    if opts.warmup < 0:
        print(f"Error: --warmup must be a non-negative integer, got {opts.warmup}", file=sys.stderr)
        return 1
    if opts.sizes is not None:
        if len(opts.sizes) == 0 or any(s <= 0 for s in opts.sizes):
            print(f"Error: --sizes values must all be positive integers, got {opts.sizes}", file=sys.stderr)
            return 1
        if opts.suite == "bruteforce" and any(s > 20 for s in opts.sizes):
            print(f"Error: Brute-force scaling requires sizes <= 20, got {opts.sizes}", file=sys.stderr)
            return 1

    trials = 2 if (opts.quick and opts.trials == 5) else opts.trials
    warmup = 1 if (opts.quick and opts.warmup == 3) else opts.warmup

    suite = ScalingBenchmarkSuite(base_seed=opts.seed, trials=trials, warmup=warmup)
    t_start = time.perf_counter()

    bf_sizes = (
        [s for s in opts.sizes if s <= 20]
        if opts.sizes is not None
        else ([5, 8, 10, 12, 14] if opts.quick else None)
    )
    if opts.sizes is not None and not bf_sizes:
        bf_sizes = [5, 8, 10, 12]

    n_sizes_dp = opts.sizes if opts.sizes is not None else ([50, 100, 200] if opts.quick else None)
    w_sizes_dp = opts.sizes if (opts.sizes is not None and opts.suite == "dp") else ([200, 500, 1000] if opts.quick else None)
    n_sizes_fast = opts.sizes if opts.sizes is not None else ([100, 500, 1000] if opts.quick else None)

    benchmarks: Dict[str, Any] = {}
    if opts.suite == "all":
        if opts.track in ("a", "both"):
            benchmarks["bruteforce_scaling"] = suite.run_bruteforce_scaling(bf_sizes)
            benchmarks["dp_scaling_vs_n"] = suite.run_dp_scaling_vs_n(n_sizes_dp)
            benchmarks["dp_scaling_vs_w"] = suite.run_dp_scaling_vs_w(w_sizes_dp)
            benchmarks["greedy_scaling_vs_n"] = suite.run_greedy_scaling_vs_n(n_sizes_fast)
            benchmarks["distribution_gap_sweep"] = suite.run_distribution_gap_sweep()
            benchmarks["capacity_alpha_sweep"] = suite.run_capacity_alpha_sweep()
            benchmarks["pareto_sweep"] = suite.run_pareto_sweep(n=30 if opts.quick else 50)
        if opts.track in ("b", "both"):
            benchmarks["wis_dp_scaling_vs_n"] = suite.run_wis_dp_scaling_vs_n(n_sizes_fast)
            benchmarks["track_b_partitioning_scaling_vs_n"] = suite.run_track_b_partitioning_scaling_vs_n(n_sizes_fast)
            benchmarks["track_b_greedy_match_sweep"] = suite.run_track_b_greedy_match_sweep(n=50 if opts.quick else 100)
    elif opts.suite == "bruteforce":
        benchmarks["bruteforce_scaling"] = suite.run_bruteforce_scaling(opts.sizes)
    elif opts.suite == "dp":
        benchmarks["dp_scaling_vs_n"] = suite.run_dp_scaling_vs_n(opts.sizes)
        benchmarks["dp_scaling_vs_w"] = suite.run_dp_scaling_vs_w(opts.sizes)
    elif opts.suite == "greedy":
        benchmarks["greedy_scaling_vs_n"] = suite.run_greedy_scaling_vs_n(opts.sizes)
    elif opts.suite == "wis":
        benchmarks["wis_dp_scaling_vs_n"] = suite.run_wis_dp_scaling_vs_n(opts.sizes)
    elif opts.suite == "track-b-partitioning":
        benchmarks["track_b_partitioning_scaling_vs_n"] = suite.run_track_b_partitioning_scaling_vs_n(opts.sizes)
    elif opts.suite == "track-b-greedy":
        benchmarks["track_b_greedy_match_sweep"] = suite.run_track_b_greedy_match_sweep()
    elif opts.suite == "distributions":
        benchmarks["distribution_gap_sweep"] = suite.run_distribution_gap_sweep()
    elif opts.suite == "capacity":
        benchmarks["capacity_alpha_sweep"] = suite.run_capacity_alpha_sweep()
    elif opts.suite == "pareto":
        benchmarks["pareto_sweep"] = suite.run_pareto_sweep()

    elapsed = time.perf_counter() - t_start
    suite.results = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "base_seed": opts.seed,
            "trials": trials,
            "warmup_runs": warmup,
            "python_version": sys.version,
            "track": opts.track,
            "suite": opts.suite,
            "quick_mode": bool(opts.quick),
            "total_elapsed_sec": round(elapsed, 2),
        },
        "benchmarks": benchmarks,
    }

    json_path, csv_path = suite.save_results(opts.output_dir)
    print("=" * 70)
    print("  Executing Empirical Scaling Benchmarks")
    print("=" * 70)
    print(f"  Benchmark run complete.\n  JSON: {json_path}\n  CSV:  {csv_path}")
    print("=" * 70)
    return 0


def main(args: Optional[List[str]] = None) -> None:
    opts = parse_args(args)
    try:
        code = run_benchmarks_cli(opts)
    except Exception as ex:
        print(f"Error executing benchmarks: {ex}", file=sys.stderr)
        sys.exit(1)
    if code != 0:
        sys.exit(code)


if __name__ == "__main__":
    main()
