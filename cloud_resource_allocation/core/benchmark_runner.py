"""
High-Resolution Timing and Empirical Scaling Benchmark Engine.
Provides nanosecond monotonic timing, GC suppression, cache warm-up,
least-squares curve fitting, and structured benchmark suites.
"""

from __future__ import annotations
import csv
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Tuple, Any, Optional

from cloud_resource_allocation.core.models import (
    KnapsackInstance,
    IntervalInstance,
    AllocationResult,
    IntervalResult,
)
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_fractional,
    solve_knapsack_modified_greedy,
    solve_knapsack_density_greedy,
    solve_knapsack_value_greedy,
    solve_knapsack_weight_greedy,
    solve_knapsack_fptas,
    solve_knapsack_branch_and_bound,
    solve_knapsack_brute_force,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning_detailed,
    solve_interval_brute_force,
)


@dataclass
class BenchmarkMeasurement:
    """Statistical summary of multiple timing runs."""
    parameter_name: str
    parameter_value: float
    runs: int
    mean_ns: float
    std_ns: float
    min_ns: float
    max_ns: float
    mean_ms: float
    std_ms: float
    objective_value: float
    optimal_value: Optional[float] = None
    optimality_gap_pct: Optional[float] = None


@dataclass
class CurveFitResult:
    """Goodness-of-fit metrics and model parameters."""
    model_name: str
    formula: str
    parameters: Dict[str, float]
    r_squared: float
    rmse: float
    empirical_exponent: Optional[float] = None
    affine_diagnostics: Optional[Dict[str, float]] = None


def fit_linear_scale(x_vals: List[float], y_vals: List[float]) -> Tuple[float, float, float]:
    """Fits y = c * x through origin. Returns (c, r_squared, rmse)."""
    if len(x_vals) < 2:
        return 0.0, 1.0, 0.0
    denom = sum(x * x for x in x_vals)
    if denom == 0:
        return 0.0, 0.0, 0.0
    c = sum(x * y for x, y in zip(x_vals, y_vals)) / denom

    residuals = [y - c * x for x, y in zip(x_vals, y_vals)]
    ss_res = sum(r * r for r in residuals)
    mean_y = sum(y_vals) / len(y_vals)
    ss_tot = sum((y - mean_y) ** 2 for y in y_vals)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    rmse = math.sqrt(ss_res / len(y_vals))
    return c, r2, rmse


def fit_affine_scale(x_vals: List[float], y_vals: List[float]) -> Tuple[float, float, float, float]:
    """Fits affine linear model y = c * x + b. Returns (slope_c, intercept_b, r_squared, rmse)."""
    n = min(len(x_vals), len(y_vals))
    if n < 2:
        b0 = float(y_vals[0]) if y_vals else 0.0
        return 0.0, b0, 1.0, 0.0

    xs = [float(x) for x in x_vals[:n]]
    ys = [float(y) for y in y_vals[:n]]
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    denom = math.fsum((x - mean_x) ** 2 for x in xs)

    if denom <= 0.0:
        ss_tot = math.fsum((y - mean_y) ** 2 for y in ys)
        rmse = math.sqrt(ss_tot / n)
        return 0.0, mean_y, (1.0 if ss_tot == 0.0 else 0.0), rmse

    c = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    b = mean_y - c * mean_x

    ss_res = math.fsum((y - (c * x + b)) ** 2 for x, y in zip(xs, ys))
    ss_tot = math.fsum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
    rmse = math.sqrt(ss_res / n)
    return c, b, r2, rmse


def fit_power_law(x_vals: List[float], y_vals: List[float]) -> Tuple[float, float, float, float]:
    """Fits y = a * x^k via log-log linear regression. Returns (a, k, r_squared, rmse)."""
    valid = [(math.log(x), math.log(y)) for x, y in zip(x_vals, y_vals) if x > 0 and y > 0]
    if len(valid) < 2:
        return 1.0, 1.0, 1.0, 0.0
    lx = [v[0] for v in valid]
    ly = [v[1] for v in valid]
    n = len(valid)
    mean_lx = sum(lx) / n
    mean_ly = sum(ly) / n

    denom = sum((x - mean_lx) ** 2 for x in lx)
    if denom == 0:
        return 1.0, 1.0, 0.0, 0.0
    k = sum((x - mean_lx) * (y - mean_ly) for x, y in zip(lx, ly)) / denom
    ln_a = mean_ly - k * mean_lx
    a = math.exp(ln_a)

    residuals = [y - a * (x ** k) for x, y in zip(x_vals, y_vals)]
    ss_res = sum(r * r for r in residuals)
    mean_y = sum(y_vals) / len(y_vals)
    ss_tot = sum((y - mean_y) ** 2 for y in y_vals)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    rmse = math.sqrt(ss_res / len(y_vals))
    return a, k, r2, rmse


def fit_exponential(x_vals: List[float], y_vals: List[float]) -> Tuple[float, float, float, float]:
    """Fits y = a * 2^(k * x) via semi-log regression. Returns (a, k, r_squared, rmse)."""
    valid = [(x, math.log2(y)) for x, y in zip(x_vals, y_vals) if y > 0]
    if len(valid) < 2:
        return 1.0, 1.0, 1.0, 0.0
    lx = [v[0] for v in valid]
    ly = [v[1] for v in valid]
    n = len(valid)
    mean_lx = sum(lx) / n
    mean_ly = sum(ly) / n

    denom = sum((x - mean_lx) ** 2 for x in lx)
    if denom == 0:
        return 1.0, 1.0, 0.0, 0.0
    k = sum((x - mean_lx) * (y - mean_ly) for x, y in zip(lx, ly)) / denom
    log2_a = mean_ly - k * mean_lx
    a = 2 ** log2_a

    residuals = [y - a * (2 ** (k * x)) for x, y in zip(x_vals, y_vals)]
    ss_res = sum(r * r for r in residuals)
    mean_y = sum(y_vals) / len(y_vals)
    ss_tot = sum((y - mean_y) ** 2 for y in y_vals)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    rmse = math.sqrt(ss_res / len(y_vals))
    return a, k, r2, rmse


def measure_execution_time(
    solver_fn: Callable[[], Any],
    warmup_runs: int = 3,
    timed_trials: int = 5,
) -> Tuple[List[int], Any]:
    """Executes warmup runs, suppresses GC during timing loops, and measures nanoseconds."""
    for _ in range(warmup_runs):
        solver_fn()

    measurements_ns: List[int] = []
    last_res = None

    for _ in range(timed_trials):
        gc.collect()
        gc.disable()
        try:
            t0 = time.perf_counter_ns()
            last_res = solver_fn()
            t1 = time.perf_counter_ns()
            measurements_ns.append(t1 - t0)
        finally:
            gc.enable()

    return measurements_ns, last_res


def aggregate_measurements(
    param_name: str,
    param_val: float,
    timings_ns: List[int],
    obj_val: float,
    opt_val: Optional[float] = None,
) -> BenchmarkMeasurement:
    """Computes mean, standard deviation, and optimality gap."""
    n = len(timings_ns)
    mean_ns = sum(timings_ns) / n
    var_ns = sum((t - mean_ns) ** 2 for t in timings_ns) / (n - 1) if n > 1 else 0.0
    std_ns = math.sqrt(var_ns)

    gap_pct = None
    if opt_val is not None and opt_val > 0:
        gap_pct = max(0.0, ((opt_val - obj_val) / opt_val) * 100.0)

    return BenchmarkMeasurement(
        parameter_name=param_name,
        parameter_value=param_val,
        runs=n,
        mean_ns=round(mean_ns, 2),
        std_ns=round(std_ns, 2),
        min_ns=min(timings_ns),
        max_ns=max(timings_ns),
        mean_ms=round(mean_ns / 1_000_000, 4),
        std_ms=round(std_ns / 1_000_000, 4),
        objective_value=round(obj_val, 4),
        optimal_value=round(opt_val, 4) if opt_val is not None else None,
        optimality_gap_pct=round(gap_pct, 4) if gap_pct is not None else None,
    )


class ScalingBenchmarkSuite:
    """High-precision empirical scaling benchmark runner."""

    def __init__(self, base_seed: int = 42, trials: int = 5, warmup: int = 3) -> None:
        if isinstance(trials, bool) or trials <= 0:
            raise ValueError(f"trials must be a positive integer, got {trials}")
        if isinstance(warmup, bool) or warmup < 0:
            raise ValueError(f"warmup must be a non-negative integer, got {warmup}")
        self.base_seed = base_seed
        self.trials = trials
        self.warmup = warmup
        self.results: Dict[str, Any] = {}

    def run_bruteforce_scaling(self, sizes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Sweep Brute Force runtime vs n in [5..20]."""
        if sizes is None:
            sizes = [5, 6, 8, 10, 12, 14, 16, 18, 20]

        measurements: List[BenchmarkMeasurement] = []
        for n in sizes:
            inst_seed = SeedManager.derive_seed(self.base_seed, n, "bruteforce_scaling")
            inst = generate_knapsack_instance(
                n=n,
                distribution="uncorrelated",
                capacity_ratio=0.5,
                seed=inst_seed,
            )
            timings, res = measure_execution_time(
                lambda: solve_knapsack_brute_force(inst),
                warmup_runs=self.warmup,
                timed_trials=self.trials,
            )
            m = aggregate_measurements("n", float(n), timings, res.total_value, res.total_value)
            measurements.append(m)

        x_vals = [float(m.parameter_value) for m in measurements]
        y_vals = [m.mean_ms for m in measurements]
        a, k, r2, rmse = fit_exponential(x_vals, y_vals)
        fit = CurveFitResult(
            model_name="Exponential",
            formula="T(n) = a * 2^(k * n)",
            parameters={"a": round(a, 6), "k": round(k, 4)},
            r_squared=round(r2, 4),
            rmse=round(rmse, 4),
            empirical_exponent=round(k, 4),
        )

        return {
            "name": "bruteforce_scaling",
            "description": "Exhaustive search runtime vs n (Theoretical: O(n * 2^n))",
            "measurements": [asdict(m) for m in measurements],
            "curve_fit": asdict(fit),
        }

    def run_dp_scaling_vs_n(self, sizes: Optional[List[int]] = None, fixed_w: int = 2000) -> Dict[str, Any]:
        """Sweep 0/1 Knapsack DP runtime vs n at fixed capacity W."""
        if sizes is None:
            sizes = [50, 100, 200, 500, 1000, 2000, 5000]

        measurements: List[BenchmarkMeasurement] = []
        for n in sizes:
            inst_seed = SeedManager.derive_seed(self.base_seed, n, f"dp_n_{fixed_w}")
            inst = generate_knapsack_instance(
                n=n,
                distribution="uncorrelated",
                capacity=fixed_w,
                seed=inst_seed,
            )
            timings, res = measure_execution_time(
                lambda: solve_knapsack_dp(inst, space_optimized=True),
                warmup_runs=self.warmup,
                timed_trials=self.trials,
            )
            m = aggregate_measurements("n", float(n), timings, res.total_value)
            measurements.append(m)

        x_vals = [float(m.parameter_value) for m in measurements]
        y_vals = [m.mean_ms for m in measurements]
        c, r2, rmse = fit_linear_scale(x_vals, y_vals)
        c_aff, b_aff, r2_aff, rmse_aff = fit_affine_scale(x_vals, y_vals)
        _, k, _, _ = fit_power_law(x_vals, y_vals)

        fit = CurveFitResult(
            model_name="Linear",
            formula="T(n) = c * n",
            parameters={"c": round(c, 6)},
            r_squared=round(r2, 4),
            rmse=round(rmse, 4),
            empirical_exponent=round(k, 4),
            affine_diagnostics={
                "slope": round(c_aff, 8),
                "intercept": round(b_aff, 6),
                "r_squared": round(r2_aff, 4),
                "rmse": round(rmse_aff, 4),
            },
        )

        return {
            "name": "dp_scaling_vs_n",
            "description": f"0/1 Knapsack DP runtime vs n at fixed W={fixed_w} (Theoretical: O(n * W))",
            "fixed_capacity": fixed_w,
            "measurements": [asdict(m) for m in measurements],
            "curve_fit": asdict(fit),
        }

    def run_dp_scaling_vs_w(self, capacities: Optional[List[int]] = None, fixed_n: int = 500) -> Dict[str, Any]:
        """Sweep 0/1 Knapsack DP runtime vs W at fixed item count n."""
        if capacities is None:
            capacities = [200, 500, 1000, 2000, 5000, 10000, 20000]

        measurements: List[BenchmarkMeasurement] = []
        for w in capacities:
            inst_seed = SeedManager.derive_seed(self.base_seed, w, f"dp_w_{fixed_n}")
            inst = generate_knapsack_instance(
                n=fixed_n,
                distribution="uncorrelated",
                capacity=w,
                seed=inst_seed,
            )
            timings, res = measure_execution_time(
                lambda: solve_knapsack_dp(inst, space_optimized=True),
                warmup_runs=self.warmup,
                timed_trials=self.trials,
            )
            m = aggregate_measurements("W", float(w), timings, res.total_value)
            measurements.append(m)

        x_vals = [float(m.parameter_value) for m in measurements]
        y_vals = [m.mean_ms for m in measurements]
        c, r2, rmse = fit_linear_scale(x_vals, y_vals)
        c_aff, b_aff, r2_aff, rmse_aff = fit_affine_scale(x_vals, y_vals)
        _, k, _, _ = fit_power_law(x_vals, y_vals)

        fit = CurveFitResult(
            model_name="Linear",
            formula="T(W) = c * W",
            parameters={"c": round(c, 6)},
            r_squared=round(r2, 4),
            rmse=round(rmse, 4),
            empirical_exponent=round(k, 4),
            affine_diagnostics={
                "slope": round(c_aff, 8),
                "intercept": round(b_aff, 6),
                "r_squared": round(r2_aff, 4),
                "rmse": round(rmse_aff, 4),
            },
        )

        return {
            "name": "dp_scaling_vs_w",
            "description": f"0/1 Knapsack DP runtime vs capacity W at fixed n={fixed_n} (Theoretical: O(n * W))",
            "fixed_n": fixed_n,
            "measurements": [asdict(m) for m in measurements],
            "curve_fit": asdict(fit),
        }

    def run_greedy_scaling_vs_n(self, sizes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Sweep Modified Greedy runtime vs n in [10^2..10^5]."""
        if sizes is None:
            sizes = [100, 1000, 5000, 10000, 50000, 100000]

        measurements: List[BenchmarkMeasurement] = []
        for n in sizes:
            inst_seed = SeedManager.derive_seed(self.base_seed, n, "greedy_scaling")
            inst = generate_knapsack_instance(
                n=n,
                distribution="uncorrelated",
                capacity_ratio=0.5,
                seed=inst_seed,
            )
            timings, res = measure_execution_time(
                lambda: solve_knapsack_modified_greedy(inst),
                warmup_runs=self.warmup,
                timed_trials=self.trials,
            )
            m = aggregate_measurements("n", float(n), timings, res.total_value)
            measurements.append(m)

        x_vals = [float(m.parameter_value) for m in measurements]
        y_vals = [m.mean_ms for m in measurements]
        n_log_n = [x * math.log2(x) if x > 1 else x for x in x_vals]
        c, r2, rmse = fit_linear_scale(n_log_n, y_vals)
        c_aff, b_aff, r2_aff, rmse_aff = fit_affine_scale(n_log_n, y_vals)
        _, k, _, _ = fit_power_law(x_vals, y_vals)

        fit = CurveFitResult(
            model_name="NlogN",
            formula="T(n) = c * (n * log2(n))",
            parameters={"c": round(c, 8)},
            r_squared=round(r2, 4),
            rmse=round(rmse, 4),
            empirical_exponent=round(k, 4),
            affine_diagnostics={
                "slope": round(c_aff, 8),
                "intercept": round(b_aff, 6),
                "r_squared": round(r2_aff, 4),
                "rmse": round(rmse_aff, 4),
            },
        )

        return {
            "name": "greedy_scaling_vs_n",
            "description": "Modified Greedy runtime vs n (Theoretical: O(n log n))",
            "measurements": [asdict(m) for m in measurements],
            "curve_fit": asdict(fit),
        }

    def run_wis_dp_scaling_vs_n(self, sizes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Sweep Weighted Interval Scheduling DP runtime vs n in [100..50000]."""
        if sizes is None:
            sizes = [100, 500, 1000, 5000, 10000, 50000]

        measurements: List[BenchmarkMeasurement] = []
        for n in sizes:
            inst_seed = SeedManager.derive_seed(self.base_seed, n, "wis_dp_scaling")
            inst = generate_interval_instance(
                n=n,
                distribution="uniform",
                seed=inst_seed,
            )
            timings, res = measure_execution_time(
                lambda: solve_interval_dp(inst),
                warmup_runs=self.warmup,
                timed_trials=self.trials,
            )
            m = aggregate_measurements("n", float(n), timings, res.total_weight)
            measurements.append(m)

        x_vals = [float(m.parameter_value) for m in measurements]
        y_vals = [m.mean_ms for m in measurements]
        n_log_n = [x * math.log2(x) if x > 1 else x for x in x_vals]
        c, r2, rmse = fit_linear_scale(n_log_n, y_vals)
        c_aff, b_aff, r2_aff, rmse_aff = fit_affine_scale(n_log_n, y_vals)
        _, k, _, _ = fit_power_law(x_vals, y_vals)

        fit = CurveFitResult(
            model_name="NlogN",
            formula="T(n) = c * (n * log2(n))",
            parameters={"c": round(c, 8)},
            r_squared=round(r2, 4),
            rmse=round(rmse, 4),
            empirical_exponent=round(k, 4),
            affine_diagnostics={
                "slope": round(c_aff, 8),
                "intercept": round(b_aff, 6),
                "r_squared": round(r2_aff, 4),
                "rmse": round(rmse_aff, 4),
            },
        )

        return {
            "name": "wis_dp_scaling_vs_n",
            "description": "Weighted Interval Scheduling DP runtime vs n (Theoretical: O(n log n))",
            "measurements": [asdict(m) for m in measurements],
            "curve_fit": asdict(fit),
        }

    def run_track_b_partitioning_scaling_vs_n(self, sizes: Optional[List[int]] = None) -> Dict[str, Any]:
        """Sweep Multi-Machine Interval Partitioning runtime vs n in [100..50000]."""
        if sizes is None:
            sizes = [100, 500, 1000, 5000, 10000, 50000]

        measurements: List[BenchmarkMeasurement] = []
        for n in sizes:
            inst_seed = SeedManager.derive_seed(self.base_seed, n, "track_b_part_scaling")
            inst = generate_interval_instance(
                n=n,
                distribution="uniform",
                seed=inst_seed,
            )
            timings, res = measure_execution_time(
                lambda: solve_interval_partitioning_detailed(inst),
                warmup_runs=self.warmup,
                timed_trials=self.trials,
            )
            m = aggregate_measurements("n", float(n), timings, float(res.num_machines))
            measurements.append(m)

        x_vals = [float(m.parameter_value) for m in measurements]
        y_vals = [m.mean_ms for m in measurements]
        n_log_n = [x * math.log2(x) if x > 1 else x for x in x_vals]
        c, r2, rmse = fit_linear_scale(n_log_n, y_vals)
        c_aff, b_aff, r2_aff, rmse_aff = fit_affine_scale(n_log_n, y_vals)
        _, k, _, _ = fit_power_law(x_vals, y_vals)

        fit = CurveFitResult(
            model_name="NlogN",
            formula="T(n) = c * (n * log2(n))",
            parameters={"c": round(c, 8)},
            r_squared=round(r2, 4),
            rmse=round(rmse, 4),
            empirical_exponent=round(k, 4),
            affine_diagnostics={
                "slope": round(c_aff, 8),
                "intercept": round(b_aff, 6),
                "r_squared": round(r2_aff, 4),
                "rmse": round(rmse_aff, 4),
            },
        )

        return {
            "name": "track_b_partitioning_scaling_vs_n",
            "description": "Interval Partitioning runtime vs n (Theoretical: O(n log n))",
            "measurements": [asdict(m) for m in measurements],
            "curve_fit": asdict(fit),
        }

    def run_track_b_greedy_match_sweep(self, n: int = 100) -> Dict[str, Any]:
        """Evaluates Track B greedy rule quality and runtime across workload patterns."""
        rules = ["eft", "est", "sdf", "mwf", "density"]
        workload_configs = [
            ("uniform", False),
            ("bursty", False),
            ("correlated", False),
            ("uniform_unweighted", True),
        ]
        results_by_workload: Dict[str, Any] = {}

        for wl_key, is_unweighted in workload_configs:
            dist = "uniform" if wl_key == "uniform_unweighted" else wl_key
            rule_ratios: Dict[str, List[float]] = {r: [] for r in rules}
            rule_gaps: Dict[str, List[float]] = {r: [] for r in rules}
            rule_matches: Dict[str, List[float]] = {r: [] for r in rules}
            rule_times: Dict[str, List[float]] = {r: [] for r in rules}

            for seed_idx in range(self.trials):
                inst_seed = SeedManager.derive_seed(self.base_seed, seed_idx, f"tb_match_{wl_key}_{n}")
                inst = generate_interval_instance(
                    n=n,
                    distribution=dist,
                    seed=inst_seed,
                    unweighted=is_unweighted,
                )
                _, res_dp = measure_execution_time(
                    lambda: solve_interval_dp(inst),
                    warmup_runs=self.warmup,
                    timed_trials=1,
                )
                opt_w = res_dp.total_weight
                for rule in rules:
                    t_g, res_g = measure_execution_time(
                        lambda r=rule: solve_interval_greedy(inst, rule=r),
                        warmup_runs=self.warmup,
                        timed_trials=1,
                    )
                    w = res_g.total_weight
                    ratio = (w / opt_w) if opt_w > 0 else 1.0
                    gap_pct = max(0.0, ((opt_w - w) / opt_w * 100.0)) if opt_w > 0 else 0.0
                    exact = 1.0 if abs(opt_w - w) <= 1e-6 else 0.0
                    rule_ratios[rule].append(ratio)
                    rule_gaps[rule].append(gap_pct)
                    rule_matches[rule].append(exact)
                    rule_times[rule].append(t_g[0] / 1_000_000.0)

            wl_summary: Dict[str, Any] = {}
            for rule in rules:
                cnt = len(rule_ratios[rule])
                mean_r = sum(rule_ratios[rule]) / cnt
                std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rule_ratios[rule]) / (cnt - 1)) if cnt > 1 else 0.0
                mean_g = sum(rule_gaps[rule]) / cnt
                std_g = math.sqrt(sum((x - mean_g) ** 2 for x in rule_gaps[rule]) / (cnt - 1)) if cnt > 1 else 0.0
                wl_summary[rule] = {
                    "mean_weight_ratio": round(mean_r, 6),
                    "std_weight_ratio": round(std_r, 6),
                    "mean_pct_gap": round(mean_g, 4),
                    "std_pct_gap": round(std_g, 4),
                    "exact_match_rate": round(sum(rule_matches[rule]) / cnt, 4),
                    "mean_runtime_ms": round(sum(rule_times[rule]) / cnt, 4),
                }
            results_by_workload[wl_key] = wl_summary

        return {
            "name": "track_b_greedy_match_sweep",
            "n": n,
            "rules": rules,
            "workloads": results_by_workload,
        }

    def run_distribution_gap_sweep(self) -> Dict[str, Any]:
        """Evaluates optimality gaps across all 5 Martello-Toth & Pisinger distributions."""
        distributions = [
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ]
        n = 100
        capacity_ratio = 0.5
        results_by_dist: Dict[str, Any] = {}

        def _mean_std(vals: List[float]) -> Tuple[float, float]:
            m = sum(vals) / len(vals)
            s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
            return m, s

        for dist in distributions:
            gaps_modified: List[float] = []
            gaps_density: List[float] = []
            gaps_value: List[float] = []
            gaps_weight: List[float] = []
            dp_times: List[float] = []
            mod_times: List[float] = []
            dens_times: List[float] = []
            val_times: List[float] = []
            wt_times: List[float] = []

            for seed_idx in range(self.trials):
                inst_seed = SeedManager.derive_seed(self.base_seed, seed_idx, f"gap_{dist}")
                inst = generate_knapsack_instance(
                    n=n,
                    distribution=dist,
                    capacity_ratio=capacity_ratio,
                    seed=inst_seed,
                )
                t_dp, res_dp = measure_execution_time(
                    lambda: solve_knapsack_dp(inst, space_optimized=True),
                    warmup_runs=self.warmup,
                    timed_trials=self.trials,
                )
                t_mod, res_mod = measure_execution_time(
                    lambda: solve_knapsack_modified_greedy(inst),
                    warmup_runs=self.warmup,
                    timed_trials=self.trials,
                )
                t_dens, res_dens = measure_execution_time(
                    lambda: solve_knapsack_density_greedy(inst),
                    warmup_runs=self.warmup,
                    timed_trials=self.trials,
                )
                t_val, res_val = measure_execution_time(
                    lambda: solve_knapsack_value_greedy(inst),
                    warmup_runs=self.warmup,
                    timed_trials=self.trials,
                )
                t_wt, res_wt = measure_execution_time(
                    lambda: solve_knapsack_weight_greedy(inst),
                    warmup_runs=self.warmup,
                    timed_trials=self.trials,
                )

                v_opt = res_dp.total_value
                gap_mod = ((v_opt - res_mod.total_value) / v_opt * 100.0) if v_opt > 0 else 0.0
                gap_dens = ((v_opt - res_dens.total_value) / v_opt * 100.0) if v_opt > 0 else 0.0
                gap_val = ((v_opt - res_val.total_value) / v_opt * 100.0) if v_opt > 0 else 0.0
                gap_wt = ((v_opt - res_wt.total_value) / v_opt * 100.0) if v_opt > 0 else 0.0

                gaps_modified.append(max(0.0, gap_mod))
                gaps_density.append(max(0.0, gap_dens))
                gaps_value.append(max(0.0, gap_val))
                gaps_weight.append(max(0.0, gap_wt))
                dp_times.append((sum(t_dp) / len(t_dp)) / 1_000_000.0)
                mod_times.append((sum(t_mod) / len(t_mod)) / 1_000_000.0)
                dens_times.append((sum(t_dens) / len(t_dens)) / 1_000_000.0)
                val_times.append((sum(t_val) / len(t_val)) / 1_000_000.0)
                wt_times.append((sum(t_wt) / len(t_wt)) / 1_000_000.0)

            m_mod, s_mod = _mean_std(gaps_modified)
            m_dens, s_dens = _mean_std(gaps_density)
            m_val, s_val = _mean_std(gaps_value)
            m_wt, s_wt = _mean_std(gaps_weight)

            results_by_dist[dist] = {
                "modified_greedy_gap_pct": {"mean": round(m_mod, 4), "std": round(s_mod, 4)},
                "density_greedy_gap_pct": {"mean": round(m_dens, 4), "std": round(s_dens, 4)},
                "value_greedy_gap_pct": {"mean": round(m_val, 4), "std": round(s_val, 4)},
                "weight_greedy_gap_pct": {"mean": round(m_wt, 4), "std": round(s_wt, 4)},
                "dp_runtime_ms": {"mean": round(sum(dp_times) / len(dp_times), 4)},
                "greedy_runtime_ms": {"mean": round(sum(mod_times) / len(mod_times), 4)},
                "density_greedy_runtime_ms": {"mean": round(sum(dens_times) / len(dens_times), 4)},
                "value_greedy_runtime_ms": {"mean": round(sum(val_times) / len(val_times), 4)},
                "weight_greedy_runtime_ms": {"mean": round(sum(wt_times) / len(wt_times), 4)},
            }

        return {
            "name": "distribution_gap_sweep",
            "n": n,
            "capacity_ratio": capacity_ratio,
            "distributions": results_by_dist,
        }

    def run_capacity_alpha_sweep(self) -> Dict[str, Any]:
        """Evaluates optimality gap as a function of capacity ratio alpha in [0.2..0.8]."""
        alphas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        distributions = [
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ]
        n = 100
        alpha_data: Dict[str, List[Dict[str, Any]]] = {dist: [] for dist in distributions}

        for dist in distributions:
            for alpha in alphas:
                gaps: List[float] = []
                for seed_idx in range(self.trials):
                    inst_seed = SeedManager.derive_seed(self.base_seed, seed_idx, f"alpha_{dist}_{alpha}")
                    inst = generate_knapsack_instance(
                        n=n,
                        distribution=dist,
                        capacity_ratio=alpha,
                        seed=inst_seed,
                    )
                    _, res_dp = measure_execution_time(
                        lambda: solve_knapsack_dp(inst, space_optimized=True),
                        warmup_runs=self.warmup,
                        timed_trials=1,
                    )
                    _, res_mod = measure_execution_time(
                        lambda: solve_knapsack_modified_greedy(inst),
                        warmup_runs=self.warmup,
                        timed_trials=1,
                    )
                    v_opt = res_dp.total_value
                    v_mod = res_mod.total_value
                    gap = ((v_opt - v_mod) / v_opt * 100.0) if v_opt > 0 else 0.0
                    gaps.append(max(0.0, gap))

                mean_gap = sum(gaps) / len(gaps)
                std_gap = math.sqrt(sum((g - mean_gap) ** 2 for g in gaps) / (len(gaps) - 1)) if len(gaps) > 1 else 0.0
                alpha_data[dist].append({
                    "alpha": alpha,
                    "mean_gap_pct": round(mean_gap, 4),
                    "std_gap_pct": round(std_gap, 4),
                })

        return {
            "name": "capacity_alpha_sweep",
            "n": n,
            "alphas": alphas,
            "data": alpha_data,
        }

    def run_pareto_sweep(self, n: int = 50) -> Dict[str, Any]:
        """Computes Pareto frontier (Runtime in ms vs Optimality Gap %)."""
        capacity_ratio = 0.5
        algorithms = [
            ("Fractional LP (Upper Bound)", lambda inst: solve_knapsack_fractional(inst)),
            ("Modified Greedy", lambda inst: solve_knapsack_modified_greedy(inst)),
            ("Density Greedy", lambda inst: solve_knapsack_density_greedy(inst)),
            ("Value Greedy", lambda inst: solve_knapsack_value_greedy(inst)),
            ("Weight Greedy", lambda inst: solve_knapsack_weight_greedy(inst)),
            ("FPTAS (eps=0.1)", lambda inst: solve_knapsack_fptas(inst, epsilon=0.1)),
            ("Branch & Bound", lambda inst: solve_knapsack_branch_and_bound(inst)),
            ("0/1 Knapsack DP (1D)", lambda inst: solve_knapsack_dp(inst, space_optimized=True)),
            ("0/1 Knapsack DP (2D)", lambda inst: solve_knapsack_dp(inst, space_optimized=False)),
        ]

        pareto_points: List[Dict[str, Any]] = []
        for algo_name, solver in algorithms:
            times_ms: List[float] = []
            gaps: List[float] = []

            for seed_idx in range(self.trials):
                inst_seed = SeedManager.derive_seed(self.base_seed, seed_idx, f"pareto_{algo_name}")
                inst = generate_knapsack_instance(
                    n=n,
                    distribution="strongly-correlated",
                    capacity_ratio=capacity_ratio,
                    seed=inst_seed,
                )
                _, res_dp = measure_execution_time(
                    lambda: solve_knapsack_dp(inst, space_optimized=True),
                    warmup_runs=self.warmup,
                    timed_trials=1,
                )
                t_algo, res_algo = measure_execution_time(
                    lambda: solver(inst),
                    warmup_runs=self.warmup,
                    timed_trials=self.trials,
                )

                v_opt = res_dp.total_value
                v_algo = res_algo.total_value
                gap = 0.0 if "Fractional" in algo_name else (((v_opt - v_algo) / v_opt * 100.0) if v_opt > 0 else 0.0)
                times_ms.append(sum(t_algo) / len(t_algo) / 1_000_000)
                gaps.append(max(0.0, gap))

            pareto_points.append({
                "algorithm": algo_name,
                "runtime_ms": round(sum(times_ms) / len(times_ms), 4),
                "optimality_gap_pct": round(sum(gaps) / len(gaps), 4),
            })

        return {
            "name": "pareto_sweep",
            "n": n,
            "points": pareto_points,
        }

    def run_all(self) -> Dict[str, Any]:
        """Executes all benchmarks and aggregates results."""
        t_start = time.perf_counter()
        results = {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "base_seed": self.base_seed,
                "trials": self.trials,
                "warmup_runs": self.warmup,
                "python_version": sys.version,
            },
            "benchmarks": {
                "bruteforce_scaling": self.run_bruteforce_scaling(),
                "dp_scaling_vs_n": self.run_dp_scaling_vs_n(),
                "dp_scaling_vs_w": self.run_dp_scaling_vs_w(),
                "greedy_scaling_vs_n": self.run_greedy_scaling_vs_n(),
                "wis_dp_scaling_vs_n": self.run_wis_dp_scaling_vs_n(),
                "track_b_partitioning_scaling_vs_n": self.run_track_b_partitioning_scaling_vs_n(),
                "track_b_greedy_match_sweep": self.run_track_b_greedy_match_sweep(),
                "distribution_gap_sweep": self.run_distribution_gap_sweep(),
                "capacity_alpha_sweep": self.run_capacity_alpha_sweep(),
                "pareto_sweep": self.run_pareto_sweep(),
            },
        }
        elapsed = time.perf_counter() - t_start
        results["metadata"]["total_elapsed_sec"] = round(elapsed, 2)
        self.results = results
        return results

    def save_results(self, output_dir: str) -> Tuple[str, str]:
        """Saves benchmark results to JSON and CSV formats (exporting all sections)."""
        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(output_dir, "scaling_benchmarks.json")
        csv_path = os.path.join(output_dir, "scaling_benchmarks.csv")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2)

        headers = [
            "benchmark_name",
            "parameter_name",
            "parameter_value",
            "runs",
            "mean_ns",
            "std_ns",
            "mean_ms",
            "std_ms",
            "min_ns",
            "max_ns",
            "objective_value",
            "optimal_value",
            "optimality_gap_pct",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            benchmarks = self.results.get("benchmarks", {})
            for b_name, b_data in benchmarks.items():
                if not isinstance(b_data, dict):
                    continue
                if "measurements" in b_data:
                    for m in b_data.get("measurements", []):
                        writer.writerow([
                            b_name,
                            m.get("parameter_name", ""),
                            m.get("parameter_value", ""),
                            m.get("runs", ""),
                            m.get("mean_ns", ""),
                            m.get("std_ns", ""),
                            m.get("mean_ms", ""),
                            m.get("std_ms", ""),
                            m.get("min_ns", ""),
                            m.get("max_ns", ""),
                            m.get("objective_value", ""),
                            m.get("optimal_value", ""),
                            m.get("optimality_gap_pct", ""),
                        ])
                elif b_name == "distribution_gap_sweep" or "distributions" in b_data:
                    n_val = b_data.get("n", "")
                    for dist, d_info in b_data.get("distributions", {}).items():
                        for algo_key, gap_field, rt_field in (
                            ("modified_greedy", "modified_greedy_gap_pct", "greedy_runtime_ms"),
                            ("density_greedy", "density_greedy_gap_pct", "density_greedy_runtime_ms"),
                            ("value_greedy", "value_greedy_gap_pct", "value_greedy_runtime_ms"),
                            ("weight_greedy", "weight_greedy_gap_pct", "weight_greedy_runtime_ms"),
                        ):
                            if gap_field in d_info:
                                rt_mean = d_info.get(rt_field, {}).get("mean", "")
                                writer.writerow([
                                    b_name,
                                    f"{dist}:{algo_key}",
                                    n_val,
                                    self.trials,
                                    "",
                                    "",
                                    rt_mean,
                                    "",
                                    "",
                                    "",
                                    "",
                                    "",
                                    d_info[gap_field].get("mean", ""),
                                ])
                elif b_name == "capacity_alpha_sweep" or ("alphas" in b_data and "data" in b_data):
                    for dist, entries in b_data.get("data", {}).items():
                        for entry in entries:
                            writer.writerow([
                                b_name,
                                f"{dist}:alpha",
                                entry.get("alpha", ""),
                                self.trials,
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                "",
                                entry.get("mean_gap_pct", ""),
                            ])
                elif b_name == "pareto_sweep" or "points" in b_data:
                    n_val = b_data.get("n", "")
                    for pt in b_data.get("points", []):
                        writer.writerow([
                            b_name,
                            pt.get("algorithm", ""),
                            n_val,
                            self.trials,
                            "",
                            "",
                            pt.get("runtime_ms", ""),
                            "",
                            "",
                            "",
                            "",
                            "",
                            pt.get("optimality_gap_pct", ""),
                        ])
                elif b_name == "track_b_greedy_match_sweep" or "workloads" in b_data:
                    n_val = b_data.get("n", "")
                    for wl_name, wl_data in b_data.get("workloads", {}).items():
                        for rule, r_info in wl_data.items():
                            writer.writerow([
                                b_name,
                                f"{wl_name}:{rule}",
                                n_val,
                                self.trials,
                                "",
                                "",
                                r_info.get("mean_runtime_ms", ""),
                                "",
                                "",
                                "",
                                r_info.get("mean_weight_ratio", ""),
                                1.0,
                                r_info.get("mean_pct_gap", ""),
                            ])

        return json_path, csv_path
