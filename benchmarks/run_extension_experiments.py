"""
Advanced-Tier Extension Experiments Suite for Project P5: Cloud Resource Allocation.
Implements multi-seed empirical evaluations for Track A (Knapsack) and Track B (Interval Scheduling)
with full statistical rigor: mean, sample standard deviation, paired Student's t-test,
and Wilcoxon signed-rank test.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from cloud_resource_allocation.core.models import (
    KnapsackInstance,
    IntervalInstance,
    AllocationResult,
    IntervalResult,
)
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.core.stats import (
    calculate_mean,
    calculate_sample_std,
    betacf,
    regularized_incomplete_beta,
    t_distribution_two_tailed_p,
    paired_student_t_test,
    paired_t_test,
    wilcoxon_signed_rank_test,
)
from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_modified_greedy,
    solve_knapsack_density_greedy,
    solve_knapsack_fractional,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_greedy,
)

# Standard experimental seed suite (10 independent random seeds)
DEFAULT_SEEDS = [42, 137, 2024, 777, 999, 101, 202, 303, 404, 505]
QUICK_SEEDS = [42, 137]

TRACK_A_DISTRIBUTIONS = [
    "uncorrelated",
    "weakly_correlated",
    "strongly_correlated",
    "inverse_strongly_correlated",
    "subset_sum",
]

TRACK_A_CAPACITY_RATIOS = [0.2, 0.3, 0.5, 0.7, 0.8]
TRACK_A_SIZES = [10, 20, 50, 100, 200, 500, 1000]

TRACK_B_WORKLOADS = ["uniform", "bursty", "correlated"]
TRACK_B_SIZES = [10, 20, 50, 100, 200, 500, 1000]
TRACK_B_GREEDY_RULES = ["eft", "est", "sdf", "mwf", "density"]


def parse_seeds_arg(seeds_str: Optional[str]) -> Optional[List[int]]:
    """
    Parses a --seeds specification into a list of integer seeds (or None).
    Supports:
      - None -> None
      - Comma-separated integers (e.g. '42,137,2024')
      - Space-separated integers (e.g. '42 137')
      - Positive integer count N (e.g. '5' or '15'): uses DEFAULT_SEEDS[:N]
        and derives additional deterministic seeds via SeedManager.derive_seed
        when N > len(DEFAULT_SEEDS).
    Raises ValueError on empty, non-integer, or non-positive count inputs.
    """
    if seeds_str is None:
        return None
    raw = seeds_str.strip()
    if not raw:
        raise ValueError("Seed specification cannot be empty.")

    if "," in raw:
        parts = [p.strip() for p in raw.split(",")]
        if any(not p for p in parts):
            raise ValueError(f"Empty token in comma-separated seed list: {seeds_str!r}")
        return [int(p) for p in parts]

    tokens = raw.split()
    if len(tokens) > 1:
        return [int(tok) for tok in tokens]

    count = int(tokens[0])
    if count <= 0:
        raise ValueError(f"Seed count must be a positive integer, got {count}")
    if count <= len(DEFAULT_SEEDS):
        return list(DEFAULT_SEEDS[:count])
    extended = list(DEFAULT_SEEDS)
    for idx in range(len(DEFAULT_SEEDS), count):
        extended.append(SeedManager.derive_seed(42, idx, "experiment_seed"))
    return extended


# =============================================================================
# TRACK A EXPERIMENTS
# =============================================================================

def run_track_a_correlation_experiments(
    seeds: List[int],
    sizes: List[int],
    distributions: List[str],
    capacity_ratio: float = 0.5,
    r_range: int = 100,
) -> List[Dict[str, Any]]:
    """
    Executes Track A correlation gap evaluation across Martello-Toth & Pisinger distributions.
    Compares Exact DP, Modified Greedy, Pure Density Greedy, and Fractional LP relaxation.
    """
    records: List[Dict[str, Any]] = []

    for dist in distributions:
        for n in sizes:
            for seed in seeds:
                inst = generate_knapsack_instance(
                    n=n,
                    distribution=dist,
                    capacity_ratio=capacity_ratio,
                    r_range=r_range,
                    seed=seed,
                )

                # 1. Exact DP (Optimum ground truth)
                res_dp = solve_knapsack_dp(inst, space_optimized=True)
                opt_val = res_dp.total_value

                # 2. Modified Greedy (Provable 2-approximation)
                res_mod = solve_knapsack_modified_greedy(inst)

                # 3. Pure Density Greedy
                res_dens = solve_knapsack_density_greedy(inst)

                # 4. Fractional LP Relaxation
                res_frac = solve_knapsack_fractional(inst)

                solvers = [
                    ("dp", res_dp),
                    ("modified_greedy", res_mod),
                    ("density_greedy", res_dens),
                    ("fractional", res_frac),
                ]

                for algo_name, res in solvers:
                    val = res.total_value
                    if algo_name == "fractional":
                        # LP upper bound
                        abs_gap = max(0.0, val - opt_val)
                        pct_gap = (abs_gap / opt_val * 100.0) if opt_val > 0 else 0.0
                        approx_ratio = (val / opt_val) if opt_val > 0 else 1.0
                        exact_match = 1 if abs(val - opt_val) < 1e-6 else 0
                    else:
                        abs_gap = max(0.0, opt_val - val)
                        pct_gap = (abs_gap / opt_val * 100.0) if opt_val > 0 else 0.0
                        approx_ratio = (val / opt_val) if opt_val > 0 else 1.0
                        exact_match = 1 if abs(opt_val - val) < 1e-6 else 0

                    records.append({
                        "seed": seed,
                        "distribution": dist,
                        "n": n,
                        "capacity_ratio": capacity_ratio,
                        "capacity": inst.capacity,
                        "algorithm": algo_name,
                        "total_value": round(val, 4),
                        "opt_value": round(opt_val, 4),
                        "abs_gap": round(abs_gap, 4),
                        "pct_gap": round(pct_gap, 4),
                        "approx_ratio": round(approx_ratio, 6),
                        "exact_match": exact_match,
                        "total_demand": res.total_demand,
                        "admitted_count": len(res.selected_ids),
                        "execution_time_ns": res.execution_time_ns,
                    })

    return records


def run_track_a_capacity_scaling_experiments(
    seeds: List[int],
    capacity_ratios: List[float],
    distributions: List[str],
    problem_size: int = 100,
    r_range: int = 100,
) -> List[Dict[str, Any]]:
    """
    Executes Track A capacity ratio scaling sweep across alpha in {0.2, 0.3, 0.5, 0.7, 0.8}.
    Evaluates sensitivity of greedy optimality gaps to host resource contention.
    """
    records: List[Dict[str, Any]] = []

    for alpha in capacity_ratios:
        for dist in distributions:
            for seed in seeds:
                inst = generate_knapsack_instance(
                    n=problem_size,
                    distribution=dist,
                    capacity_ratio=alpha,
                    r_range=r_range,
                    seed=seed,
                )

                # Exact DP
                res_dp = solve_knapsack_dp(inst, space_optimized=True)
                opt_val = res_dp.total_value

                # Modified Greedy
                res_mod = solve_knapsack_modified_greedy(inst)

                # Density Greedy
                res_dens = solve_knapsack_density_greedy(inst)

                # Fractional
                res_frac = solve_knapsack_fractional(inst)

                solvers = [
                    ("dp", res_dp),
                    ("modified_greedy", res_mod),
                    ("density_greedy", res_dens),
                    ("fractional", res_frac),
                ]

                for algo_name, res in solvers:
                    val = res.total_value
                    if algo_name == "fractional":
                        abs_gap = max(0.0, val - opt_val)
                        pct_gap = (abs_gap / opt_val * 100.0) if opt_val > 0 else 0.0
                        approx_ratio = (val / opt_val) if opt_val > 0 else 1.0
                        exact_match = 1 if abs(val - opt_val) < 1e-6 else 0
                    else:
                        abs_gap = max(0.0, opt_val - val)
                        pct_gap = (abs_gap / opt_val * 100.0) if opt_val > 0 else 0.0
                        approx_ratio = (val / opt_val) if opt_val > 0 else 1.0
                        exact_match = 1 if abs(opt_val - val) < 1e-6 else 0

                    records.append({
                        "seed": seed,
                        "distribution": dist,
                        "n": problem_size,
                        "capacity_ratio": alpha,
                        "capacity": inst.capacity,
                        "algorithm": algo_name,
                        "total_value": round(val, 4),
                        "opt_value": round(opt_val, 4),
                        "abs_gap": round(abs_gap, 4),
                        "pct_gap": round(pct_gap, 4),
                        "approx_ratio": round(approx_ratio, 6),
                        "exact_match": exact_match,
                        "total_demand": res.total_demand,
                        "admitted_count": len(res.selected_ids),
                        "execution_time_ns": res.execution_time_ns,
                    })

    return records


# =============================================================================
# TRACK B EXPERIMENTS
# =============================================================================

def run_track_b_greedy_match_experiments(
    seeds: List[int],
    sizes: List[int],
    workloads: List[str],
) -> List[Dict[str, Any]]:
    """
    Executes Track B greedy rule match rate evaluation against Exact WIS DP optimum.
    Evaluates EFT, EST, SDF, and MWF across workload arrival patterns.
    """
    records: List[Dict[str, Any]] = []

    for workload in workloads:
        for n in sizes:
            for seed in seeds:
                inst = generate_interval_instance(
                    n=n,
                    distribution=workload,
                    seed=seed,
                )

                # Exact DP
                res_dp = solve_interval_dp(inst)
                opt_wt = res_dp.total_weight

                # Greedy Rules: EFT, EST, SDF, MWF
                solvers = [("dp", res_dp)]
                for rule in TRACK_B_GREEDY_RULES:
                    solvers.append((rule, solve_interval_greedy(inst, rule=rule)))

                for algo_name, res in solvers:
                    wt = res.total_weight
                    gap = max(0.0, opt_wt - wt)
                    pct_gap = (gap / opt_wt * 100.0) if opt_wt > 0 else 0.0
                    weight_ratio = (wt / opt_wt) if opt_wt > 0 else 1.0
                    exact_match = 1 if abs(opt_wt - wt) < 1e-6 else 0

                    records.append({
                        "seed": seed,
                        "workload": workload,
                        "n": n,
                        "algorithm": algo_name,
                        "total_weight": round(wt, 4),
                        "opt_weight": round(opt_wt, 4),
                        "weight_gap": round(gap, 4),
                        "pct_gap": round(pct_gap, 4),
                        "weight_ratio": round(weight_ratio, 6),
                        "exact_match": exact_match,
                        "num_selected": len(res.selected_ids),
                        "execution_time_ns": res.execution_time_ns,
                    })

    return records


# =============================================================================
# AGGREGATION & STATISTICAL SIGNIFICANCE SUMMARY
# =============================================================================

def aggregate_summary_statistics(
    correlation_records: List[Dict[str, Any]],
    capacity_records: List[Dict[str, Any]],
    track_b_records: List[Dict[str, Any]],
    seeds: List[int],
    quick: bool,
) -> Dict[str, Any]:
    """
    Aggregates experimental outputs across seeds:
    Computes mean (mu), sample standard deviation (sigma), exact match rates,
    and paired statistical significance tests (Student's t-test and Wilcoxon signed-rank test).
    """
    summary: Dict[str, Any] = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seeds_count": len(seeds),
            "seeds": seeds,
            "quick_mode": quick,
        },
        "track_a_correlation_summary": {},
        "track_a_capacity_scaling_summary": {},
        "track_a_significance_tests": {},
        "track_b_greedy_summary": {},
        "track_b_significance_tests": {},
    }

    # 1. Track A Correlation Summary (grouped by distribution, n, algorithm)
    grouped_a: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in correlation_records:
        key = (r["distribution"], r["n"], r["algorithm"])
        grouped_a.setdefault(key, []).append(r)

    for (dist, n, algo), rows in grouped_a.items():
        if dist not in summary["track_a_correlation_summary"]:
            summary["track_a_correlation_summary"][dist] = {}
        if str(n) not in summary["track_a_correlation_summary"][dist]:
            summary["track_a_correlation_summary"][dist][str(n)] = {}

        pct_gaps = [x["pct_gap"] for x in rows]
        abs_gaps = [x["abs_gap"] for x in rows]
        ratios = [x["approx_ratio"] for x in rows]
        exact_matches = [x["exact_match"] for x in rows]
        times_ns = [x["execution_time_ns"] for x in rows]

        summary["track_a_correlation_summary"][dist][str(n)][algo] = {
            "mean_pct_gap": round(calculate_mean(pct_gaps), 4),
            "std_pct_gap": round(calculate_sample_std(pct_gaps), 4),
            "mean_abs_gap": round(calculate_mean(abs_gaps), 4),
            "std_abs_gap": round(calculate_sample_std(abs_gaps), 4),
            "mean_approx_ratio": round(calculate_mean(ratios), 6),
            "std_approx_ratio": round(calculate_sample_std(ratios), 6),
            "exact_match_rate": round(calculate_mean(exact_matches), 4),
            "mean_time_ns": round(calculate_mean(times_ns), 2),
            "std_time_ns": round(calculate_sample_std(times_ns), 2),
        }

    # 2. Track A Capacity Scaling Summary (grouped by capacity_ratio, distribution, algorithm)
    grouped_cap: Dict[Tuple[float, str, str], List[Dict[str, Any]]] = {}
    for r in capacity_records:
        key = (r["capacity_ratio"], r["distribution"], r["algorithm"])
        grouped_cap.setdefault(key, []).append(r)

    for (alpha, dist, algo), rows in grouped_cap.items():
        alpha_str = f"{alpha:.2f}"
        if alpha_str not in summary["track_a_capacity_scaling_summary"]:
            summary["track_a_capacity_scaling_summary"][alpha_str] = {}
        if dist not in summary["track_a_capacity_scaling_summary"][alpha_str]:
            summary["track_a_capacity_scaling_summary"][alpha_str][dist] = {}

        pct_gaps = [x["pct_gap"] for x in rows]
        ratios = [x["approx_ratio"] for x in rows]
        exact_matches = [x["exact_match"] for x in rows]

        summary["track_a_capacity_scaling_summary"][alpha_str][dist][algo] = {
            "mean_pct_gap": round(calculate_mean(pct_gaps), 4),
            "std_pct_gap": round(calculate_sample_std(pct_gaps), 4),
            "mean_approx_ratio": round(calculate_mean(ratios), 6),
            "std_approx_ratio": round(calculate_sample_std(ratios), 6),
            "exact_match_rate": round(calculate_mean(exact_matches), 4),
        }

    # 3. Track A Statistical Significance Tests (Comparing distributions vs Uncorrelated baseline)
    # Target size: largest common size (e.g. n=100 or largest available)
    available_sizes = sorted(list({r["n"] for r in correlation_records}))
    test_n = available_sizes[-1] if available_sizes else 100

    for comp_dist in ["weakly_correlated", "strongly_correlated", "inverse_strongly_correlated", "subset_sum"]:
        comp_key = f"{comp_dist}_vs_uncorrelated_n{test_n}"
        summary["track_a_significance_tests"][comp_key] = {}

        for algo in ["modified_greedy", "density_greedy"]:
            # Extract paired arrays by seed
            seeds_ordered = sorted(seeds)
            gaps_comp = []
            gaps_base = []

            for s in seeds_ordered:
                r_comp = next((x for x in correlation_records if x["distribution"] == comp_dist and x["n"] == test_n and x["algorithm"] == algo and x["seed"] == s), None)
                r_base = next((x for x in correlation_records if x["distribution"] == "uncorrelated" and x["n"] == test_n and x["algorithm"] == algo and x["seed"] == s), None)
                if r_comp and r_base:
                    gaps_comp.append(r_comp["pct_gap"])
                    gaps_base.append(r_base["pct_gap"])

            if gaps_comp and gaps_base:
                t_res = paired_student_t_test(gaps_comp, gaps_base)
                w_res = wilcoxon_signed_rank_test(gaps_comp, gaps_base)
                summary["track_a_significance_tests"][comp_key][algo] = {
                    "sample_size": len(gaps_comp),
                    "mean_gap_tested_dist": round(calculate_mean(gaps_comp), 4),
                    "mean_gap_uncorrelated": round(calculate_mean(gaps_base), 4),
                    "paired_t_test": t_res,
                    "wilcoxon_test": w_res,
                }

    # 4. Track B Greedy Summary (grouped by workload, n, algorithm)
    grouped_b: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in track_b_records:
        key = (r["workload"], r["n"], r["algorithm"])
        grouped_b.setdefault(key, []).append(r)

    for (workload, n, algo), rows in grouped_b.items():
        if workload not in summary["track_b_greedy_summary"]:
            summary["track_b_greedy_summary"][workload] = {}
        if str(n) not in summary["track_b_greedy_summary"][workload]:
            summary["track_b_greedy_summary"][workload][str(n)] = {}

        weights = [x["total_weight"] for x in rows]
        gaps = [x["weight_gap"] for x in rows]
        pct_gaps = [x["pct_gap"] for x in rows]
        ratios = [x["weight_ratio"] for x in rows]
        exact_matches = [x["exact_match"] for x in rows]
        times_ns = [x["execution_time_ns"] for x in rows]

        summary["track_b_greedy_summary"][workload][str(n)][algo] = {
            "mean_total_weight": round(calculate_mean(weights), 4),
            "std_total_weight": round(calculate_sample_std(weights), 4),
            "mean_weight_gap": round(calculate_mean(gaps), 4),
            "std_weight_gap": round(calculate_sample_std(gaps), 4),
            "mean_pct_gap": round(calculate_mean(pct_gaps), 4),
            "std_pct_gap": round(calculate_sample_std(pct_gaps), 4),
            "mean_weight_ratio": round(calculate_mean(ratios), 6),
            "std_weight_ratio": round(calculate_sample_std(ratios), 6),
            "exact_match_rate": round(calculate_mean(exact_matches), 4),
            "mean_time_ns": round(calculate_mean(times_ns), 2),
            "std_time_ns": round(calculate_sample_std(times_ns), 2),
        }

    # 5. Track B Statistical Significance Tests (Comparing greedy heuristics, e.g. EFT vs MWF, EFT vs Density)
    test_b_n = sorted(list({r["n"] for r in track_b_records}))[-1] if track_b_records else 100
    for workload in ["uniform", "bursty", "correlated"]:
        for pair in [("eft", "est"), ("eft", "sdf"), ("eft", "mwf"), ("eft", "density"), ("mwf", "est"), ("mwf", "density")]:
            algo_x, algo_y = pair
            pair_key = f"{algo_x}_vs_{algo_y}_{workload}_n{test_b_n}"

            ratios_x = []
            ratios_y = []
            for s in sorted(seeds):
                rx = next((x for x in track_b_records if x["workload"] == workload and x["n"] == test_b_n and x["algorithm"] == algo_x and x["seed"] == s), None)
                ry = next((x for x in track_b_records if x["workload"] == workload and x["n"] == test_b_n and x["algorithm"] == algo_y and x["seed"] == s), None)
                if rx and ry:
                    ratios_x.append(rx["weight_ratio"])
                    ratios_y.append(ry["weight_ratio"])

            if ratios_x and ratios_y:
                t_res = paired_student_t_test(ratios_x, ratios_y)
                w_res = wilcoxon_signed_rank_test(ratios_x, ratios_y)
                summary["track_b_significance_tests"][pair_key] = {
                    "sample_size": len(ratios_x),
                    f"mean_ratio_{algo_x}": round(calculate_mean(ratios_x), 6),
                    f"mean_ratio_{algo_y}": round(calculate_mean(ratios_y), 6),
                    "paired_t_test": t_res,
                    "wilcoxon_test": w_res,
                }

    return summary


# =============================================================================
# CSV EXPORTERS
# =============================================================================

def write_csv(filepath: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    """Writes rows to CSV file with given headers."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# TOP-LEVEL EXPERIMENT RUNNER
# =============================================================================

def run_all_experiments(
    track: str = "both",
    seeds: Optional[List[int]] = None,
    quick: bool = False,
    output_dir: str = "data/experiments",
) -> Dict[str, Any]:
    """
    Orchestrates the entire extension experiments suite for Track A and Track B.
    Saves CSV and JSON artifacts into output_dir.

    Args:
        track: One of 'a', 'b', 'both'.
        seeds: List of random seeds (defaults to 10 seeds or 2 seeds if quick).
        quick: Fast mode for testing.
        output_dir: Destination folder for dataset files.

    Returns:
        Summary statistics dictionary.
    """
    os.makedirs(output_dir, exist_ok=True)

    if seeds is None:
        effective_seeds = QUICK_SEEDS if quick else DEFAULT_SEEDS
    else:
        effective_seeds = seeds

    sizes_a = [10, 20, 50] if quick else TRACK_A_SIZES
    sizes_b = [10, 20, 50] if quick else TRACK_B_SIZES
    capacity_ratios = [0.3, 0.5] if quick else TRACK_A_CAPACITY_RATIOS

    corr_records: List[Dict[str, Any]] = []
    cap_records: List[Dict[str, Any]] = []
    track_b_records: List[Dict[str, Any]] = []

    track_lower = track.lower()

    # Track A execution
    if track_lower in ("a", "both"):
        print(f"[*] Running Track A Correlation Experiments (sizes={sizes_a}, seeds={len(effective_seeds)})...")
        corr_records = run_track_a_correlation_experiments(
            seeds=effective_seeds,
            sizes=sizes_a,
            distributions=TRACK_A_DISTRIBUTIONS,
            capacity_ratio=0.5,
        )
        corr_csv = os.path.join(output_dir, "track_a_correlation_gaps.csv")
        corr_fields = [
            "seed", "distribution", "n", "capacity_ratio", "capacity", "algorithm",
            "total_value", "opt_value", "abs_gap", "pct_gap", "approx_ratio",
            "exact_match", "total_demand", "admitted_count", "execution_time_ns",
        ]
        write_csv(corr_csv, corr_fields, corr_records)
        print(f"    Saved {len(corr_records)} records to {corr_csv}")

        print(f"[*] Running Track A Capacity Scaling Experiments (ratios={capacity_ratios}, seeds={len(effective_seeds)})...")
        cap_problem_size = 50 if quick else 100
        cap_records = run_track_a_capacity_scaling_experiments(
            seeds=effective_seeds,
            capacity_ratios=capacity_ratios,
            distributions=TRACK_A_DISTRIBUTIONS,
            problem_size=cap_problem_size,
        )
        cap_csv = os.path.join(output_dir, "track_a_capacity_scaling.csv")
        cap_fields = [
            "seed", "distribution", "n", "capacity_ratio", "capacity", "algorithm",
            "total_value", "opt_value", "abs_gap", "pct_gap", "approx_ratio",
            "exact_match", "total_demand", "admitted_count", "execution_time_ns",
        ]
        write_csv(cap_csv, cap_fields, cap_records)
        print(f"    Saved {len(cap_records)} records to {cap_csv}")

    # Track B execution
    if track_lower in ("b", "both"):
        print(f"[*] Running Track B Greedy Match Rate Experiments (sizes={sizes_b}, seeds={len(effective_seeds)})...")
        track_b_records = run_track_b_greedy_match_experiments(
            seeds=effective_seeds,
            sizes=sizes_b,
            workloads=TRACK_B_WORKLOADS,
        )
        tb_csv = os.path.join(output_dir, "track_b_greedy_match_rates.csv")
        tb_fields = [
            "seed", "workload", "n", "algorithm", "total_weight", "opt_weight",
            "weight_gap", "pct_gap", "weight_ratio", "exact_match",
            "num_selected", "execution_time_ns",
        ]
        write_csv(tb_csv, tb_fields, track_b_records)
        print(f"    Saved {len(track_b_records)} records to {tb_csv}")

    # Aggregated Summary & Significance Tests
    print("[*] Computing Aggregated Summary Statistics & Statistical Significance Tests...")
    summary = aggregate_summary_statistics(
        correlation_records=corr_records,
        capacity_records=cap_records,
        track_b_records=track_b_records,
        seeds=effective_seeds,
        quick=quick,
    )

    summary_json = os.path.join(output_dir, "summary_statistics.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"    Saved summary statistics to {summary_json}")

    return summary


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================

def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parses command-line arguments for experiment benchmarks runner."""
    parser = argparse.ArgumentParser(
        description="Run Advanced-Tier Extension Experiments for Cloud Resource Allocation"
    )
    parser.add_argument(
        "--track",
        choices=["a", "b", "both"],
        default="both",
        help="Track to evaluate (default: both)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seed list or integer count of default seeds (default: 10, or 2 if --quick)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast verification subset with smaller problem sizes and 2 seeds",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/experiments",
        help="Output directory for CSV and JSON files (default: data/experiments)",
    )
    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> None:
    """Entry point for standalone execution."""
    opts = parse_args(args)

    try:
        seeds_list = parse_seeds_arg(opts.seeds)
        t0 = time.time()
        run_all_experiments(
            track=opts.track,
            seeds=seeds_list,
            quick=opts.quick,
            output_dir=opts.output_dir,
        )
        print(f"\n[+] Extension Experiments completed successfully in {time.time() - t0:.2f} seconds.")
    except Exception as ex:
        print(f"Error running extension experiments: {ex}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
