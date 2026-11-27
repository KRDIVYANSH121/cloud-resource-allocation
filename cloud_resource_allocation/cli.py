"""
Unified Command-Line Interface (CLI) Harness for Cloud Resource Allocation.
Provides commands for Track A (Knapsack), Track B (Interval Scheduling),
automated brute-force oracle verification, side-by-side solver comparison,
scaling benchmarks, extension experiments, publication plot generation, and
the interactive web dashboard server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from cloud_resource_allocation.core.models import (
    AllocationResult,
    IntervalInstance,
    IntervalResult,
    JobInterval,
    KnapsackInstance,
    VMRequest,
)
from cloud_resource_allocation.core.oracle_verifier import OracleVerifier
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_branch_and_bound,
    solve_knapsack_brute_force,
    solve_knapsack_density_greedy,
    solve_knapsack_dp,
    solve_knapsack_fptas,
    solve_knapsack_fractional,
    solve_knapsack_modified_greedy,
    solve_knapsack_value_greedy,
    solve_knapsack_weight_greedy,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_brute_force,
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning_detailed,
)


def _load_knapsack_from_json(
    path: str, capacity_override: Optional[int] = None
) -> KnapsackInstance:
    """Loads and validates a Track A KnapsackInstance from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object.")
    if "requests" not in payload or not isinstance(payload["requests"], list):
        raise ValueError("Input JSON must contain a 'requests' list.")

    raw_cap = capacity_override if capacity_override is not None else payload.get("capacity")
    if raw_cap is None or isinstance(raw_cap, bool) or not isinstance(raw_cap, int):
        raise ValueError("Knapsack 'capacity' must be a non-negative integer.")

    requests: List[VMRequest] = []
    for idx, item in enumerate(payload["requests"]):
        if not isinstance(item, dict):
            raise ValueError(f"Request entry at index {idx} must be an object.")
        req_id = item.get("id", idx + 1)
        if "demand" not in item or "value" not in item:
            raise ValueError(f"Request entry at index {idx} must include 'demand' and 'value'.")
        requests.append(
            VMRequest(
                id=req_id,
                demand=item["demand"],
                value=item["value"],
            )
        )
    return KnapsackInstance(requests=requests, capacity=raw_cap)


def _load_intervals_from_json(
    path: str, unweighted: bool = False
) -> IntervalInstance:
    """Loads and validates a Track B IntervalInstance from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Input JSON root must be an object.")

    raw_jobs = payload.get("jobs", payload.get("intervals"))
    if not isinstance(raw_jobs, list):
        raise ValueError("Input JSON must contain a 'jobs' (or 'intervals') list.")

    jobs: List[JobInterval] = []
    for idx, item in enumerate(raw_jobs):
        if not isinstance(item, dict):
            raise ValueError(f"Job entry at index {idx} must be an object.")
        job_id = item.get("id", idx + 1)
        if "start" not in item or "finish" not in item:
            raise ValueError(f"Job entry at index {idx} must include 'start' and 'finish'.")
        weight = 1.0 if unweighted else item.get("weight")
        if weight is None:
            raise ValueError(f"Job entry at index {idx} must include 'weight' (or pass --unweighted).")
        jobs.append(
            JobInterval(
                id=job_id,
                start=item["start"],
                finish=item["finish"],
                weight=weight,
            )
        )
    return IntervalInstance(jobs=jobs)


def _run_track_a_suite(
    instance: KnapsackInstance, epsilon: float = 0.1
) -> Dict[str, Any]:
    """Runs all Track A solvers on an instance and returns comparison metrics."""
    solvers: List[tuple[str, Any]] = [
        ("dp", lambda: solve_knapsack_dp(instance, space_optimized=False)),
        ("dp-1d", lambda: solve_knapsack_dp(instance, space_optimized=True)),
        ("branch-and-bound", lambda: solve_knapsack_branch_and_bound(instance)),
        ("fptas", lambda: solve_knapsack_fptas(instance, epsilon=epsilon)),
        ("modified-greedy", lambda: solve_knapsack_modified_greedy(instance)),
        ("density-greedy", lambda: solve_knapsack_density_greedy(instance)),
        ("value-greedy", lambda: solve_knapsack_value_greedy(instance)),
        ("weight-greedy", lambda: solve_knapsack_weight_greedy(instance)),
        ("fractional", lambda: solve_knapsack_fractional(instance)),
    ]
    if instance.n <= 20:
        solvers.append(("brute-force", lambda: solve_knapsack_brute_force(instance)))

    raw_results: Dict[str, AllocationResult] = {}
    for name, fn in solvers:
        raw_results[name] = fn()

    opt_val = raw_results["dp"].total_value
    formatted: Dict[str, Any] = {}
    for name, res in raw_results.items():
        if name == "fractional":
            gap_pct = (
                max(0.0, ((res.total_value - opt_val) / opt_val) * 100.0)
                if opt_val > 0
                else 0.0
            )
        else:
            gap_pct = (
                max(0.0, ((opt_val - res.total_value) / opt_val) * 100.0)
                if opt_val > 0
                else 0.0
            )
        entry: Dict[str, Any] = {
            "selected_ids": res.selected_ids,
            "total_demand": res.total_demand,
            "total_value": round(res.total_value, 4),
            "execution_time_ns": res.execution_time_ns,
            "is_exact": res.is_exact,
            "optimality_gap_pct": round(gap_pct, 4),
        }
        if res.fractional_allocations:
            entry["fractional_allocations"] = {
                str(k): round(v, 4) for k, v in res.fractional_allocations.items()
            }
        formatted[name] = entry
    return formatted


def _run_track_b_suite(instance: IntervalInstance) -> Dict[str, Any]:
    """Runs all Track B scheduling solvers + partitioning on an instance."""
    solvers: List[tuple[str, Any]] = [
        ("dp", lambda: solve_interval_dp(instance)),
        ("eft", lambda: solve_interval_greedy(instance, rule="eft")),
        ("est", lambda: solve_interval_greedy(instance, rule="est")),
        ("sdf", lambda: solve_interval_greedy(instance, rule="sdf")),
        ("mwf", lambda: solve_interval_greedy(instance, rule="mwf")),
        ("density", lambda: solve_interval_greedy(instance, rule="density")),
    ]
    if instance.n <= 20:
        solvers.append(("brute-force", lambda: solve_interval_brute_force(instance)))

    raw_results: Dict[str, IntervalResult] = {}
    for name, fn in solvers:
        raw_results[name] = fn()

    opt_weight = raw_results["dp"].total_weight
    results_dict: Dict[str, Any] = {}
    for name, res in raw_results.items():
        gap_pct = (
            max(0.0, ((opt_weight - res.total_weight) / opt_weight) * 100.0)
            if opt_weight > 0
            else 0.0
        )
        results_dict[name] = {
            "selected_ids": res.selected_ids,
            "total_weight": round(res.total_weight, 4),
            "execution_time_ns": res.execution_time_ns,
            "is_exact": res.is_exact,
            "optimality_gap_pct": round(gap_pct, 4),
        }

    part = solve_interval_partitioning_detailed(instance)
    partitioning_dict = {
        "machines_required": part.num_machines,
        "num_machines": part.num_machines,
        "max_concurrency": part.max_concurrency,
        "utilization": round(part.utilization, 6),
        "allocations": {str(k): v for k, v in part.machines.items()},
        "execution_time_ns": part.execution_time_ns,
        "is_exact": part.is_exact,
    }
    return {"results": results_dict, "partitioning": partitioning_dict}


def run_track_a(args: argparse.Namespace) -> int:
    """Executes Track A Knapsack solver."""
    if args.capacity is not None and args.capacity < 0:
        print(f"Error: Knapsack capacity cannot be negative, got {args.capacity}", file=sys.stderr)
        return 1

    input_file = getattr(args, "input_file", None)
    if input_file:
        try:
            instance = _load_knapsack_from_json(input_file, capacity_override=args.capacity)
        except Exception as ex:
            print(f"Error loading Track A input file '{input_file}': {ex}", file=sys.stderr)
            return 1
        dist_label = "custom"
        seed_label: Optional[int] = None
    else:
        if args.n <= 0:
            print(f"Error: Item count n must be positive, got {args.n}", file=sys.stderr)
            return 1
        SeedManager.set_seed(args.seed)
        try:
            instance = generate_knapsack_instance(
                n=args.n,
                distribution=args.distribution,
                capacity=args.capacity,
                seed=args.seed,
            )
        except Exception as ex:
            print(f"Error generating knapsack instance: {ex}", file=sys.stderr)
            return 1
        dist_label = args.distribution
        seed_label = args.seed

    algo = args.algorithm.lower().replace("_", "-")
    if algo == "bnb":
        algo = "branch-and-bound"
    epsilon = getattr(args, "epsilon", 0.1)
    use_json = getattr(args, "json", False) or args.format == "json"

    if algo == "all":
        try:
            suite_results = _run_track_a_suite(instance, epsilon=epsilon)
        except Exception as ex:
            print(f"Error executing Track A solver suite: {ex}", file=sys.stderr)
            return 1

        if use_json:
            output = {
                "track": "A",
                "algorithm": "all",
                "n": instance.n,
                "capacity": instance.capacity,
                "distribution": dist_label,
                "seed": seed_label,
                "results": suite_results,
            }
            print(json.dumps(output, indent=2))
        else:
            print("=" * 72)
            print("  Track A: Spatial Capacity Packing — All Solvers Comparison")
            print("=" * 72)
            print(f"Items (n): {instance.n} | Capacity (W): {instance.capacity} | Dist: {dist_label}")
            print("-" * 72)
            print(f"{'Algorithm':<20} {'Value':>12} {'Demand':>10} {'Gap %':>9} {'Time (ms)':>12} {'Exact':>7}")
            print("-" * 72)
            for name, entry in suite_results.items():
                print(
                    f"{name:<20} {entry['total_value']:>12.4f} {entry['total_demand']:>10d} "
                    f"{entry['optimality_gap_pct']:>8.3f}% {entry['execution_time_ns'] / 1_000_000:>12.3f} "
                    f"{str(entry['is_exact']):>7}"
                )
            print("=" * 72)
        return 0

    try:
        if algo == "dp":
            res = solve_knapsack_dp(instance, space_optimized=False)
        elif algo == "dp-1d":
            res = solve_knapsack_dp(instance, space_optimized=True)
        elif algo == "fractional":
            res = solve_knapsack_fractional(instance)
        elif algo in ("modified-greedy", "modified"):
            res = solve_knapsack_modified_greedy(instance)
        elif algo in ("density-greedy", "density", "greedy"):
            res = solve_knapsack_density_greedy(instance)
        elif algo == "value-greedy":
            res = solve_knapsack_value_greedy(instance)
        elif algo == "weight-greedy":
            res = solve_knapsack_weight_greedy(instance)
        elif algo == "fptas":
            res = solve_knapsack_fptas(instance, epsilon=epsilon)
        elif algo == "branch-and-bound":
            res = solve_knapsack_branch_and_bound(instance)
        elif algo == "brute-force":
            res = solve_knapsack_brute_force(instance)
        else:
            print(f"Error: Unknown algorithm '{args.algorithm}'", file=sys.stderr)
            return 1
    except Exception as ex:
        print(f"Error executing Track A '{algo}' solver: {ex}", file=sys.stderr)
        return 1

    if use_json:
        output: Dict[str, Any] = {
            "track": "A",
            "algorithm": algo,
            "n": instance.n,
            "capacity": instance.capacity,
            "distribution": dist_label,
            "seed": seed_label,
            "selected_ids": res.selected_ids,
            "total_demand": res.total_demand,
            "total_value": round(res.total_value, 4),
            "execution_time_ns": res.execution_time_ns,
            "is_exact": res.is_exact,
        }
        if res.fractional_allocations:
            output["fractional_allocations"] = {
                str(k): round(v, 4) for k, v in res.fractional_allocations.items()
            }
        print(json.dumps(output, indent=2))
    else:
        print("=" * 60)
        print("  Track A: Spatial Capacity Packing (Knapsack VM Allocation)")
        print("=" * 60)
        print(f"Algorithm:        {algo}")
        print(f"Items (n):        {instance.n}")
        print(f"Host Capacity:    {instance.capacity}")
        print(f"Distribution:     {dist_label}")
        print(f"Random Seed:      {seed_label}")
        print("-" * 60)
        print(f"Admitted VMs:     {len(res.selected_ids)} / {instance.n}")
        print(f"Selected IDs:     {res.selected_ids[:20]}{'...' if len(res.selected_ids) > 20 else ''}")
        print(
            f"Total Demand:     {res.total_demand} / {instance.capacity} ({(res.total_demand / instance.capacity * 100):.1f}% utilization)"
            if instance.capacity > 0
            else f"Total Demand:     {res.total_demand}"
        )
        print(f"Total Value:      {res.total_value:.4f}")
        print(f"Solver Time:      {res.execution_time_ns / 1_000_000:.3f} ms ({res.execution_time_ns:,} ns)")
        print(f"Exact Solution:   {res.is_exact}")
        print("=" * 60)

    return 0


def run_track_b(args: argparse.Namespace) -> int:
    """Executes Track B Interval Scheduling solver."""
    input_file = getattr(args, "input_file", None)
    unweighted = getattr(args, "unweighted", False)

    if input_file:
        try:
            instance = _load_intervals_from_json(input_file, unweighted=unweighted)
        except Exception as ex:
            print(f"Error loading Track B input file '{input_file}': {ex}", file=sys.stderr)
            return 1
        dist_label = "custom"
        seed_label: Optional[int] = None
    else:
        if args.n <= 0:
            print(f"Error: Job count n must be positive, got {args.n}", file=sys.stderr)
            return 1
        SeedManager.set_seed(args.seed)
        try:
            instance = generate_interval_instance(
                n=args.n,
                distribution=args.distribution,
                seed=args.seed,
                unweighted=unweighted,
            )
        except Exception as ex:
            print(f"Error generating interval instance: {ex}", file=sys.stderr)
            return 1
        dist_label = args.distribution
        seed_label = args.seed

    algo = args.algorithm.lower().replace("_", "-")
    use_json = getattr(args, "json", False) or args.format == "json"

    if algo == "all":
        try:
            suite_data = _run_track_b_suite(instance)
        except Exception as ex:
            print(f"Error executing Track B solver suite: {ex}", file=sys.stderr)
            return 1

        if use_json:
            output = {
                "track": "B",
                "algorithm": "all",
                "n": instance.n,
                "distribution": dist_label,
                "seed": seed_label,
                "results": suite_data["results"],
                "partitioning": suite_data["partitioning"],
            }
            print(json.dumps(output, indent=2))
        else:
            print("=" * 72)
            print("  Track B: Temporal Conflict Scheduling — All Solvers Comparison")
            print("=" * 72)
            print(f"Jobs (n): {instance.n} | Distribution: {dist_label}")
            print("-" * 72)
            print(f"{'Algorithm':<18} {'Weight':>12} {'Selected':>10} {'Gap %':>9} {'Time (ms)':>12} {'Exact':>7}")
            print("-" * 72)
            for name, entry in suite_data["results"].items():
                print(
                    f"{name:<18} {entry['total_weight']:>12.4f} {len(entry['selected_ids']):>10d} "
                    f"{entry['optimality_gap_pct']:>8.3f}% {entry['execution_time_ns'] / 1_000_000:>12.3f} "
                    f"{str(entry['is_exact']):>7}"
                )
            p = suite_data["partitioning"]
            print("-" * 72)
            print(
                f"Partitioning: machines={p['num_machines']}, "
                f"max_concurrency={p['max_concurrency']}, utilization={p['utilization']:.4f}"
            )
            print("=" * 72)
        return 0

    if algo == "partitioning":
        part = solve_interval_partitioning_detailed(instance)
        if use_json:
            output = {
                "track": "B",
                "algorithm": "partitioning",
                "n": instance.n,
                "distribution": dist_label,
                "seed": seed_label,
                "machines_required": part.num_machines,
                "num_machines": part.num_machines,
                "max_concurrency": part.max_concurrency,
                "utilization": round(part.utilization, 6),
                "allocations": {str(k): v for k, v in part.machines.items()},
                "execution_time_ns": part.execution_time_ns,
                "is_exact": part.is_exact,
            }
            print(json.dumps(output, indent=2))
        else:
            print("=" * 60)
            print("  Track B: Multi-Machine Interval Partitioning")
            print("=" * 60)
            print(f"Total Jobs (n):     {instance.n}")
            print(f"Machines Required:  {part.num_machines}")
            print(f"Max Concurrency:    {part.max_concurrency}")
            print(f"Utilization:        {part.utilization:.4f}")
            print(f"Execution Time:     {part.execution_time_ns / 1_000_000:.3f} ms")
            print("-" * 60)
            for m_id, job_ids in list(part.machines.items())[:10]:
                print(f"  Machine {m_id:2d}: {len(job_ids)} jobs -> {job_ids[:10]}{'...' if len(job_ids) > 10 else ''}")
            if len(part.machines) > 10:
                print(f"  ... and {len(part.machines) - 10} more machines")
            print("=" * 60)
        return 0

    resolved_rule: Optional[str] = None
    try:
        if algo == "dp":
            res = solve_interval_dp(instance)
        elif algo in ("eft", "est", "sdf", "mwf", "density"):
            resolved_rule = algo
            res = solve_interval_greedy(instance, rule=algo)
        elif algo == "greedy":
            resolved_rule = getattr(args, "rule", "eft").lower()
            if resolved_rule not in ("eft", "est", "sdf", "mwf", "density"):
                print(f"Error: Unknown greedy rule '{resolved_rule}'", file=sys.stderr)
                return 1
            res = solve_interval_greedy(instance, rule=resolved_rule)
        elif algo == "brute-force":
            res = solve_interval_brute_force(instance)
        else:
            print(f"Error: Unknown algorithm '{args.algorithm}'", file=sys.stderr)
            return 1
    except Exception as ex:
        print(f"Error executing Track B '{algo}' solver: {ex}", file=sys.stderr)
        return 1

    if use_json:
        output = {
            "track": "B",
            "algorithm": algo,
            "n": instance.n,
            "distribution": dist_label,
            "seed": seed_label,
            "selected_ids": res.selected_ids,
            "total_weight": round(res.total_weight, 4),
            "execution_time_ns": res.execution_time_ns,
            "is_exact": res.is_exact,
        }
        if resolved_rule is not None:
            output["rule"] = resolved_rule
        print(json.dumps(output, indent=2))
    else:
        print("=" * 60)
        print("  Track B: Temporal Conflict Scheduling (Interval Scheduling)")
        print("=" * 60)
        print(f"Algorithm:        {algo}" + (f" (rule={resolved_rule})" if resolved_rule else ""))
        print(f"Total Jobs (n):   {instance.n}")
        print(f"Distribution:     {dist_label}")
        print(f"Random Seed:      {seed_label}")
        print("-" * 60)
        print(f"Scheduled Jobs:   {len(res.selected_ids)} / {instance.n}")
        print(f"Selected IDs:     {res.selected_ids[:20]}{'...' if len(res.selected_ids) > 20 else ''}")
        print(f"Total Weight:     {res.total_weight:.4f}")
        print(f"Solver Time:      {res.execution_time_ns / 1_000_000:.3f} ms ({res.execution_time_ns:,} ns)")
        print(f"Exact Solution:   {res.is_exact}")
        print("=" * 60)

    return 0


def run_verify(args: argparse.Namespace) -> int:
    """Executes automated brute-force oracle verification suite."""
    track = args.track.lower()
    num_instances = getattr(args, "instances", 10)
    explicit_n = getattr(args, "n", None)
    raw_max_n = getattr(args, "max_n", 16)
    base_seed = args.seed

    if num_instances <= 0:
        print(f"Error: --instances must be a positive integer, got {num_instances}", file=sys.stderr)
        return 1
    if explicit_n is not None:
        if explicit_n <= 0:
            print(f"Error: --n must be a positive integer, got {explicit_n}", file=sys.stderr)
            return 1
        if explicit_n > 20:
            print(
                f"Error: Brute-force oracle verification requires n <= 20, got --n {explicit_n}.",
                file=sys.stderr,
            )
            return 1
        max_n = explicit_n
    else:
        if raw_max_n <= 0:
            print(f"Error: --max-n must be a positive integer, got {raw_max_n}", file=sys.stderr)
            return 1
        if raw_max_n > 20:
            print(
                f"Error: Brute-force oracle verification requires max-n <= 20, got --max-n {raw_max_n}.",
                file=sys.stderr,
            )
            return 1
        max_n = raw_max_n

    print("=" * 65)
    print("  Automated Brute-Force Oracle & Invariant Verification Suite")
    print("=" * 65)
    print(f"Track:           {track.upper()}")
    print(f"Instances:       {num_instances} per track/distribution")
    print(f"Max n:           {max_n} (within 2^20 complexity limit)")
    print(f"Base Seed:       {base_seed}")
    print("-" * 65)

    passed_tests = 0
    total_tests = 0
    failures: List[tuple[str, str]] = []

    def _record_verification(label: str, report: Any) -> bool:
        nonlocal passed_tests
        if isinstance(report, dict):
            if report.get("passed") is True:
                passed_tests += 1
                return True
            errs = report.get("errors") or ["Verification failed"]
            failures.append((label, "; ".join(str(e) for e in errs)))
            return False
        passed_tests += 1
        return True

    # Verify Track A
    if track in ("a", "both"):
        track_a_total = 0
        track_a_passed = 0
        distributions = [
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ]
        for dist in distributions:
            for idx in range(num_instances):
                total_tests += 1
                track_a_total += 1
                inst_seed = SeedManager.derive_seed(base_seed, idx, f"track_a_{dist}")
                n = max_n if explicit_n is not None else max(3, (idx % max_n) + 1)
                inst = generate_knapsack_instance(
                    n=n,
                    distribution=dist,
                    capacity_ratio=0.5,
                    seed=inst_seed,
                )
                label = f"Track A [{dist}] n={n} seed={inst_seed}"
                try:
                    report = OracleVerifier.verify_track_a(inst)
                    if _record_verification(label, report):
                        track_a_passed += 1
                except Exception as ex:
                    failures.append((label, str(ex)))

        if track_a_passed == track_a_total:
            print(f"  [Track A] PASS: Completed {track_a_total} instances across all distributions.")
        else:
            print(f"  [Track A] FAIL: {track_a_passed}/{track_a_total} instances passed.")

    # Verify Track B
    if track in ("b", "both"):
        track_b_total = 0
        track_b_passed = 0
        distributions = ["uniform", "bursty", "correlated"]
        for dist in distributions:
            for idx in range(num_instances):
                total_tests += 1
                track_b_total += 1
                inst_seed = SeedManager.derive_seed(base_seed, idx, f"track_b_{dist}")
                n = max_n if explicit_n is not None else max(3, (idx % max_n) + 1)
                inst = generate_interval_instance(
                    n=n,
                    distribution=dist,
                    seed=inst_seed,
                )
                label = f"Track B [{dist}] n={n} seed={inst_seed}"
                try:
                    report = OracleVerifier.verify_track_b(inst)
                    if _record_verification(label, report):
                        track_b_passed += 1
                except Exception as ex:
                    failures.append((label, str(ex)))

        # Also verify unweighted EFT instances
        for idx in range(num_instances):
            total_tests += 1
            track_b_total += 1
            inst_seed = SeedManager.derive_seed(base_seed, idx, "track_b_unweighted")
            n = max_n if explicit_n is not None else max(3, (idx % max_n) + 1)
            inst = generate_interval_instance(
                n=n,
                distribution="uniform",
                seed=inst_seed,
                unweighted=True,
            )
            label = f"Track B [unweighted] n={n} seed={inst_seed}"
            try:
                report = OracleVerifier.verify_track_b(inst)
                if _record_verification(label, report):
                    track_b_passed += 1
            except Exception as ex:
                failures.append((label, str(ex)))

        if track_b_passed == track_b_total:
            print(f"  [Track B] PASS: Completed {track_b_total} instances (including unweighted EFT checks).")
        else:
            print(f"  [Track B] FAIL: {track_b_passed}/{track_b_total} instances passed.")

    print("-" * 65)
    print(f"Verification Result: {passed_tests} / {total_tests} passed.")

    if failures:
        print("\nFAILURES DETECTED:")
        for test_name, reason in failures:
            print(f"  - {test_name}: {reason}")
        print("=" * 65)
        return 1
    else:
        print("ALL ORACLE & INVARIANT VERIFICATION CHECKS PASSED SUCCESSFULLY (PASS).")
        print("=" * 65)
        return 0


def run_benchmark(args: argparse.Namespace) -> int:
    """Executes high-precision empirical scaling benchmark runner."""
    from cloud_resource_allocation.core.benchmark_runner import ScalingBenchmarkSuite

    if args.trials <= 0:
        print(f"Error: --trials must be a positive integer, got {args.trials}", file=sys.stderr)
        return 1
    if args.warmup < 0:
        print(f"Error: --warmup must be a non-negative integer, got {args.warmup}", file=sys.stderr)
        return 1

    suite_choice = getattr(args, "suite", "all").lower()
    if args.sizes is not None:
        if len(args.sizes) == 0 or any(s <= 0 for s in args.sizes):
            print(f"Error: --sizes must contain positive integers, got {args.sizes}", file=sys.stderr)
            return 1
        if suite_choice == "bruteforce" and any(s > 20 for s in args.sizes):
            print(
                f"Error: Brute-force scaling requires sizes <= 20, got {args.sizes}",
                file=sys.stderr,
            )
            return 1

    print("=" * 65)
    print("  High-Precision Empirical Scaling Benchmark Runner")
    print("=" * 65)
    print(f"Track:           {args.track.upper()}")
    print(f"Suite:           {suite_choice}")
    print(f"Trials:          {args.trials} per configuration (mean ± std dev)")
    print(f"Warmup Runs:     {args.warmup}")
    print(f"Random Seed:     {args.seed}")
    output_dir = getattr(args, "output_dir", None) or getattr(args, "output", "data/benchmarks")
    print(f"Output Dir:      {output_dir}")
    print("-" * 65)

    suite = ScalingBenchmarkSuite(base_seed=args.seed, trials=args.trials, warmup=args.warmup)
    t_start = time.perf_counter()

    try:
        benchmarks: Dict[str, Any] = {}
        if suite_choice == "all":
            if args.track == "both" and args.sizes is None:
                suite.run_all()
                json_path, csv_path = suite.save_results(output_dir)
                print("-" * 65)
                print(f"Benchmark results successfully saved to:\n  - JSON: {json_path}\n  - CSV:  {csv_path}")
                print("=" * 65)
                return 0

            if args.track in ("a", "both"):
                bf_sizes = [s for s in args.sizes if s <= 20] if args.sizes is not None else None
                if args.sizes is not None and not bf_sizes:
                    print(
                        "Warning: All --sizes exceed brute-force limit n=20; using [5, 8, 10, 12] for bruteforce_scaling.",
                        file=sys.stderr,
                    )
                    bf_sizes = [5, 8, 10, 12]
                benchmarks["bruteforce_scaling"] = suite.run_bruteforce_scaling(bf_sizes)
                benchmarks["dp_scaling_vs_n"] = suite.run_dp_scaling_vs_n(args.sizes)
                benchmarks["dp_scaling_vs_w"] = suite.run_dp_scaling_vs_w(None)
                benchmarks["greedy_scaling_vs_n"] = suite.run_greedy_scaling_vs_n(args.sizes)
                benchmarks["distribution_gap_sweep"] = suite.run_distribution_gap_sweep()
                benchmarks["capacity_alpha_sweep"] = suite.run_capacity_alpha_sweep()
                benchmarks["pareto_sweep"] = suite.run_pareto_sweep()

            if args.track in ("b", "both"):
                benchmarks["wis_dp_scaling_vs_n"] = suite.run_wis_dp_scaling_vs_n(args.sizes)
                benchmarks["track_b_partitioning_scaling_vs_n"] = suite.run_track_b_partitioning_scaling_vs_n(args.sizes)
                benchmarks["track_b_greedy_match_sweep"] = suite.run_track_b_greedy_match_sweep()
        elif suite_choice == "bruteforce":
            benchmarks["bruteforce_scaling"] = suite.run_bruteforce_scaling(args.sizes)
        elif suite_choice == "dp":
            benchmarks["dp_scaling_vs_n"] = suite.run_dp_scaling_vs_n(args.sizes)
            benchmarks["dp_scaling_vs_w"] = suite.run_dp_scaling_vs_w(args.sizes)
        elif suite_choice == "greedy":
            benchmarks["greedy_scaling_vs_n"] = suite.run_greedy_scaling_vs_n(args.sizes)
        elif suite_choice == "wis":
            benchmarks["wis_dp_scaling_vs_n"] = suite.run_wis_dp_scaling_vs_n(args.sizes)
        elif suite_choice == "track-b-partitioning":
            benchmarks["track_b_partitioning_scaling_vs_n"] = suite.run_track_b_partitioning_scaling_vs_n(args.sizes)
        elif suite_choice == "track-b-greedy":
            benchmarks["track_b_greedy_match_sweep"] = suite.run_track_b_greedy_match_sweep()
        elif suite_choice == "distributions":
            benchmarks["distribution_gap_sweep"] = suite.run_distribution_gap_sweep()
        elif suite_choice == "capacity":
            benchmarks["capacity_alpha_sweep"] = suite.run_capacity_alpha_sweep()
        elif suite_choice == "pareto":
            benchmarks["pareto_sweep"] = suite.run_pareto_sweep()

        elapsed = time.perf_counter() - t_start
        suite.results = {
            "metadata": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                "base_seed": args.seed,
                "trials": args.trials,
                "warmup_runs": args.warmup,
                "python_version": sys.version,
                "track": args.track,
                "suite": suite_choice,
                "total_elapsed_sec": round(elapsed, 2),
            },
            "benchmarks": benchmarks,
        }

        json_path, csv_path = suite.save_results(output_dir)
        print("-" * 65)
        print(f"Benchmark results successfully saved to:\n  - JSON: {json_path}\n  - CSV:  {csv_path}")
        print("=" * 65)
        return 0
    except Exception as ex:
        print(f"Error running benchmark suite: {ex}", file=sys.stderr)
        return 1


def run_plot(args: argparse.Namespace) -> int:
    """Executes publication-grade plot generator."""
    from scripts.generate_plots import generate_all_plots

    input_file = getattr(args, "input_file", None) or getattr(args, "input", "data/benchmarks/scaling_benchmarks.json")
    output_dir = getattr(args, "output_dir", "paper/figures")
    summary_file = getattr(args, "summary_file", None)

    if not os.path.exists(input_file):
        print(f"Error: Benchmark input file not found: {input_file}", file=sys.stderr)
        print("Hint: Run 'python -m cloud_resource_allocation.cli benchmark' first to generate benchmark data.", file=sys.stderr)
        return 1

    try:
        generate_all_plots(input_file, output_dir, summary_json_path=summary_file)
        return 0
    except Exception as ex:
        print(f"Error rendering publication figures: {ex}", file=sys.stderr)
        return 1


def run_experiment(args: argparse.Namespace) -> int:
    """Executes Advanced-Tier extension experiments suite."""
    from benchmarks.run_extension_experiments import parse_seeds_arg, run_all_experiments

    try:
        seeds_list = parse_seeds_arg(args.seeds)
        run_all_experiments(
            track=args.track,
            seeds=seeds_list,
            quick=args.quick,
            output_dir=args.output_dir,
        )
        print("\n[+] Extension Experiments completed successfully.")
        return 0
    except Exception as ex:
        print(f"Error running extension experiments: {ex}", file=sys.stderr)
        return 1


def run_compare(args: argparse.Namespace) -> int:
    """Runs side-by-side comparison of Track A and/or Track B solvers."""
    if args.n <= 0:
        print(f"Error: Item/job count n must be positive, got {args.n}", file=sys.stderr)
        return 1
    if args.capacity is not None and args.capacity < 0:
        print(f"Error: Knapsack capacity cannot be negative, got {args.capacity}", file=sys.stderr)
        return 1

    track = args.track.lower()
    use_json = getattr(args, "json", False) or args.format == "json"
    SeedManager.set_seed(args.seed)

    output: Dict[str, Any] = {
        "n": args.n,
        "seed": args.seed,
        "track": track,
    }

    try:
        if track in ("a", "both"):
            inst_a = generate_knapsack_instance(
                n=args.n,
                distribution=args.distribution_a,
                capacity=args.capacity,
                seed=args.seed,
            )
            res_a = _run_track_a_suite(inst_a, epsilon=args.epsilon)
            output["track_a"] = {
                "distribution": args.distribution_a,
                "capacity": inst_a.capacity,
                "results": res_a,
            }

        if track in ("b", "both"):
            inst_b = generate_interval_instance(
                n=args.n,
                distribution=args.distribution_b,
                seed=args.seed,
                unweighted=args.unweighted,
            )
            res_b = _run_track_b_suite(inst_b)
            output["track_b"] = {
                "distribution": args.distribution_b,
                "unweighted": bool(args.unweighted),
                "results": res_b["results"],
                "partitioning": res_b["partitioning"],
            }
    except Exception as ex:
        print(f"Error executing solver comparison: {ex}", file=sys.stderr)
        return 1

    if use_json:
        print(json.dumps(output, indent=2))
    else:
        print("=" * 72)
        print(f"  Side-by-Side Solver Comparison (n={args.n}, seed={args.seed})")
        print("=" * 72)
        if "track_a" in output:
            ta = output["track_a"]
            print(f"\n[Track A] distribution={ta['distribution']}, capacity={ta['capacity']}")
            print(f"{'Algorithm':<20} {'Value':>12} {'Gap %':>9} {'Time (ms)':>12} {'Exact':>7}")
            print("-" * 64)
            for name, entry in ta["results"].items():
                print(
                    f"{name:<20} {entry['total_value']:>12.4f} {entry['optimality_gap_pct']:>8.3f}% "
                    f"{entry['execution_time_ns'] / 1_000_000:>12.3f} {str(entry['is_exact']):>7}"
                )
        if "track_b" in output:
            tb = output["track_b"]
            print(f"\n[Track B] distribution={tb['distribution']}, unweighted={tb['unweighted']}")
            print(f"{'Algorithm':<18} {'Weight':>12} {'Gap %':>9} {'Time (ms)':>12} {'Exact':>7}")
            print("-" * 62)
            for name, entry in tb["results"].items():
                print(
                    f"{name:<18} {entry['total_weight']:>12.4f} {entry['optimality_gap_pct']:>8.3f}% "
                    f"{entry['execution_time_ns'] / 1_000_000:>12.3f} {str(entry['is_exact']):>7}"
                )
            p = tb["partitioning"]
            print(
                f"Partitioning: machines={p['num_machines']}, "
                f"max_concurrency={p['max_concurrency']}, utilization={p['utilization']:.4f}"
            )
        print("=" * 72)
    return 0


def run_serve(args: argparse.Namespace) -> int:
    """Launches the interactive Web Dashboard HTTP server."""
    if not args.host or not args.host.strip():
        print("Error: --host must be a non-empty hostname or IP address.", file=sys.stderr)
        return 1
    if args.port < 0 or args.port > 65535:
        print(f"Error: --port must be between 0 and 65535, got {args.port}", file=sys.stderr)
        return 1

    from http.server import ThreadingHTTPServer
    from web_dashboard.server import DashboardHandler

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    actual_host, actual_port = server.server_address[:2]
    print(f"Cloud Resource Allocation Dashboard listening on http://{actual_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Builds the top-level argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="cloud-alloc",
        description="Cloud Resource Allocation: Spatial Packing & Temporal Scheduling Solvers",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # Subcommand: track-a
    parser_a = subparsers.add_parser("track-a", help="Execute Track A (Knapsack VM Allocation) solver")
    parser_a.add_argument(
        "--algorithm",
        choices=[
            "dp",
            "dp-1d",
            "fractional",
            "modified-greedy",
            "density-greedy",
            "value-greedy",
            "weight-greedy",
            "fptas",
            "branch-and-bound",
            "brute-force",
            "greedy",
            "all",
        ],
        default="dp",
        help="Knapsack solver algorithm (default: dp)",
    )
    parser_a.add_argument("--epsilon", type=float, default=0.1, help="FPTAS approximation tolerance in (0, 1) (default: 0.1)")
    parser_a.add_argument("--input-file", type=str, default=None, help="Path to custom JSON knapsack instance")
    parser_a.add_argument("--n", type=int, default=20, help="Number of VM requests (default: 20)")
    parser_a.add_argument("--capacity", type=int, default=None, help="Host capacity W (default: 50%% of total demand)")
    parser_a.add_argument(
        "--distribution",
        choices=[
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
            "weakly_correlated",
            "strongly_correlated",
            "inverse_strongly_correlated",
            "subset_sum",
        ],
        default="uncorrelated",
        help="Workload distribution (default: uncorrelated)",
    )
    parser_a.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser_a.add_argument("--format", choices=["text", "json"], default="text", help="Output format (default: text)")
    parser_a.add_argument("--json", action="store_true", help="Output in JSON format")

    # Subcommand: track-b
    parser_b = subparsers.add_parser("track-b", help="Execute Track B (Weighted Interval Scheduling) solver")
    parser_b.add_argument(
        "--algorithm",
        choices=["dp", "eft", "est", "sdf", "mwf", "density", "partitioning", "brute-force", "greedy", "all"],
        default="dp",
        help="Interval scheduling algorithm (default: dp)",
    )
    parser_b.add_argument("--rule", type=str, default="eft", help="Greedy rule if algorithm is greedy (default: eft)")
    parser_b.add_argument("--input-file", type=str, default=None, help="Path to custom JSON interval instance")
    parser_b.add_argument("--n", type=int, default=20, help="Number of job intervals (default: 20)")
    parser_b.add_argument(
        "--distribution",
        choices=["uniform", "bursty", "pareto", "correlated"],
        default="uniform",
        help="Job workload distribution (default: uniform)",
    )
    parser_b.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser_b.add_argument("--unweighted", action="store_true", help="Set all job weights to 1.0")
    parser_b.add_argument("--format", choices=["text", "json"], default="text", help="Output format (default: text)")
    parser_b.add_argument("--json", action="store_true", help="Output in JSON format")

    # Subcommand: verify
    parser_v = subparsers.add_parser("verify", help="Run automated brute-force oracle verification suite")
    parser_v.add_argument("--track", choices=["a", "b", "both"], default="both", help="Track to verify (default: both)")
    parser_v.add_argument("--instances", type=int, default=10, help="Number of test instances per distribution (default: 10)")
    parser_v.add_argument("--n", type=int, default=None, help="Explicit n for verification instances (<= 20)")
    parser_v.add_argument("--max-n", type=int, default=16, help="Maximum n for brute force <= 20 (default: 16)")
    parser_v.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")

    # Subcommand: compare
    parser_cmp = subparsers.add_parser("compare", help="Compare Track A and/or Track B solvers side-by-side")
    parser_cmp.add_argument("--track", choices=["a", "b", "both"], default="both", help="Track to compare (default: both)")
    parser_cmp.add_argument("--n", type=int, default=20, help="Instance size n (default: 20)")
    parser_cmp.add_argument("--capacity", type=int, default=None, help="Optional Track A capacity W")
    parser_cmp.add_argument("--distribution-a", type=str, default="strongly-correlated", help="Track A distribution (default: strongly-correlated)")
    parser_cmp.add_argument("--distribution-b", type=str, default="uniform", help="Track B distribution (default: uniform)")
    parser_cmp.add_argument("--unweighted", action="store_true", help="Use unit weights for Track B intervals")
    parser_cmp.add_argument("--epsilon", type=float, default=0.1, help="FPTAS epsilon parameter (default: 0.1)")
    parser_cmp.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser_cmp.add_argument("--format", choices=["text", "json"], default="text", help="Output format (default: text)")
    parser_cmp.add_argument("--json", action="store_true", help="Output in JSON format")

    # Subcommand: serve
    parser_srv = subparsers.add_parser("serve", help="Launch interactive Web Dashboard HTTP server")
    parser_srv.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser_srv.add_argument("--port", type=int, default=8050, help="Bind port (default: 8050)")

    # Subcommand: experiment
    parser_e = subparsers.add_parser("experiment", help="Run Advanced-Tier extension experiments suite")
    parser_e.add_argument("--track", choices=["a", "b", "both"], default="both", help="Track to evaluate (default: both)")
    parser_e.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list or count (default: 10, or 2 if --quick)")
    parser_e.add_argument("--quick", action="store_true", help="Run fast verification subset with smaller problem sizes and 2 seeds")
    parser_e.add_argument("--output-dir", type=str, default="data/experiments", help="Output directory for CSV and JSON files (default: data/experiments)")

    # Subcommand: benchmark
    parser_bm = subparsers.add_parser("benchmark", help="Run high-precision empirical runtime scaling benchmarks")
    parser_bm.add_argument("--track", choices=["a", "b", "both"], default="both", help="Track to benchmark (default: both)")
    parser_bm.add_argument(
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
        help="Benchmark suite (default: all)",
    )
    parser_bm.add_argument("--sizes", nargs="+", type=int, default=None, help="Custom sizes for scaling sweeps")
    parser_bm.add_argument("--trials", type=int, default=5, help="Number of timed trials per configuration (default: 5)")
    parser_bm.add_argument("--warmup", type=int, default=3, help="Number of untimed warmup runs (default: 3)")
    parser_bm.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    parser_bm.add_argument("--output", "--output-dir", dest="output_dir", type=str, default="data/benchmarks", help="Output directory for JSON and CSV (default: data/benchmarks)")

    # Subcommand: plot
    parser_p = subparsers.add_parser("plot", help="Generate IEEE publication-standard figures from benchmark data")
    parser_p.add_argument("--input", "--input-file", dest="input_file", type=str, default="data/benchmarks/scaling_benchmarks.json", help="Path to benchmark JSON results (default: data/benchmarks/scaling_benchmarks.json)")
    parser_p.add_argument("--summary", dest="summary_file", type=str, default=None, help="Optional path to summary_statistics.json for Fig 7")
    parser_p.add_argument("--output-dir", type=str, default="paper/figures", help="Output directory for figures (default: paper/figures)")

    return parser


def main() -> None:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    if args.subcommand == "track-a":
        sys.exit(run_track_a(args))
    elif args.subcommand == "track-b":
        sys.exit(run_track_b(args))
    elif args.subcommand == "verify":
        sys.exit(run_verify(args))
    elif args.subcommand == "compare":
        sys.exit(run_compare(args))
    elif args.subcommand == "serve":
        sys.exit(run_serve(args))
    elif args.subcommand == "experiment":
        sys.exit(run_experiment(args))
    elif args.subcommand == "benchmark":
        sys.exit(run_benchmark(args))
    elif args.subcommand == "plot":
        sys.exit(run_plot(args))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
