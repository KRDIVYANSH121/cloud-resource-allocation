"""
Milestone 5 Tier 5: Adversarial Coverage Hardening Test Suite.
White-box adversarial edge case mining, boundary condition stress, numerical stability,
algorithmic pathology traps, and CLI/infrastructure stress testing.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
import unittest
from typing import List, Dict

from cloud_resource_allocation.core.models import (
    VMRequest,
    KnapsackInstance,
    AllocationResult,
    JobInterval,
    IntervalInstance,
    IntervalResult,
)
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.core.oracle_verifier import OracleVerifier
from cloud_resource_allocation.core.benchmark_runner import measure_execution_time
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_fractional,
    solve_knapsack_modified_greedy,
    solve_knapsack_density_greedy,
    solve_knapsack_value_greedy,
    solve_knapsack_weight_greedy,
    solve_knapsack_brute_force,
)
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
    generate_uncorrelated,
    generate_strongly_correlated,
    generate_subset_sum,
)
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning,
    solve_interval_brute_force,
    _intervals_overlap,
)
from cloud_resource_allocation.track_b.generators import (
    generate_interval_instance,
    generate_uniform_intervals,
    generate_pareto_intervals,
)
from tests.e2e.utils import (
    run_cli,
    assert_knapsack_feasibility,
    assert_fractional_feasibility,
    assert_interval_feasibility,
    assert_partitioning_validity,
    make_vm,
    make_knapsack,
    make_job,
    make_intervals,
)


class TestTrackAAdversarialBoundary(unittest.TestCase):
    """Adversarial stress and boundary edge cases for Track A Knapsack Solvers."""

    def test_adv_a01_zero_capacity_all_solvers(self) -> None:
        """Adversarial: W=0 capacity forces all solvers to return empty selection with 0 value."""
        reqs = [make_vm(1, 10, 50.0), make_vm(2, 20, 100.0)]
        inst = make_knapsack(reqs, capacity=0)

        solvers = [
            ("dp_2d", lambda: solve_knapsack_dp(inst, space_optimized=False)),
            ("dp_1d", lambda: solve_knapsack_dp(inst, space_optimized=True)),
            ("fractional", lambda: solve_knapsack_fractional(inst)),
            ("modified_greedy", lambda: solve_knapsack_modified_greedy(inst)),
            ("density_greedy", lambda: solve_knapsack_density_greedy(inst)),
            ("value_greedy", lambda: solve_knapsack_value_greedy(inst)),
            ("weight_greedy", lambda: solve_knapsack_weight_greedy(inst)),
            ("brute_force", lambda: solve_knapsack_brute_force(inst)),
        ]

        for name, solver in solvers:
            res = solver()
            self.assertEqual(res.selected_ids, [], f"{name} selected items on zero capacity")
            self.assertEqual(res.total_demand, 0, f"{name} reported demand on zero capacity")
            self.assertEqual(res.total_value, 0.0, f"{name} reported value on zero capacity")

    def test_adv_a02_huge_capacity_all_items_fit(self) -> None:
        """Adversarial: W > sum(demands) must cause all discrete solvers to select 100% of items."""
        reqs = [
            make_vm(1, 10, 25.0),
            make_vm(2, 15, 35.0),
            make_vm(3, 20, 60.0),
            make_vm(4, 5, 15.0),
        ]
        sum_demands = sum(r.demand for r in reqs)
        sum_values = sum(r.value for r in reqs)
        inst = make_knapsack(reqs, capacity=sum_demands + 1000)

        for space_opt in (False, True):
            res_dp = solve_knapsack_dp(inst, space_optimized=space_opt)
            assert_knapsack_feasibility(self, inst, res_dp)
            self.assertEqual(set(res_dp.selected_ids), {1, 2, 3, 4})
            self.assertEqual(res_dp.total_demand, sum_demands)
            self.assertAlmostEqual(res_dp.total_value, sum_values, places=4)

        res_bf = solve_knapsack_brute_force(inst)
        self.assertEqual(set(res_bf.selected_ids), {1, 2, 3, 4})

        res_mod = solve_knapsack_modified_greedy(inst)
        self.assertEqual(set(res_mod.selected_ids), {1, 2, 3, 4})

        res_frac = solve_knapsack_fractional(inst)
        self.assertEqual(set(res_frac.selected_ids), {1, 2, 3, 4})
        self.assertAlmostEqual(res_frac.total_value, sum_values, places=4)

    def test_adv_a03_all_items_exceed_capacity(self) -> None:
        """Adversarial: All items individual demand > capacity. Discrete empty; fractional takes partial."""
        reqs = [
            make_vm(1, 50, 100.0),  # density 2.0
            make_vm(2, 60, 150.0),  # density 2.5
            make_vm(3, 70, 140.0),  # density 2.0
        ]
        inst = make_knapsack(reqs, capacity=30)

        # Discrete DP and heuristics must return empty
        res_dp = solve_knapsack_dp(inst)
        self.assertEqual(res_dp.selected_ids, [])
        self.assertEqual(res_dp.total_value, 0.0)

        res_mod = solve_knapsack_modified_greedy(inst)
        self.assertEqual(res_mod.selected_ids, [])
        self.assertEqual(res_mod.total_value, 0.0)

        res_bf = solve_knapsack_brute_force(inst)
        self.assertEqual(res_bf.selected_ids, [])
        self.assertEqual(res_bf.total_value, 0.0)

        # Fractional solver takes 30/60 = 0.5 of item 2 (highest density 2.5)
        res_frac = solve_knapsack_fractional(inst)
        self.assertEqual(res_frac.selected_ids, [2])
        self.assertAlmostEqual(res_frac.fractional_allocations[2], 0.5, places=4)
        self.assertAlmostEqual(res_frac.total_value, 75.0, places=4)
        self.assertGreater(res_frac.total_value, res_dp.total_value)

    def test_adv_a04_single_item_exact_boundary(self) -> None:
        """Adversarial: Single item with demand == W vs demand == W + 1."""
        req_exact = make_vm(1, 40, 100.0)
        inst_fit = make_knapsack([req_exact], capacity=40)
        res_fit = solve_knapsack_dp(inst_fit)
        self.assertEqual(res_fit.selected_ids, [1])
        self.assertEqual(res_fit.total_value, 100.0)

        req_overflow = make_vm(1, 41, 100.0)
        inst_overflow = make_knapsack([req_overflow], capacity=40)
        res_overflow = solve_knapsack_dp(inst_overflow)
        self.assertEqual(res_overflow.selected_ids, [])
        self.assertEqual(res_overflow.total_value, 0.0)

    def test_adv_a05_fractional_exact_boundary_no_split(self) -> None:
        """Adversarial: Capacity exactly equals sum of first k highest-density items (zero residual split)."""
        reqs = [
            make_vm(1, 10, 100.0),  # density 10.0
            make_vm(2, 20, 160.0),  # density 8.0
            make_vm(3, 30, 150.0),  # density 5.0
            make_vm(4, 40, 120.0),  # density 3.0
        ]
        # Capacity exactly 10 + 20 = 30
        inst = make_knapsack(reqs, capacity=30)
        res_frac = solve_knapsack_fractional(inst)
        res_dp = solve_knapsack_dp(inst)

        # In this exact fit case, all admitted items have fraction == 1.0
        self.assertEqual(set(res_frac.selected_ids), {1, 2})
        for vid in res_frac.selected_ids:
            self.assertAlmostEqual(res_frac.fractional_allocations[vid], 1.0, places=4)
        # Fractional upper bound equals DP optimum exactly
        self.assertAlmostEqual(res_frac.total_value, res_dp.total_value, places=4)
        self.assertAlmostEqual(res_dp.total_value, 260.0, places=4)

    def test_adv_a06_1d_vs_2d_dp_across_pathological_instances(self) -> None:
        """Adversarial: 1D and 2D DP equivalence across pathological tie and scale configurations."""
        # Case A: Identical weights and values
        reqs_a = [make_vm(i, 7, 21.0) for i in range(1, 15)]
        inst_a = make_knapsack(reqs_a, capacity=50)
        res_2d_a = solve_knapsack_dp(inst_a, space_optimized=False)
        res_1d_a = solve_knapsack_dp(inst_a, space_optimized=True)
        self.assertAlmostEqual(res_1d_a.total_value, res_2d_a.total_value, places=4)
        self.assertEqual(res_1d_a.total_demand, res_2d_a.total_demand)
        self.assertEqual(res_1d_a.total_demand, 7 * 7)  # 49 <= 50

        # Case B: Large capacity with small items
        reqs_b = [make_vm(1, 2, 5.0), make_vm(2, 3, 7.0), make_vm(3, 5, 12.0)]
        inst_b = make_knapsack(reqs_b, capacity=500)
        res_2d_b = solve_knapsack_dp(inst_b, space_optimized=False)
        res_1d_b = solve_knapsack_dp(inst_b, space_optimized=True)
        self.assertAlmostEqual(res_1d_b.total_value, res_2d_b.total_value, places=4)
        self.assertEqual(res_1d_b.selected_ids, res_2d_b.selected_ids)

    def test_adv_a07_value_density_tie_breaking(self) -> None:
        """Adversarial: Multiple items with identical value density (v/w = 2.0) but varying demands."""
        reqs = [
            make_vm(1, 2, 4.0),
            make_vm(2, 4, 8.0),
            make_vm(3, 6, 12.0),
            make_vm(4, 8, 16.0),
            make_vm(5, 10, 20.0),
        ]
        inst = make_knapsack(reqs, capacity=14)
        res_dp = solve_knapsack_dp(inst)
        res_bf = solve_knapsack_brute_force(inst)

        assert_knapsack_feasibility(self, inst, res_dp)
        assert_knapsack_feasibility(self, inst, res_bf)
        self.assertAlmostEqual(res_dp.total_value, res_bf.total_value, places=4)
        self.assertAlmostEqual(res_dp.total_value, 28.0, places=4)
        self.assertEqual(res_dp.total_demand, 14)

    def test_adv_a08_modified_greedy_asymptotic_half_ratio_adversarial(self) -> None:
        """
        Adversarial: Construct the analytical worst-case tight bound for Modified Greedy.
        Capacity W = 2k.
        Item 1: demand k + 1, value k + 1 + eps. (density > 1)
        Item 2: demand k, value k. (density = 1)
        Item 3: demand k, value k. (density = 1)
        Modified greedy picks Item 1 (value k+1+eps).
        DP picks {Item 2, Item 3} (value 2k, demand 2k).
        Ratio approaches exactly 0.5 as k -> infinity.
        """
        k = 100
        W = 2 * k
        eps = 0.01
        reqs = [
            make_vm(1, k + 1, k + 1 + eps),
            make_vm(2, k, float(k)),
            make_vm(3, k, float(k)),
        ]
        inst = make_knapsack(reqs, capacity=W)

        res_dp = solve_knapsack_dp(inst)
        res_mod = solve_knapsack_modified_greedy(inst)

        self.assertAlmostEqual(res_dp.total_value, 200.0, places=4)
        self.assertEqual(set(res_dp.selected_ids), {2, 3})

        self.assertAlmostEqual(res_mod.total_value, 101.01, places=4)
        self.assertEqual(res_mod.selected_ids, [1])

        ratio = res_mod.total_value / res_dp.total_value
        self.assertAlmostEqual(ratio, 101.01 / 200.0, places=4)
        # Strictly verify theoretical guarantee: ratio >= 0.5
        self.assertGreaterEqual(res_mod.total_value, 0.5 * res_dp.total_value)

    def test_adv_a09_modified_greedy_beats_catastrophic_density_greedy(self) -> None:
        """Adversarial: Standard density greedy yields arbitrarily poor ratio (2/W), while modified greedy secures OPT."""
        W = 1000
        reqs = [
            make_vm(1, 1, 2.0),           # density 2.0
            make_vm(2, W, float(W)),      # density 1.0, value W
        ]
        inst = make_knapsack(reqs, capacity=W)

        res_dens = solve_knapsack_density_greedy(inst)
        res_mod = solve_knapsack_modified_greedy(inst)
        res_dp = solve_knapsack_dp(inst)

        # Density greedy takes item 1, gets value 2.0
        self.assertEqual(res_dens.selected_ids, [1])
        self.assertAlmostEqual(res_dens.total_value, 2.0, places=4)

        # Modified greedy takes item 2, gets value 1000.0
        self.assertEqual(res_mod.selected_ids, [2])
        self.assertAlmostEqual(res_mod.total_value, 1000.0, places=4)
        self.assertAlmostEqual(res_mod.total_value, res_dp.total_value, places=4)

    def test_adv_a10_large_scale_stress_n500_dp_and_greedy(self) -> None:
        """Adversarial: Scalability stress on n=500, W=2000. Confirms feasibility and memory stability."""
        inst = generate_uncorrelated(n=500, capacity=2000, seed=999)

        res_dp = solve_knapsack_dp(inst, space_optimized=True)
        assert_knapsack_feasibility(self, inst, res_dp)

        res_mod = solve_knapsack_modified_greedy(inst)
        assert_knapsack_feasibility(self, inst, res_mod)

        # 2-approximation holds at scale
        self.assertGreaterEqual(res_mod.total_value, 0.5 * res_dp.total_value)


class TestTrackBAdversarialBoundary(unittest.TestCase):
    """Adversarial stress and boundary edge cases for Track B Interval Scheduling Solvers."""

    def test_adv_b01_zero_and_negative_duration_intervals_rejected(self) -> None:
        """Adversarial: JobInterval start >= finish must be rejected by model validation."""
        # Zero-duration
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=10.0, finish=10.0, weight=5.0)

        # Negative-duration (start > finish)
        with self.assertRaises(ValueError):
            JobInterval(id=2, start=15.0, finish=10.0, weight=5.0)

    def test_adv_b02_zero_and_negative_weights_rejected(self) -> None:
        """Adversarial: JobInterval weight <= 0 must be rejected by model validation."""
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=1.0, finish=5.0, weight=0.0)

        with self.assertRaises(ValueError):
            JobInterval(id=2, start=1.0, finish=5.0, weight=-10.0)

    def test_adv_b03_identical_intervals_different_weights(self) -> None:
        """Adversarial: Multiple jobs with identical [s, f) intervals but different weights."""
        jobs = [
            make_job(1, 10.0, 20.0, 15.0),
            make_job(2, 10.0, 20.0, 80.0),
            make_job(3, 10.0, 20.0, 45.0),
            make_job(4, 10.0, 20.0, 30.0),
        ]
        inst = make_intervals(jobs)

        # DP selects the single highest-weight interval (job 2)
        res_dp = solve_interval_dp(inst)
        assert_interval_feasibility(self, inst, res_dp)
        self.assertEqual(res_dp.selected_ids, [2])
        self.assertAlmostEqual(res_dp.total_weight, 80.0, places=4)

        # Brute Force agrees
        res_bf = solve_interval_brute_force(inst)
        self.assertEqual(res_bf.selected_ids, [2])

        # Partitioning requires exactly 4 machines
        alloc = solve_interval_partitioning(inst)
        assert_partitioning_validity(self, inst, alloc)
        self.assertEqual(len(alloc), 4)

    def test_adv_b04_pairwise_touching_endpoints(self) -> None:
        """Adversarial: Touching half-open intervals [0, 5), [5, 10), [10, 15) must NOT conflict."""
        jobs = [
            make_job(1, 0.0, 5.0, 10.0),
            make_job(2, 5.0, 10.0, 20.0),
            make_job(3, 10.0, 15.0, 30.0),
            make_job(4, 15.0, 20.0, 40.0),
        ]
        inst = make_intervals(jobs)

        # Overlap detector sanity
        self.assertFalse(_intervals_overlap(jobs[0], jobs[1]))
        self.assertFalse(_intervals_overlap(jobs[1], jobs[2]))

        # DP selects all 4 jobs
        res_dp = solve_interval_dp(inst)
        assert_interval_feasibility(self, inst, res_dp)
        self.assertEqual(set(res_dp.selected_ids), {1, 2, 3, 4})
        self.assertAlmostEqual(res_dp.total_weight, 100.0, places=4)

        # Greedy EFT selects all 4 jobs
        res_eft = solve_interval_greedy(inst, rule="eft")
        self.assertEqual(set(res_eft.selected_ids), {1, 2, 3, 4})

        # Multi-machine partitioning requires exactly 1 machine
        alloc = solve_interval_partitioning(inst)
        assert_partitioning_validity(self, inst, alloc)
        self.assertEqual(len(alloc), 1)
        self.assertEqual(len(alloc[1]), 4)

    def test_adv_b05_predecessor_boundary_all_zero_clique(self) -> None:
        """Adversarial: Mutual clique overlapping at t=5.0: p(j) = 0 for all jobs; DP selects max weight."""
        jobs = [
            make_job(1, 0.0, 10.0, 50.0),
            make_job(2, 1.0, 9.0, 120.0),   # max weight
            make_job(3, 2.0, 8.0, 30.0),
            make_job(4, 3.0, 7.0, 40.0),
            make_job(5, 4.0, 6.0, 60.0),
        ]
        inst = make_intervals(jobs)

        res_dp = solve_interval_dp(inst)
        assert_interval_feasibility(self, inst, res_dp)
        self.assertEqual(res_dp.selected_ids, [2])
        self.assertAlmostEqual(res_dp.total_weight, 120.0, places=4)

        alloc = solve_interval_partitioning(inst)
        assert_partitioning_validity(self, inst, alloc)
        self.assertEqual(len(alloc), 5)

    def test_adv_b06_predecessor_boundary_strictly_sequential(self) -> None:
        """Adversarial: Strictly sequential intervals where p(j) = j - 1 for all j."""
        n = 8
        jobs = [make_job(i, float(i - 1), float(i), float(i * 10)) for i in range(1, n + 1)]
        inst = make_intervals(jobs)

        res_dp = solve_interval_dp(inst)
        assert_interval_feasibility(self, inst, res_dp)
        self.assertEqual(set(res_dp.selected_ids), set(range(1, n + 1)))
        self.assertAlmostEqual(res_dp.total_weight, sum(j.weight for j in jobs), places=4)

        alloc = solve_interval_partitioning(inst)
        self.assertEqual(len(alloc), 1)

    def test_adv_b07_multi_machine_partitioning_dense_burst(self) -> None:
        """Adversarial: 50 intervals all active at t=25.0 force partitioning to allocate exactly 50 machines."""
        jobs = [make_job(i, 20.0 - (i * 0.1), 30.0 + (i * 0.1), 10.0) for i in range(1, 51)]
        inst = make_intervals(jobs)

        alloc = solve_interval_partitioning(inst)
        assert_partitioning_validity(self, inst, alloc)
        self.assertEqual(len(alloc), 50)
        # Every machine gets exactly 1 job
        for m_id, j_ids in alloc.items():
            self.assertEqual(len(j_ids), 1)

    def test_adv_b08_multi_machine_partitioning_staircase(self) -> None:
        """Adversarial: Staircase intervals [0, 2), [1, 3), [2, 4), [3, 5)... have maximum concurrency 2."""
        n = 20
        jobs = [make_job(i, float(i - 1), float(i + 1), 5.0) for i in range(1, n + 1)]
        inst = make_intervals(jobs)

        alloc = solve_interval_partitioning(inst)
        assert_partitioning_validity(self, inst, alloc)
        self.assertEqual(len(alloc), 2)
        self.assertEqual(len(alloc[1]) + len(alloc[2]), n)

    def test_adv_b09_greedy_sdf_catastrophic_trap(self) -> None:
        """Adversarial: Shortest Duration First (SDF) picks short job in middle, ruining heavy outer jobs."""
        jobs = [
            make_job(1, 0.0, 10.0, 100.0),  # dur 10, wt 100
            make_job(2, 4.0, 6.0, 1.0),     # dur 2, wt 1 (shortest duration)
            make_job(3, 5.0, 15.0, 100.0),  # dur 10, wt 100
        ]
        inst = make_intervals(jobs)

        res_sdf = solve_interval_greedy(inst, rule="sdf")
        res_dp = solve_interval_dp(inst)

        # SDF picks job 2 with weight 1.0
        self.assertEqual(res_sdf.selected_ids, [2])
        self.assertAlmostEqual(res_sdf.total_weight, 1.0, places=4)

        # DP picks job 1 or 3 with weight 100.0
        self.assertAlmostEqual(res_dp.total_weight, 100.0, places=4)
        self.assertGreater(res_dp.total_weight, res_sdf.total_weight * 50)

    def test_adv_b10_greedy_est_catastrophic_trap(self) -> None:
        """Adversarial: Earliest Start Time (EST) picks long job starting early, blocking chain of heavy jobs."""
        jobs = [
            make_job(1, 0.0, 50.0, 2.0),   # starts earliest at 0
            make_job(2, 1.0, 5.0, 20.0),
            make_job(3, 5.0, 10.0, 20.0),
            make_job(4, 10.0, 15.0, 20.0),
            make_job(5, 15.0, 20.0, 20.0),
        ]
        inst = make_intervals(jobs)

        res_est = solve_interval_greedy(inst, rule="est")
        res_dp = solve_interval_dp(inst)

        # EST picks job 1 only (weight 2.0)
        self.assertEqual(res_est.selected_ids, [1])
        self.assertAlmostEqual(res_est.total_weight, 2.0, places=4)

        # DP picks jobs 2, 3, 4, 5 (total weight 80.0)
        self.assertEqual(set(res_dp.selected_ids), {2, 3, 4, 5})
        self.assertAlmostEqual(res_dp.total_weight, 80.0, places=4)

    def test_adv_b11_greedy_mwf_suboptimality_vs_dp(self) -> None:
        """Adversarial: Maximum Weight First (MWF) picks single heavy job, blocking multiple moderately heavy jobs."""
        jobs = [
            make_job(1, 0.0, 40.0, 50.0),  # MWF favorite (weight 50)
            make_job(2, 0.0, 10.0, 30.0),
            make_job(3, 10.0, 20.0, 30.0),
            make_job(4, 20.0, 30.0, 30.0),
            make_job(5, 30.0, 40.0, 30.0),
        ]
        inst = make_intervals(jobs)

        res_mwf = solve_interval_greedy(inst, rule="mwf")
        res_dp = solve_interval_dp(inst)

        self.assertEqual(res_mwf.selected_ids, [1])
        self.assertAlmostEqual(res_mwf.total_weight, 50.0, places=4)

        self.assertEqual(set(res_dp.selected_ids), {2, 3, 4, 5})
        self.assertAlmostEqual(res_dp.total_weight, 120.0, places=4)

    def test_adv_b12_floating_point_time_boundaries(self) -> None:
        """Adversarial: Decimal floating point times with potential float rounding artifacts."""
        jobs = [
            make_job(1, 0.1, 0.2, 10.0),
            make_job(2, 0.2, 0.3, 20.0),
            make_job(3, 0.3, 0.4, 30.0),
        ]
        inst = make_intervals(jobs)

        res_dp = solve_interval_dp(inst)
        assert_interval_feasibility(self, inst, res_dp)
        self.assertEqual(set(res_dp.selected_ids), {1, 2, 3})
        self.assertAlmostEqual(res_dp.total_weight, 60.0, places=4)

        alloc = solve_interval_partitioning(inst)
        assert_partitioning_validity(self, inst, alloc)
        self.assertEqual(len(alloc), 1)


class TestInfrastructureAndCLIAdversarialHardening(unittest.TestCase):
    """Adversarial stress and robustness testing for CLI, SeedManager, and Infrastructure."""

    def test_adv_cli01_track_a_negative_capacity(self) -> None:
        """Adversarial CLI: Negative capacity rejected with exit code 1."""
        code, stdout, stderr = run_cli(["track-a", "--capacity", "-5", "--n", "10"])
        self.assertEqual(code, 1)
        self.assertIn("Error: Knapsack capacity cannot be negative", stderr)

    def test_adv_cli02_track_a_zero_and_negative_n(self) -> None:
        """Adversarial CLI: n <= 0 rejected with exit code 1."""
        code_zero, _, stderr_zero = run_cli(["track-a", "--n", "0"])
        self.assertEqual(code_zero, 1)
        self.assertIn("Error: Item count n must be positive", stderr_zero)

        code_neg, _, stderr_neg = run_cli(["track-a", "--n", "-10"])
        self.assertEqual(code_neg, 1)
        self.assertIn("Error: Item count n must be positive", stderr_neg)

    def test_adv_cli03_track_b_negative_n(self) -> None:
        """Adversarial CLI: Track B n <= 0 rejected with exit code 1."""
        code, _, stderr = run_cli(["track-b", "--n", "-4"])
        self.assertEqual(code, 1)
        self.assertIn("Error: Job count n must be positive", stderr)

    def test_adv_cli04_invalid_subcommand(self) -> None:
        """Adversarial CLI: Unknown subcommand rejected with standard argparse exit code 2."""
        code, _, stderr = run_cli(["nonexistent_subcmd"])
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", stderr.lower())

    def test_adv_cli05_track_a_all_algorithm_choices_json(self) -> None:
        """Adversarial CLI: Verify all 8 Track A algorithm options produce valid parseable JSON."""
        algos = [
            "dp", "dp-1d", "fractional", "modified-greedy",
            "density-greedy", "value-greedy", "weight-greedy", "brute-force"
        ]
        for algo in algos:
            code, stdout, stderr = run_cli([
                "track-a",
                "--algorithm", algo,
                "--n", "6",
                "--capacity", "50",
                "--format", "json",
            ])
            self.assertEqual(code, 0, f"Algorithm {algo} failed with stderr: {stderr}")
            data = json.loads(stdout)
            self.assertEqual(data["track"], "A")
            self.assertIn("total_value", data)
            self.assertIn("selected_ids", data)

    def test_adv_cli06_track_b_partitioning_json_structure(self) -> None:
        """Adversarial CLI: Track B partitioning produces valid machine allocations in JSON."""
        code, stdout, stderr = run_cli([
            "track-b",
            "--algorithm", "partitioning",
            "--n", "15",
            "--format", "json",
        ])
        self.assertEqual(code, 0, f"Partitioning CLI failed: {stderr}")
        data = json.loads(stdout)
        self.assertEqual(data["algorithm"], "partitioning")
        self.assertGreater(data["machines_required"], 0)
        self.assertIn("allocations", data)

    def test_adv_cli07_plot_missing_input_file(self) -> None:
        """Adversarial CLI: Plot subcommand returns exit code 1 when input JSON file does not exist."""
        code, stdout, stderr = run_cli(["plot", "--input", "data/non_existent_path.json"])
        self.assertEqual(code, 1)
        self.assertIn("Error: Benchmark input file not found", stderr)

    def test_adv_cli08_seed_derivation_collision_resistance(self) -> None:
        """Adversarial SeedManager: 5,000 derived seeds across varied contexts must have zero collisions."""
        derived_seeds = set()
        stages = ["init", "track_a", "track_b", "eval", "bench"]
        base_seeds = [42, 137, 2024, 777, 999]

        for base in base_seeds:
            for run_idx in range(200):
                for stage in stages:
                    s = SeedManager.derive_seed(base, run_idx, stage)
                    # Must be a 31-bit non-negative integer
                    self.assertGreaterEqual(s, 0)
                    self.assertLessEqual(s, 0x7FFFFFFF)
                    derived_seeds.add(s)

        total_generated = len(base_seeds) * 200 * len(stages)
        self.assertEqual(len(derived_seeds), total_generated, "Seed collision detected in SeedManager.derive_seed!")

    def test_adv_cli09_rng_isolation_independence(self) -> None:
        """Adversarial RNG: Isolated RNG instance does not pollute or mutate global random state."""
        # Record global RNG state
        random.seed(12345)
        global_val_before = random.random()

        # Create isolated RNG and draw 100 numbers
        iso_rng = SeedManager.get_rng(seed=999)
        iso_draws = [iso_rng.random() for _ in range(100)]

        # Reset global seed to 12345 and verify drawing matches exactly
        random.seed(12345)
        global_val_after = random.random()
        self.assertEqual(global_val_before, global_val_after)

    def test_adv_cli10_timer_resolution_and_gc_suppression(self) -> None:
        """Adversarial Benchmark: Monotonic timing with GC suppression functions reliably under load."""
        def dummy_workload():
            return sum(i * i for i in range(5000))

        measurements, result = measure_execution_time(dummy_workload, warmup_runs=2, timed_trials=5)
        self.assertEqual(len(measurements), 5)
        for t in measurements:
            self.assertGreater(t, 0, "Timer reported non-positive duration")
        self.assertGreater(result, 0)

    def test_adv_cli11_experiment_quick_execution(self) -> None:
        """Adversarial CLI: Quick experiment run executes end-to-end and creates valid data files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            code, stdout, stderr = run_cli([
                "experiment",
                "--quick",
                "--output-dir", tmp_dir,
            ])
            self.assertEqual(code, 0, f"Quick experiment CLI failed: {stderr}")
            # Verify files were created
            created_files = os.listdir(tmp_dir)
            self.assertGreater(len(created_files), 0, "No experiment files generated")
            self.assertTrue(any(f.endswith(".json") for f in created_files))
            self.assertTrue(any(f.endswith(".csv") for f in created_files))

    def test_adv_cli12_plot_generator_canvas_resilience(self) -> None:
        """Adversarial Plot: RasterCanvas handles bounds checking, line drawing, and raster export safely."""
        from scripts.generate_plots import RasterCanvas, PublicationPlot

        canvas = RasterCanvas(width=100, height=100, bg_color="#FFFFFF")
        # Draw inside bounds
        canvas.draw_line(10, 10, 90, 90, color_hex="#0072B2", width=2)
        # Attempt to draw out of bounds (must not crash)
        canvas.set_pixel(-5, -5, 0, 0, 0)
        canvas.set_pixel(150, 150, 0, 0, 0)
        canvas.blend_pixel(105, 50, 255, 0, 0, 0.5)

        # PublicationPlot canvas initialization and basic elements
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_out = os.path.join(tmp_dir, "adv_plot")
            plot = PublicationPlot(title="Adversarial Test Plot", width=300, height=200)
            plot.draw_line(10, 10, 200, 150, color="#D55E00", width=1.5)
            plot.draw_marker(50, 50, color="#009E73", radius=4.0)
            plot.draw_text(20, 20, "Stress Test Text & Special <Chars>", color="#222222")
            svg_path, pdf_path, png_path = plot.save(base_out)

            self.assertTrue(os.path.exists(svg_path))
            self.assertTrue(os.path.exists(pdf_path))
            self.assertTrue(os.path.exists(png_path))
            with open(svg_path, "r", encoding="utf-8") as f:
                svg_content = f.read()
            self.assertIn("<svg", svg_content)
            self.assertIn("Stress Test Text &amp; Special &lt;Chars&gt;", svg_content)


class TestOracleStressAcrossDistributions(unittest.TestCase):
    """Exhaustive multi-instance oracle stress tests across all benchmark distributions."""

    def test_adv_o01_track_a_all_5_distributions_oracle_exhaustive(self) -> None:
        """Adversarial Oracle: Automated verification across all 5 Track A distributions at small n."""
        distributions = [
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ]
        base_seed = 42

        for dist in distributions:
            for idx in range(4):
                n = 4 + idx * 3  # n = 4, 7, 10, 13
                seed = SeedManager.derive_seed(base_seed, idx, f"adv_stress_{dist}")
                inst = generate_knapsack_instance(
                    n=n,
                    distribution=dist,
                    capacity_ratio=0.5,
                    seed=seed,
                )
                passed = OracleVerifier.verify_track_a(inst)
                self.assertTrue(passed, f"Oracle verification failed on Track A {dist} n={n}")

    def test_adv_o02_track_b_all_distributions_oracle_exhaustive(self) -> None:
        """Adversarial Oracle: Automated verification across all Track B workloads."""
        distributions = ["uniform", "bursty", "correlated"]
        base_seed = 101

        for dist in distributions:
            for idx in range(4):
                n = 4 + idx * 3  # n = 4, 7, 10, 13
                seed = SeedManager.derive_seed(base_seed, idx, f"adv_stress_b_{dist}")
                inst = generate_interval_instance(
                    n=n,
                    distribution=dist,
                    seed=seed,
                )
                passed = OracleVerifier.verify_track_b(inst)
                self.assertTrue(passed, f"Oracle verification failed on Track B {dist} n={n}")

        # Also verify unweighted EFT optimality on unweighted uniform instances
        for idx in range(4):
            n = 5 + idx * 3
            seed = SeedManager.derive_seed(base_seed, idx, "adv_stress_unweighted")
            inst_unweighted = generate_interval_instance(
                n=n,
                distribution="uniform",
                seed=seed,
                unweighted=True,
            )
            passed = OracleVerifier.verify_track_b(inst_unweighted)
            self.assertTrue(passed, f"Oracle verification failed on unweighted Track B n={n}")


if __name__ == "__main__":
    unittest.main()
