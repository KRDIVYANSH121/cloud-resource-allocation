"""
Tier 2: Boundary Value Analysis & Corner Case Stress E2E Test Suite.
Validates boundary values, degenerate inputs, extreme scales, security boundaries,
and strict validation errors across all 13 features (F1-F13) from PROJECT.md and TEST_INFRA.md.
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

from cloud_resource_allocation.core.models import (
    VMRequest,
    KnapsackInstance,
    JobInterval,
    IntervalInstance,
)
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.core.oracle_verifier import OracleVerifier
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_modified_greedy,
    solve_knapsack_density_greedy,
    solve_knapsack_fractional,
    solve_knapsack_brute_force,
)
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
)
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning,
    solve_interval_brute_force,
)
from cloud_resource_allocation.track_b.generators import (
    generate_interval_instance,
)
from tests.e2e.utils import (
    CANONICAL_FIGURE_STEMS,
    PROJECT_ROOT,
    REMOVED_DUPLICATE_FIGURE_STEMS,
    DashboardTestServer,
    analyze_dashboard_html,
    assert_fractional_feasibility,
    assert_interval_feasibility,
    assert_knapsack_feasibility,
    assert_oracle_passed,
    assert_partitioning_result_validity,
    assert_partitioning_validity,
    generate_inverse_strongly_correlated,
    generate_uncorrelated,
    generate_uniform_intervals,
    http_request,
    make_intervals,
    make_job,
    make_knapsack,
    make_vm,
    run_cli,
    run_python_module,
    run_python_script,
    validate_png_bytes,
)


class TestF1Boundary(unittest.TestCase):
    """F1: Core Models & Strict Validation Boundary Cases."""

    def test_f1_b01_non_positive_and_inverted_bounds_raise(self) -> None:
        """Non-positive demand/value/weight, negative capacity, and start >= finish raise ValueError."""
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=0, value=10.0)
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=-3, value=10.0)
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=5, value=0.0)
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=5, value=-1.0)
        with self.assertRaises(ValueError):
            KnapsackInstance(requests=[], capacity=-1)
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=5.0, finish=5.0, weight=1.0)
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=6.0, finish=4.0, weight=1.0)
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=0.0, finish=2.0, weight=0.0)

    def test_f1_b02_bool_values_rejected_across_models(self) -> None:
        """[Contract: M1] Boolean arguments are rejected as invalid numeric/ID inputs."""
        with self.assertRaises((TypeError, ValueError)):
            VMRequest(id=True, demand=5, value=10.0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            VMRequest(id=1, demand=True, value=10.0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            VMRequest(id=1, demand=5, value=True)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            KnapsackInstance(requests=[], capacity=False)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            JobInterval(id=True, start=0.0, finish=2.0, weight=5.0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            JobInterval(id=1, start=False, finish=2.0, weight=5.0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            JobInterval(id=1, start=0.0, finish=True, weight=5.0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            JobInterval(id=1, start=0.0, finish=2.0, weight=True)  # type: ignore[arg-type]

    def test_f1_b03_nan_and_inf_rejected(self) -> None:
        """[Contract: M1] Non-finite floats (NaN, +inf, -inf) raise ValueError on construction."""
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                VMRequest(id=1, demand=5, value=bad)
            with self.assertRaises(ValueError):
                JobInterval(id=1, start=bad, finish=10.0, weight=1.0)
            with self.assertRaises(ValueError):
                JobInterval(id=1, start=0.0, finish=bad, weight=1.0)
            with self.assertRaises(ValueError):
                JobInterval(id=1, start=0.0, finish=10.0, weight=bad)

    def test_f1_b04_non_int_demand_or_capacity_rejected(self) -> None:
        """[Contract: M1] Non-integer demand or capacity raises TypeError/ValueError."""
        with self.assertRaises((TypeError, ValueError)):
            VMRequest(id=1, demand=2.5, value=10.0)  # type: ignore[arg-type]
        with self.assertRaises((TypeError, ValueError)):
            KnapsackInstance(requests=[], capacity=10.5)  # type: ignore[arg-type]

    def test_f1_b05_duplicate_ids_rejected_in_instances(self) -> None:
        """[Contract: M1] Duplicate request/job IDs raise ValueError in instance constructors."""
        with self.assertRaises(ValueError):
            KnapsackInstance(requests=[make_vm(1, 2, 3.0), make_vm(1, 4, 5.0)], capacity=10)
        with self.assertRaises(ValueError):
            IntervalInstance(jobs=[make_job(1, 0, 2, 5.0), make_job(1, 3, 5, 6.0)])


class TestF2Boundary(unittest.TestCase):
    """F2: Track A Solvers Boundary & Corner Cases."""

    def test_f2_b01_empty_and_zero_capacity_across_all_solvers(self) -> None:
        """[Contract: M1] Empty (n=0) and zero-capacity (W=0) handled safely by all Track A solvers."""
        from cloud_resource_allocation.track_a.solvers import (
            solve_knapsack_fptas,
            solve_knapsack_branch_and_bound,
        )

        empty_inst = make_knapsack([], capacity=100)
        zero_cap_inst = make_knapsack([make_vm(1, 5, 10.0), make_vm(2, 10, 20.0)], capacity=0)

        for inst in (empty_inst, zero_cap_inst):
            for solver in (
                lambda x: solve_knapsack_dp(x, space_optimized=False),
                lambda x: solve_knapsack_dp(x, space_optimized=True),
                solve_knapsack_modified_greedy,
                solve_knapsack_density_greedy,
                solve_knapsack_fractional,
                solve_knapsack_brute_force,
                solve_knapsack_fptas,
                solve_knapsack_branch_and_bound,
            ):
                res = solver(inst)
                self.assertEqual(res.total_value, 0.0)
                self.assertEqual(res.total_demand, 0)
                self.assertEqual(res.selected_ids, [])

        res_frac_empty = solve_knapsack_fractional(empty_inst)
        self.assertEqual(res_frac_empty.fractional_allocations, {})

    def test_f2_b02_exceed_exact_fit_single_and_duplicate_identical_items(self) -> None:
        """Preserves boundary checks for all-exceed, exact-sum, single-fit, and identical items."""
        # All items exceed capacity
        inst_exceed = make_knapsack([make_vm(1, 50, 100.0), make_vm(2, 60, 120.0)], capacity=40)
        self.assertEqual(solve_knapsack_dp(inst_exceed).selected_ids, [])
        self.assertEqual(solve_knapsack_modified_greedy(inst_exceed).selected_ids, [])

        # Sum of demands == W -> selects all
        inst_exact = make_knapsack(
            [make_vm(1, 10, 25.0), make_vm(2, 20, 45.0), make_vm(3, 30, 60.0)],
            capacity=60,
        )
        res_exact = solve_knapsack_dp(inst_exact)
        self.assertEqual(res_exact.total_demand, 60)
        self.assertAlmostEqual(res_exact.total_value, 130.0, places=4)
        self.assertEqual(set(res_exact.selected_ids), {1, 2, 3})
        assert_knapsack_feasibility(self, inst_exact, res_exact)

        # Single item fits exactly
        inst_single = make_knapsack([make_vm(1, 50, 75.0)], capacity=50)
        res_single = solve_knapsack_dp(inst_single)
        self.assertEqual(res_single.total_demand, 50)
        self.assertEqual(res_single.selected_ids, [1])
        self.assertEqual(solve_knapsack_brute_force(make_knapsack([make_vm(1, 8, 16.0)], capacity=10)).selected_ids, [1])

        # Identical items under tight capacity & identical density
        inst_ident = make_knapsack([make_vm(1, 10, 20.0), make_vm(2, 10, 20.0), make_vm(3, 10, 20.0)], capacity=20)
        res_ident = solve_knapsack_dp(inst_ident)
        self.assertEqual(res_ident.total_demand, 20)
        self.assertAlmostEqual(res_ident.total_value, 40.0, places=4)
        self.assertEqual(len(res_ident.selected_ids), 2)

        inst_same_dens = make_knapsack([make_vm(1, 10, 15.0), make_vm(2, 20, 30.0), make_vm(3, 30, 45.0)], capacity=35)
        res_sd = solve_knapsack_modified_greedy(inst_same_dens)
        assert_knapsack_feasibility(self, inst_same_dens, res_sd)
        self.assertGreater(res_sd.total_value, 0.0)

        # Excessive capacity all-fit
        inst_big = make_knapsack([make_vm(1, 5, 10.0), make_vm(2, 5, 20.0)], capacity=1000)
        self.assertEqual(set(solve_knapsack_modified_greedy(inst_big).selected_ids), {1, 2})
        self.assertEqual(set(solve_knapsack_brute_force(make_knapsack([make_vm(1, 2, 4.0), make_vm(2, 3, 6.0)], capacity=20)).selected_ids), {1, 2})

    def test_f2_b03_modified_greedy_tight_bound_and_fractional_precision(self) -> None:
        """Preserves Modified Greedy tight 2-approx stress and Fractional LP split precision."""
        inst_tight = make_knapsack([make_vm(1, 1, 2.0), make_vm(2, 1000, 1000.0)], capacity=1000)
        res_mod = solve_knapsack_modified_greedy(inst_tight)
        self.assertAlmostEqual(res_mod.total_value, 1000.0, places=4)
        self.assertEqual(res_mod.selected_ids, [2])
        assert_knapsack_feasibility(self, inst_tight, res_mod)

        # Fractional capacity smaller than item demand
        inst_small = make_knapsack([make_vm(1, 10, 50.0)], capacity=3)
        res_small = solve_knapsack_fractional(inst_small)
        self.assertAlmostEqual(res_small.total_value, 15.0, places=4)
        self.assertAlmostEqual(res_small.fractional_allocations[1], 0.3, places=4)
        assert_fractional_feasibility(self, inst_small, res_small)

        # Exact fit fractional -> 1.0
        inst_f = make_knapsack([make_vm(1, 15, 30.0), make_vm(2, 25, 50.0)], capacity=40)
        res_f = solve_knapsack_fractional(inst_f)
        self.assertAlmostEqual(res_f.total_value, 80.0, places=4)
        self.assertAlmostEqual(res_f.fractional_allocations[1], 1.0, places=4)
        self.assertAlmostEqual(res_f.fractional_allocations[2], 1.0, places=4)

        # Tiny epsilon split
        inst_eps = make_knapsack([make_vm(1, 99, 198.0), make_vm(2, 1000, 1000.0)], capacity=100)
        res_eps = solve_knapsack_fractional(inst_eps)
        self.assertAlmostEqual(res_eps.total_value, 199.0, places=4)
        self.assertAlmostEqual(res_eps.fractional_allocations[1], 1.0, places=4)
        self.assertAlmostEqual(res_eps.fractional_allocations[2], 0.001, places=5)
        assert_fractional_feasibility(self, inst_eps, res_eps)

    def test_f2_b04_brute_force_n16_ties_and_n21_rejection(self) -> None:
        """Preserves n=16 brute-force, equal-value tie-breaking, and n=21 ValueError."""
        inst_16 = make_knapsack([make_vm(i, 2, 3.0) for i in range(1, 17)], capacity=10)
        res_16 = solve_knapsack_brute_force(inst_16)
        self.assertEqual(res_16.total_demand, 10)
        self.assertAlmostEqual(res_16.total_value, 15.0, places=4)
        self.assertEqual(len(res_16.selected_ids), 5)

        inst_tie = make_knapsack([make_vm(1, 5, 10.0), make_vm(2, 5, 10.0)], capacity=5)
        res_tie = solve_knapsack_brute_force(inst_tie)
        self.assertAlmostEqual(res_tie.total_value, 10.0, places=4)
        self.assertEqual(len(res_tie.selected_ids), 1)

        inst_21 = generate_uncorrelated(n=21, capacity=50, seed=1)
        with self.assertRaises(ValueError):
            solve_knapsack_brute_force(inst_21)

    def test_f2_b05_capacity_exceeds_total_demand_fast_path(self) -> None:
        """[Contract: M1] capacity >= total_demand fast-path avoids O(W) OOM at W=10_000_000."""
        from cloud_resource_allocation.track_a.solvers import solve_knapsack_branch_and_bound

        inst = make_knapsack([make_vm(1, 5, 10.0), make_vm(2, 7, 14.0)], capacity=10_000_000)
        t0 = time.perf_counter()
        res_2d = solve_knapsack_dp(inst, space_optimized=False)
        res_1d = solve_knapsack_dp(inst, space_optimized=True)
        res_bnb = solve_knapsack_branch_and_bound(inst)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 0.5, f"Fast-path took {elapsed:.3f}s")
        for res in (res_2d, res_1d, res_bnb):
            self.assertEqual(set(res.selected_ids), {1, 2})
            self.assertAlmostEqual(res.total_value, 24.0, places=4)

    def test_f2_b06_fptas_invalid_epsilon_and_bnb_large_w_ties(self) -> None:
        """[Contract: M1] FPTAS validates epsilon (0 < eps < 1) & tight eps=0.05; BnB handles huge W."""
        from cloud_resource_allocation.track_a.solvers import (
            solve_knapsack_fptas,
            solve_knapsack_branch_and_bound,
        )

        inst = make_knapsack(
            [make_vm(1, 500_000, 100.0), make_vm(2, 500_000, 100.0), make_vm(3, 600_000, 150.0)],
            capacity=1_000_000,
        )
        for bad_eps in (0.0, -0.1, 1.0, 1.5, float("nan"), True):
            with self.assertRaises((TypeError, ValueError)):
                solve_knapsack_fptas(inst, epsilon=bad_eps)  # type: ignore[arg-type]

        res_bnb = solve_knapsack_branch_and_bound(inst)
        self.assertAlmostEqual(res_bnb.total_value, 200.0, places=4)
        assert_knapsack_feasibility(self, inst, res_bnb)

        inst_small = generate_uncorrelated(n=15, capacity=100, seed=42)
        res_dp = solve_knapsack_dp(inst_small)
        res_fptas = solve_knapsack_fptas(inst_small, epsilon=0.05)
        assert_knapsack_feasibility(self, inst_small, res_fptas)
        self.assertGreaterEqual(res_fptas.total_value, 0.95 * res_dp.total_value - 1e-6)


class TestF3Boundary(unittest.TestCase):
    """F3: Track A Generators & SeedManager Boundary Cases."""

    def test_f3_b01_minimal_n1_and_extreme_capacity(self) -> None:
        """Preserves n=1 and extreme capacity W=1,000,000 generation."""
        inst_1 = generate_uncorrelated(n=1, capacity=50, seed=1)
        self.assertEqual(len(inst_1.requests), 1)

        inst_big = generate_uncorrelated(n=10, capacity=1_000_000, r_range=50_000, seed=3)
        self.assertEqual(inst_big.capacity, 1_000_000)
        self.assertEqual(len(inst_big.requests), 10)

    def test_f3_b02_invalid_n_and_unknown_distribution_raise(self) -> None:
        """Preserves n <= 0 and unknown distribution ValueError checks."""
        with self.assertRaises(ValueError):
            generate_uncorrelated(n=0, capacity=50)
        with self.assertRaises(ValueError):
            generate_uncorrelated(n=-5, capacity=50)
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=10, capacity=50, distribution="nonexistent_dist")

    def test_f3_b03_capacity_ratio_zero_yields_zero_capacity(self) -> None:
        """[Contract: M1] capacity_ratio=0.0 with capacity=None must produce capacity == 0 (not 1)."""
        inst = generate_knapsack_instance(n=10, capacity=None, capacity_ratio=0.0, seed=42)
        self.assertEqual(inst.capacity, 0)

    def test_f3_b04_invalid_capacity_ratio_r_range_and_offset_rejected(self) -> None:
        """[Contract: M1] Invalid capacity_ratio, r_range <= 0, and offset < 0 raise ValueError."""
        for bad_ratio in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises((TypeError, ValueError)):
                generate_knapsack_instance(n=5, capacity_ratio=bad_ratio)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, r_range=0)
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, distribution="strongly_correlated", offset=-5)

    def test_f3_b05_seed_zero_31bit_empty_stage_and_uniqueness(self) -> None:
        """Preserves SeedManager boundaries (seed=0, 2^31-1, empty stage, 100 unique seeds)."""
        SeedManager.set_seed(0)
        v1 = SeedManager.get_rng().random()
        SeedManager.set_seed(0)
        v2 = SeedManager.get_rng().random()
        self.assertEqual(v1, v2)

        SeedManager.set_seed(2147483647)
        s = SeedManager.derive_seed(2147483647, 0, "max_seed")
        self.assertGreaterEqual(s, 0)

        s_empty = SeedManager.derive_seed(42, 0, "")
        self.assertIsInstance(s_empty, int)
        self.assertGreaterEqual(s_empty, 0)

        self.assertNotEqual(
            SeedManager.derive_seed(42, 0, "stage"),
            SeedManager.derive_seed(42, 1_000_000, "stage"),
        )
        derived = {SeedManager.derive_seed(42, i, "batch") for i in range(100)}
        self.assertEqual(len(derived), 100)


class TestF4Boundary(unittest.TestCase):
    """F4: Track B Solvers Boundary & Corner Cases."""

    def test_f4_b01_empty_and_single_job_dp_and_all_five_greedies(self) -> None:
        """Preserves empty (n=0) and single-job (n=1) across DP and all 5 greedy rules."""
        empty = make_intervals([])
        res_dp0 = solve_interval_dp(empty)
        self.assertEqual(res_dp0.total_weight, 0.0)
        self.assertEqual(res_dp0.selected_ids, [])

        for rule in ("eft", "est", "sdf", "mwf", "density"):
            res_g0 = solve_interval_greedy(empty, rule=rule)
            self.assertEqual(res_g0.total_weight, 0.0)
            self.assertEqual(res_g0.selected_ids, [])

        single = make_intervals([make_job(1, 0, 10, 42.0)])
        res_dp1 = solve_interval_dp(single)
        self.assertAlmostEqual(res_dp1.total_weight, 42.0, places=4)
        self.assertEqual(res_dp1.selected_ids, [1])

        single_25 = make_intervals([make_job(1, 0, 10, 25.0)])
        for rule in ("eft", "est", "sdf", "mwf", "density"):
            res_g1 = solve_interval_greedy(single_25, rule=rule)
            self.assertAlmostEqual(res_g1.total_weight, 25.0, places=4)
            self.assertEqual(res_g1.selected_ids, [1])

    def test_f4_b02_abutting_nested_coincident_and_float_boundaries(self) -> None:
        """Preserves half-open abutting [0,5)/[5,10), nested, coincident starts, and floats."""
        abut = make_intervals([make_job(1, 0, 5, 10.0), make_job(2, 5, 10, 20.0)])
        res_abut = solve_interval_dp(abut)
        self.assertAlmostEqual(res_abut.total_weight, 30.0, places=4)
        self.assertEqual(set(res_abut.selected_ids), {1, 2})
        assert_interval_feasibility(self, abut, res_abut)

        res_eft_abut = solve_interval_greedy(
            make_intervals([make_job(1, 1, 3, 5.0), make_job(2, 3, 6, 8.0)]), rule="eft"
        )
        self.assertAlmostEqual(res_eft_abut.total_weight, 13.0, places=4)

        nested = make_intervals([
            make_job(1, 0, 100, 50.0),
            make_job(2, 0, 30, 25.0),
            make_job(3, 30, 60, 25.0),
            make_job(4, 60, 100, 25.0),
        ])
        res_nested = solve_interval_dp(nested)
        self.assertAlmostEqual(res_nested.total_weight, 75.0, places=4)
        self.assertEqual(set(res_nested.selected_ids), {2, 3, 4})

        coinc = make_intervals([
            make_job(1, 0, 10, 10.0),
            make_job(2, 0, 5, 12.0),
            make_job(3, 5, 10, 15.0),
        ])
        self.assertAlmostEqual(solve_interval_dp(coinc).total_weight, 27.0, places=4)

        flt = make_intervals([make_job(1, 0.5, 2.5, 10.0), make_job(2, 2.5, 4.75, 15.0)])
        self.assertAlmostEqual(solve_interval_dp(flt).total_weight, 25.0, places=4)

    def test_f4_b03_identical_spans_mwf_and_invalid_rule_error(self) -> None:
        """Preserves identical-span MWF tie-breaking and invalid greedy rule ValueError."""
        inst = make_intervals([
            make_job(1, 2, 8, 10.0),
            make_job(2, 2, 8, 50.0),
            make_job(3, 2, 8, 20.0),
        ])
        res = solve_interval_greedy(inst, rule="mwf")
        self.assertAlmostEqual(res.total_weight, 50.0, places=4)
        self.assertEqual(res.selected_ids, [2])

        with self.assertRaises(ValueError):
            solve_interval_greedy(make_intervals([make_job(1, 0, 5, 10.0)]), rule="bogus_heuristic")

    def test_f4_b04_partitioning_empty_single_abutting_identical_and_stress(self) -> None:
        """Preserves multi-machine partitioning boundaries (n=0, n=1, abutting, 5-clique, 15-clique)."""
        self.assertEqual(len(solve_interval_partitioning(make_intervals([]))), 0)

        inst_1 = make_intervals([make_job(1, 0, 10, 5.0)])
        part_1 = solve_interval_partitioning(inst_1)
        self.assertEqual(len(part_1), 1)
        assert_partitioning_validity(self, inst_1, part_1)

        inst_abut = make_intervals([make_job(1, 0, 1, 1.0), make_job(2, 1, 2, 1.0), make_job(3, 2, 3, 1.0)])
        part_abut = solve_interval_partitioning(inst_abut)
        self.assertEqual(len(part_abut), 1)
        assert_partitioning_validity(self, inst_abut, part_abut)

        inst_5 = make_intervals([make_job(i, 0, 10, 1.0) for i in range(1, 6)])
        part_5 = solve_interval_partitioning(inst_5)
        self.assertEqual(len(part_5), 5)
        assert_partitioning_validity(self, inst_5, part_5)

        inst_15 = make_intervals([make_job(i, 5, 25, 2.0) for i in range(1, 16)])
        part_15 = solve_interval_partitioning(inst_15)
        self.assertEqual(len(part_15), 15)
        assert_partitioning_validity(self, inst_15, part_15)

    def test_f4_b05_partitioning_detailed_empty_and_single_job(self) -> None:
        """[Contract: M1] solve_interval_partitioning_detailed handles n=0 and n=1 boundaries."""
        from cloud_resource_allocation.track_b.solvers import solve_interval_partitioning_detailed

        empty = make_intervals([])
        res_empty = solve_interval_partitioning_detailed(empty)
        assert_partitioning_result_validity(self, empty, res_empty)
        self.assertEqual(res_empty.num_machines, 0)
        self.assertEqual(res_empty.utilization, 0.0)

        single = make_intervals([make_job(1, 0.0, 10.0, 5.0)])
        res_single = solve_interval_partitioning_detailed(single)
        assert_partitioning_result_validity(self, single, res_single)
        self.assertEqual(res_single.num_machines, 1)
        self.assertAlmostEqual(res_single.utilization, 1.0, places=6)

    def test_f4_b06_track_b_brute_force_empty_and_n21_rejection(self) -> None:
        """Track B brute force returns empty for n=0 and raises ValueError for n=21."""
        res0 = solve_interval_brute_force(make_intervals([]))
        self.assertEqual(res0.total_weight, 0.0)
        self.assertEqual(res0.selected_ids, [])

        inst_21 = generate_uniform_intervals(n=21, seed=1)
        with self.assertRaises(ValueError):
            solve_interval_brute_force(inst_21)


class TestF5Boundary(unittest.TestCase):
    """F5: Track B Generators Boundary & Validation Cases."""

    def test_f5_b01_minimal_n1_across_distributions(self) -> None:
        """n=1 works cleanly across uniform, bursty, and correlated distributions."""
        for dist in ("uniform", "bursty", "correlated"):
            inst = generate_interval_instance(n=1, distribution=dist, seed=2)
            self.assertEqual(len(inst.jobs), 1)
            self.assertLess(inst.jobs[0].start, inst.jobs[0].finish)

    def test_f5_b02_invalid_n_zero_or_negative_raises(self) -> None:
        """Interval generator raises ValueError for n <= 0."""
        with self.assertRaises(ValueError):
            generate_uniform_intervals(n=0)
        with self.assertRaises(ValueError):
            generate_uniform_intervals(n=-10)

    def test_f5_b03_invalid_distribution_raises(self) -> None:
        """Unknown interval distribution name raises ValueError."""
        with self.assertRaises(ValueError):
            generate_interval_instance(n=10, distribution="invalid_dist")

    def test_f5_b04_invalid_time_horizon_and_max_duration_rejected(self) -> None:
        """[Contract: M1] time_horizon <= 0, max_duration <= 0, NaN/inf/bool raise ValueError."""
        for bad in (0.0, -5.0, float("nan"), float("inf"), True):
            with self.assertRaises((TypeError, ValueError)):
                generate_interval_instance(n=5, time_horizon=bad)  # type: ignore[arg-type]
            with self.assertRaises((TypeError, ValueError)):
                generate_interval_instance(n=5, max_duration=bad)  # type: ignore[arg-type]

    def test_f5_b05_sub_unit_max_duration_sampling_correctness(self) -> None:
        """[Contract: M1] max_duration < 1.0 (e.g., 0.25) yields 0 < duration <= 0.25 without inversion."""
        for dist in ("uniform", "bursty", "correlated"):
            inst = generate_interval_instance(
                n=20, distribution=dist, time_horizon=10.0, max_duration=0.25, seed=7
            )
            for j in inst.jobs:
                self.assertGreater(j.duration, 0.0)
                self.assertLessEqual(
                    j.duration,
                    0.25 + 1e-6,
                    f"Job duration {j.duration} exceeded max_duration=0.25 for {dist}",
                )


class TestF6Boundary(unittest.TestCase):
    """F6: OracleVerifier Boundary & Error Cases."""

    def test_f6_b01_empty_instances_both_tracks_pass(self) -> None:
        """[Contract: M1] OracleVerifier passes cleanly on empty (n=0) Track A and Track B instances."""
        rep_a = OracleVerifier.verify_track_a(make_knapsack([], capacity=50))
        assert_oracle_passed(self, rep_a)

        rep_b = OracleVerifier.verify_track_b(make_intervals([]))
        assert_oracle_passed(self, rep_b)

    def test_f6_b02_zero_capacity_track_a_passes(self) -> None:
        """[Contract: M1] OracleVerifier passes cleanly on capacity=0 Track A instance."""
        inst = make_knapsack([make_vm(1, 5, 10.0), make_vm(2, 10, 20.0)], capacity=0)
        rep = OracleVerifier.verify_track_a(inst)
        assert_oracle_passed(self, rep)

    def test_f6_b03_n20_upper_boundary_passes(self) -> None:
        """[Contract: M1] OracleVerifier passes at exact brute-force ceiling n=20."""
        inst_a = generate_uncorrelated(n=20, capacity=60, seed=42)
        assert_oracle_passed(self, OracleVerifier.verify_track_a(inst_a))

        inst_b = generate_uniform_intervals(n=20, time_horizon=50.0, max_duration=10.0, seed=42)
        assert_oracle_passed(self, OracleVerifier.verify_track_b(inst_b))

    def test_f6_b04_n21_raises_value_error_both_tracks(self) -> None:
        """OracleVerifier raises ValueError when n=21 exceeds brute-force ceiling."""
        with self.assertRaises(ValueError):
            OracleVerifier.verify_track_a(generate_uncorrelated(n=21, capacity=50, seed=1))
        with self.assertRaises(ValueError):
            OracleVerifier.verify_track_b(generate_uniform_intervals(n=21, seed=1))

    def test_f6_b05_tight_and_negative_tolerance(self) -> None:
        """[Contract: M1] Tight tolerance=1e-12 and 0.0 pass on exact integer values; negative tolerance fails."""
        inst = make_knapsack([make_vm(1, 3, 10.0), make_vm(2, 4, 20.0)], capacity=7)
        assert_oracle_passed(self, OracleVerifier.verify_track_a(inst, tolerance=1e-12))
        assert_oracle_passed(self, OracleVerifier.verify_track_a(inst, tolerance=0.0))

        try:
            neg_res = OracleVerifier.verify_track_a(inst, tolerance=-1e-6)
        except ValueError:
            return
        self.assertFalse(neg_res["passed"])


class TestF7Boundary(unittest.TestCase):
    """F7: CLI Error & Boundary Handling."""

    def test_f7_b01_missing_args_and_unknown_subcommand_fail(self) -> None:
        """CLI without arguments or unknown subcommand exits with non-zero code."""
        code1, _, _ = run_cli([])
        self.assertNotEqual(code1, 0)
        code2, _, _ = run_cli(["nonexistent_subcommand"])
        self.assertNotEqual(code2, 0)

    def test_f7_b02_track_a_and_b_invalid_args_fail(self) -> None:
        """Negative capacity, unknown algorithm, unknown rule, and unknown verify track fail."""
        for args in (
            ["track-a", "--capacity", "-10", "--n", "5"],
            ["track-a", "--algorithm", "nonexistent_algo", "--n", "5"],
            ["track-b", "--algorithm", "greedy", "--rule", "nonexistent_rule", "--n", "5"],
            ["verify", "--track", "z"],
        ):
            code, _, _ = run_cli(args)
            self.assertNotEqual(code, 0, f"Expected non-zero exit for {args}")

    def test_f7_b03_verify_zero_max_n_and_zero_instances_rejected(self) -> None:
        """[Contract: M2] verify --max-n 0, --n 0, and --instances 0 exit non-zero without ZeroDivisionError."""
        for args in (
            ["verify", "--max-n", "0"],
            ["verify", "--n", "0"],
            ["verify", "--instances", "0"],
        ):
            code, _, stderr = run_cli(args)
            self.assertNotEqual(code, 0, f"Expected non-zero exit for {args}")
            self.assertNotIn("ZeroDivisionError", stderr)

    def test_f7_b04_verify_n_above_20_rejected(self) -> None:
        """[Contract: M2] verify --n 21 and --max-n 25 exit non-zero rather than silently clamping."""
        for args in (
            ["verify", "--n", "21", "--instances", "1"],
            ["verify", "--max-n", "25", "--instances", "1"],
        ):
            code, _, _ = run_cli(args)
            self.assertNotEqual(code, 0, f"Expected non-zero exit for {args}")

    def test_f7_b05_track_a_invalid_input_file_rejected(self) -> None:
        """[Contract: M2] Missing or malformed --input-file exits non-zero cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, "does_not_exist.json")
            code1, _, stderr1 = run_cli(["track-a", "--input-file", missing])
            self.assertNotEqual(code1, 0)
            self.assertNotIn("Traceback", stderr1)

            bad_json = os.path.join(tmpdir, "bad.json")
            with open(bad_json, "w", encoding="utf-8") as f:
                f.write("{bad json")
            code2, _, stderr2 = run_cli(["track-a", "--input-file", bad_json])
            self.assertNotEqual(code2, 0)
            self.assertNotIn("Traceback", stderr2)

    def test_f7_b06_benchmark_sizes_and_experiment_invalid_seeds(self) -> None:
        """[Contract: M2] Scoped benchmark --sizes preserves metadata; invalid experiment --seeds rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            code_b, _, stderr_b = run_cli([
                "benchmark", "--suite", "dp", "--sizes", "10", "20",
                "--trials", "1", "--warmup", "0", "--output-dir", tmpdir,
            ])
            self.assertEqual(code_b, 0, f"benchmark --suite dp failed: {stderr_b}")
            with open(os.path.join(tmpdir, "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
                bdata = json.load(f)
            self.assertIn("metadata", bdata)

        for bad_seeds in ("invalid_seed", "0"):
            code_e, _, _ = run_cli(["experiment", "--seeds", bad_seeds])
            self.assertNotEqual(code_e, 0, f"Expected non-zero exit for --seeds {bad_seeds}")


class TestF8Boundary(unittest.TestCase):
    """F8: Benchmarks & Statistics Boundary Cases."""

    def test_f8_b01_experiment_quick_two_seeds_to_temp_dir(self) -> None:
        """Runs CLI experiment --quick into a temporary directory without mutating data/."""
        with tempfile.TemporaryDirectory() as tmpdir:
            code, _, stderr = run_cli([
                "experiment", "--quick", "--seeds", "42,137", "--output-dir", tmpdir,
            ], timeout=45.0)
            self.assertEqual(code, 0, f"experiment --quick failed: {stderr}")
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "summary_statistics.json")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "track_a_correlation_gaps.csv")))

    def test_f8_b02_small_n_exact_wilcoxon_and_identical_samples(self) -> None:
        """[Contract: M2] Verifies core.stats Wilcoxon handles identical samples (p=1.0) and small n."""
        from cloud_resource_allocation.core import stats as stats_mod

        res_id = stats_mod.wilcoxon_signed_rank_test([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(res_id["p_value"], 1.0, places=4)

        res_small = stats_mod.wilcoxon_signed_rank_test([1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 10.0])
        self.assertGreaterEqual(res_small["p_value"], 0.0)
        self.assertLessEqual(res_small["p_value"], 1.0)

    def test_f8_b03_run_scaling_benchmarks_invalid_cli_arg_fails(self) -> None:
        """[Contract: M2] benchmarks/run_scaling_benchmarks.py rejects unknown CLI flags."""
        script_path = os.path.join(PROJECT_ROOT, "benchmarks", "run_scaling_benchmarks.py")
        with open(script_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("argparse", src, "run_scaling_benchmarks.py lacks argparse CLI (M2)")
        code, _, _ = run_python_script("benchmarks/run_scaling_benchmarks.py", ["--unknown-flag"])
        self.assertNotEqual(code, 0)

    def test_f8_b04_deterministic_repeat_experiment_csv_outputs(self) -> None:
        """Running quick experiment twice with identical seeds yields identical algorithmic CSV rows."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            for out_dir in (tmp1, tmp2):
                code, _, stderr = run_cli([
                    "experiment", "--quick", "--seeds", "42,137", "--output-dir", out_dir,
                ], timeout=45.0)
                self.assertEqual(code, 0, f"experiment failed: {stderr}")

            with open(os.path.join(tmp1, "track_a_correlation_gaps.csv"), "r", encoding="utf-8", newline="") as f1, \
                 open(os.path.join(tmp2, "track_a_correlation_gaps.csv"), "r", encoding="utf-8", newline="") as f2:
                rows1 = list(csv.DictReader(f1))
                rows2 = list(csv.DictReader(f2))
            self.assertEqual(len(rows1), len(rows2))
            for r1, r2 in zip(rows1, rows2):
                self.assertEqual(r1["distribution"], r2["distribution"])
                self.assertEqual(r1["n"], r2["n"])
                self.assertEqual(r1["algorithm"], r2["algorithm"])
                self.assertEqual(r1["pct_gap"], r2["pct_gap"])

    def test_f8_b05_benchmark_single_trial_zero_std_safe(self) -> None:
        """Single-trial benchmark (trials=1) yields std_ns == 0.0 without division-by-zero."""
        with tempfile.TemporaryDirectory() as tmpdir:
            code, _, stderr = run_cli([
                "benchmark", "--suite", "bruteforce", "--sizes", "5", "6",
                "--trials", "1", "--warmup", "0", "--output-dir", tmpdir,
            ])
            self.assertEqual(code, 0, f"Single-trial benchmark failed: {stderr}")
            with open(os.path.join(tmpdir, "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
                data = json.load(f)
            meas = data["benchmarks"]["bruteforce_scaling"]["measurements"]
            for m in meas:
                self.assertEqual(m["runs"], 1)
                self.assertEqual(m["std_ns"], 0.0)


class TestF9Boundary(unittest.TestCase):
    """F9: Publication Plot Boundary & Error Cases."""

    def test_f9_b01_cli_plot_missing_input_exits_nonzero(self) -> None:
        """CLI plot with nonexistent input JSON exits non-zero cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            code, _, stderr = run_cli([
                "plot", "--input", os.path.join(tmpdir, "missing.json"), "--output-dir", tmpdir,
            ])
            self.assertNotEqual(code, 0)
            self.assertNotIn("Traceback", stderr)

    def test_f9_b02_svg_xml_escaping_and_parse_integrity(self) -> None:
        """All canonical SVGs parse cleanly as UTF-8 XML without unescaped character errors."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        for stem in CANONICAL_FIGURE_STEMS:
            fpath = os.path.join(fig_dir, f"{stem}.svg")
            with open(fpath, "r", encoding="utf-8") as f:
                raw = f.read()
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"))

    def test_f9_b03_plot_flat_zero_range_and_zero_variance_data(self) -> None:
        """Plot generator handles flat/zero-variance benchmark data without NaN or ZeroDivisionError."""
        flat_data = {
            "metadata": {"timestamp": "test", "base_seed": 42, "trials": 1, "warmup_runs": 0},
            "benchmarks": {
                "bruteforce_scaling": {
                    "measurements": [
                        {"parameter_value": 5, "mean_ms": 0.1, "std_ms": 0.0, "mean_ns": 100000},
                        {"parameter_value": 6, "mean_ms": 0.1, "std_ms": 0.0, "mean_ns": 100000},
                    ],
                    "curve_fit": {"parameters": {"a": 0.1, "k": 0.0}, "r_squared": 1.0, "rmse": 0.0, "empirical_exponent": 0.0},
                },
                "dp_scaling_vs_n": {
                    "measurements": [
                        {"parameter_value": 50, "mean_ms": 1.0, "std_ms": 0.0},
                        {"parameter_value": 100, "mean_ms": 1.0, "std_ms": 0.0},
                    ],
                    "curve_fit": {"parameters": {"c": 0.01}, "r_squared": 1.0, "empirical_exponent": 0.0},
                },
                "greedy_scaling_vs_n": {
                    "measurements": [
                        {"parameter_value": 50, "mean_ms": 0.1, "std_ms": 0.0},
                        {"parameter_value": 100, "mean_ms": 0.1, "std_ms": 0.0},
                    ],
                    "curve_fit": {"parameters": {"c": 0.001}, "r_squared": 1.0, "empirical_exponent": 0.0},
                },
                "wis_dp_scaling_vs_n": {
                    "measurements": [
                        {"parameter_value": 50, "mean_ms": 0.2, "std_ms": 0.0},
                        {"parameter_value": 100, "mean_ms": 0.2, "std_ms": 0.0},
                    ],
                    "curve_fit": {"parameters": {"c": 0.002}, "r_squared": 1.0, "empirical_exponent": 0.0},
                },
                "dp_scaling_vs_w": {
                    "measurements": [
                        {"parameter_value": 100, "mean_ms": 0.5, "std_ms": 0.0},
                        {"parameter_value": 200, "mean_ms": 0.5, "std_ms": 0.0},
                    ],
                    "curve_fit": {"parameters": {"c": 0.0025}, "r_squared": 1.0, "rmse": 0.0, "empirical_exponent": 0.0},
                },
                "distribution_gap_sweep": {
                    "distributions": {
                        "uncorrelated": {"modified_greedy_gap_pct": {"mean": 0.0, "std": 0.0}, "density_greedy_gap_pct": {"mean": 0.0, "std": 0.0}},
                        "weakly-correlated": {"modified_greedy_gap_pct": {"mean": 0.0, "std": 0.0}, "density_greedy_gap_pct": {"mean": 0.0, "std": 0.0}},
                        "strongly-correlated": {"modified_greedy_gap_pct": {"mean": 0.0, "std": 0.0}, "density_greedy_gap_pct": {"mean": 0.0, "std": 0.0}},
                        "subset-sum": {"modified_greedy_gap_pct": {"mean": 0.0, "std": 0.0}, "density_greedy_gap_pct": {"mean": 0.0, "std": 0.0}},
                    },
                },
                "capacity_alpha_sweep": {
                    "alphas": [0.2, 0.5],
                    "data": {
                        "uncorrelated": [{"alpha": 0.2, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}, {"alpha": 0.5, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}],
                        "weakly-correlated": [{"alpha": 0.2, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}, {"alpha": 0.5, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}],
                        "strongly-correlated": [{"alpha": 0.2, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}, {"alpha": 0.5, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}],
                        "subset-sum": [{"alpha": 0.2, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}, {"alpha": 0.5, "mean_gap_pct": 0.0, "std_gap_pct": 0.0}],
                    },
                },
                "pareto_sweep": {
                    "points": [
                        {"algorithm": "Modified Greedy", "runtime_ms": 0.1, "optimality_gap_pct": 0.0},
                        {"algorithm": "0/1 Knapsack DP (1D)", "runtime_ms": 1.0, "optimality_gap_pct": 0.0},
                    ],
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            in_json = os.path.join(tmpdir, "flat.json")
            out_dir = os.path.join(tmpdir, "figs")
            with open(in_json, "w", encoding="utf-8") as f:
                json.dump(flat_data, f)
            code, _, stderr = run_cli(["plot", "--input", in_json, "--output-dir", out_dir])
            self.assertEqual(code, 0, f"Plot failed on flat data: {stderr}")
            for stem in CANONICAL_FIGURE_STEMS:
                with open(os.path.join(out_dir, f"{stem}.svg"), "r", encoding="utf-8") as f:
                    svg = f.read()
                self.assertNotIn("NaN", svg)
                ET.fromstring(svg)

    def test_f9_b04_plot_creates_nested_output_directory(self) -> None:
        """CLI plot automatically creates nested nonexistent --output-dir."""
        bench_json = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, "a", "b", "c")
            code, _, stderr = run_cli(["plot", "--input", bench_json, "--output-dir", nested])
            self.assertEqual(code, 0, f"Nested plot dir failed: {stderr}")
            self.assertTrue(os.path.isdir(nested))

    def test_f9_b05_canonical_png_chunk_crc_and_dimensions(self) -> None:
        """Every canonical PNG passes CRC32 chunk verification and exceeds 300x200."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        for stem in CANONICAL_FIGURE_STEMS:
            with open(os.path.join(fig_dir, f"{stem}.png"), "rb") as f:
                info = validate_png_bytes(f.read(), check_text_regions=False)
            self.assertGreater(info["width"], 300)
            self.assertGreater(info["height"], 200)


class TestF10Boundary(unittest.TestCase):
    """F10: Web Dashboard Backend Boundary, Validation & Security Cases."""

    def test_f10_b01_track_a_capacity_zero_preserved(self) -> None:
        """[Contract: M3] POST /api/track-a with capacity=0 returns HTTP 200 and capacity==0."""
        with DashboardTestServer() as srv:
            status, _, body = http_request(
                srv.port,
                "POST",
                "/api/track-a",
                body={"n": 5, "capacity": 0, "seed": 42},
            )
            self.assertEqual(status, 200)
            data = json.loads(body.decode("utf-8"))
            self.assertEqual(data["capacity"], 0)
            for res in data["results"]:
                self.assertEqual(res["total_value"], 0.0)
                self.assertEqual(res["selected_count"], 0)

    def test_f10_b02_track_a_validation_oom_and_bool_400(self) -> None:
        """[Contract: M3] Negative capacity, OOM capacity > 50000, n bounds, bools, and unknown dist -> HTTP 400."""
        bad_payloads = [
            {"n": 5, "capacity": -1},
            {"n": 5, "capacity": 50001},
            {"n": 0, "capacity": 10},
            {"n": 201, "capacity": 10},
            {"n": True, "capacity": 10},
            {"n": 5, "capacity": False},
            {"n": 5, "capacity": 10, "distribution": "bogus_dist"},
        ]
        with DashboardTestServer() as srv:
            for payload in bad_payloads:
                with self.subTest(payload=payload):
                    status, _, _ = http_request(srv.port, "POST", "/api/track-a", body=payload)
                    self.assertEqual(status, 400, f"Expected 400 for {payload}, got {status}")

    def test_f10_b03_malformed_json_and_unknown_routes(self) -> None:
        """Malformed JSON returns 400; unknown POST /api/* and GET routes return 404."""
        with DashboardTestServer() as srv:
            st_bad, _, _ = http_request(srv.port, "POST", "/api/track-a", body="{bad")
            self.assertEqual(st_bad, 400)

            st_unk_post, _, _ = http_request(srv.port, "POST", "/api/unknown", body={})
            self.assertEqual(st_unk_post, 404)

            st_unk_get, _, _ = http_request(srv.port, "GET", "/nonexistent")
            self.assertEqual(st_unk_get, 404)

    def test_f10_b04_figures_path_traversal_and_missing_file(self) -> None:
        """[Contract: M3] Raw and URL-encoded path traversal on /figures/ never return 200 or file contents."""
        with DashboardTestServer() as srv:
            for attack_path in (
                "/figures/../server.py",
                "/figures/%2e%2e%2fweb_dashboard%2fserver.py",
                "/figures/..%2F..%2FREADME.md",
            ):
                st, _, body = http_request(srv.port, "GET", attack_path)
                self.assertIn(st, (403, 404), f"Traversal {attack_path} returned {st}")
                self.assertNotIn(b"DashboardHandler", body)

            st_miss, _, _ = http_request(srv.port, "GET", "/figures/does_not_exist.svg")
            self.assertEqual(st_miss, 404)

    def test_f10_b05_track_b_and_verify_invalid_bounds_400(self) -> None:
        """[Contract: M3] Invalid Track B n/distribution and invalid /api/verify bounds return HTTP 400."""
        with DashboardTestServer() as srv:
            for payload in (
                {"n": 0, "distribution": "uniform"},
                {"n": 101, "distribution": "uniform"},
                {"n": 10, "distribution": "invalid_dist"},
            ):
                st, _, _ = http_request(srv.port, "POST", "/api/track-b", body=payload)
                self.assertEqual(st, 400, f"Expected 400 for Track B {payload}, got {st}")

            for vpayload in (
                {"instances": 0, "max_n": 8},
                {"instances": 21, "max_n": 8},
                {"instances": 2, "max_n": 0},
                {"instances": 2, "max_n": 19},
            ):
                st, _, _ = http_request(srv.port, "POST", "/api/verify", body=vpayload)
                self.assertEqual(st, 400, f"Expected 400 for /api/verify {vpayload}, got {st}")


class TestF11Boundary(unittest.TestCase):
    """F11: Web Dashboard UI Boundary & Security Hygiene Cases."""

    def _load(self):
        with open(os.path.join(PROJECT_ROOT, "web_dashboard", "index.html"), "r", encoding="utf-8") as f:
            txt = f.read()
        return txt, analyze_dashboard_html(txt)

    def test_f11_b01_a_cap_input_allows_zero(self) -> None:
        """[Contract: M3] Capacity input #a-cap allows 0 (min='0')."""
        _, analysis = self._load()
        cap_attrs = analysis["inputs"].get("a-cap", {})
        self.assertEqual(cap_attrs.get("min"), "0")

    def test_f11_b02_a_dist_select_contains_all_five_distributions(self) -> None:
        """[Contract: M3] Distribution dropdown #a-dist includes all 5 Martello-Toth distributions."""
        _, analysis = self._load()
        opts = set(analysis["select_options"].get("a-dist", []))
        for dist in (
            "uncorrelated",
            "weakly_correlated",
            "strongly_correlated",
            "inverse_strongly_correlated",
            "subset_sum",
        ):
            self.assertIn(dist, opts)

    def test_f11_b03_no_todo_or_unbalanced_html_tags(self) -> None:
        """web_dashboard/index.html contains no TODO/FIXME markers or unbalanced tags."""
        txt, analysis = self._load()
        self.assertEqual(analysis["unbalanced_errors"], [])
        self.assertIsNone(re.search(r"\b(?:TODO|FIXME|TBD)\b", txt))

    def test_f11_b04_escape_html_protects_error_rendering(self) -> None:
        """[Contract: M3] escapeHtml helper is invoked when rendering error messages."""
        _, analysis = self._load()
        js = analysis["script_text"]
        self.assertIn("escapeHtml", analysis["defined_functions"])
        self.assertIn("escapeHtml(", js)

    def test_f11_b05_aria_roles_and_live_region_present(self) -> None:
        """[Contract: M3] Accessibility ARIA tablist/tab roles and aria-live region are present."""
        _, analysis = self._load()
        self.assertIn("tab", analysis["aria_roles"])
        self.assertGreater(len(analysis["aria_live_ids"]), 0)


class TestF12Boundary(unittest.TestCase):
    """F12: Documentation & Academic Paper Boundary Checks."""

    def test_f12_b01_no_broken_markdown_image_links(self) -> None:
        """[Contract: M4] All local Markdown image links in README.md and paper/REPORT.md resolve."""
        for rel, base_dir in (
            ("README.md", PROJECT_ROOT),
            (os.path.join("paper", "REPORT.md"), os.path.join(PROJECT_ROOT, "paper")),
        ):
            with open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8") as f:
                md = f.read()
            for img_path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):
                if img_path.startswith("http"):
                    continue
                target = os.path.join(base_dir, img_path)
                self.assertTrue(os.path.exists(target), f"Broken image link '{img_path}' in {rel}")

    def test_f12_b02_no_tbd_todo_fixme_markers_in_docs(self) -> None:
        """No unresolved TBD, FIXME, or TODO markers exist in documentation files."""
        for rel in (
            "README.md",
            os.path.join("paper", "REPORT.md"),
            os.path.join("paper", "IEEE_Conference_Paper.tex"),
            os.path.join("docs", "THEORETICAL_ANALYSIS.md"),
        ):
            with open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIsNone(
                re.search(r"\b(?:TBD|FIXME|TODO)\b", txt),
                f"Unresolved marker found in {rel}",
            )

    def test_f12_b03_all_five_track_a_distributions_documented(self) -> None:
        """README.md and IEEE_Conference_Paper.tex document all 5 Track A distributions."""
        with open(os.path.join(PROJECT_ROOT, "README.md"), "r", encoding="utf-8") as f:
            readme = f.read().lower()
        with open(os.path.join(PROJECT_ROOT, "paper", "IEEE_Conference_Paper.tex"), "r", encoding="utf-8") as f:
            tex = f.read().lower()

        for text in (readme, tex):
            for kw in ("uncorrelated", "weakly", "strongly", "inverse", "subset"):
                self.assertIn(kw, text)

    def test_f12_b04_latex_document_structure_valid(self) -> None:
        """IEEE_Conference_Paper.tex has balanced \\begin{document} and \\end{document}."""
        with open(os.path.join(PROJECT_ROOT, "paper", "IEEE_Conference_Paper.tex"), "r", encoding="utf-8") as f:
            tex = f.read()
        self.assertIn(r"\begin{document}", tex)
        self.assertIn(r"\end{document}", tex)
        self.assertLess(tex.index(r"\begin{document}"), tex.index(r"\end{document}"))

    def test_f12_b05_report_md_figures_are_canonical(self) -> None:
        """[Contract: M4] paper/REPORT.md references only canonical non-duplicated figures."""
        with open(os.path.join(PROJECT_ROOT, "paper", "REPORT.md"), "r", encoding="utf-8") as f:
            report = f.read()
        for dup in REMOVED_DUPLICATE_FIGURE_STEMS:
            self.assertNotIn(dup, report)
        for stem in CANONICAL_FIGURE_STEMS:
            self.assertIn(stem, report)


class TestF13Boundary(unittest.TestCase):
    """F13: E2E Runner & Utilities Boundary Cases."""

    def test_f13_b01_runner_tier5_only_selects_exclusively_tier5(self) -> None:
        """build_test_suite(tier5_only=True) selects only Tier 5 (strictly smaller than full suite)."""
        from tests.e2e.runner import build_test_suite

        t5 = build_test_suite(tier5_only=True)
        full = build_test_suite()
        self.assertGreaterEqual(t5.countTestCases(), 36)
        self.assertLess(t5.countTestCases(), full.countTestCases())

    def test_f13_b02_runner_invalid_flag_exits_nonzero(self) -> None:
        """python -m tests.e2e.runner --nonexistent-tier exits with non-zero code."""
        code, _, _ = run_python_module("tests.e2e.runner", ["--nonexistent-tier"])
        self.assertNotEqual(code, 0)

    def test_f13_b03_utils_generators_reject_non_positive_n(self) -> None:
        """tests.e2e.utils generator wrappers reject n <= 0."""
        with self.assertRaises(ValueError):
            generate_uncorrelated(n=0, capacity=10)
        with self.assertRaises(ValueError):
            generate_inverse_strongly_correlated(n=-1, capacity=10)
        with self.assertRaises(ValueError):
            generate_uniform_intervals(n=0)

    def test_f13_b04_utils_oracle_helper_rejects_raw_bool_and_errors(self) -> None:
        """assert_oracle_passed rejects raw booleans, missing keys, and non-empty errors."""
        for bad in (
            True,
            False,
            {"passed": True, "errors": ["err"], "details": {}},
            {"passed": True, "errors": []},
        ):
            with self.assertRaises(AssertionError):
                assert_oracle_passed(self, bad)

    def test_f13_b05_runner_tiers_1_to_4_combinable_excludes_tier5(self) -> None:
        """Combining --tier1-only..--tier4-only equals sum of Tiers 1-4 and excludes Tier 5."""
        from tests.e2e.runner import build_test_suite

        t1_4 = build_test_suite(tier1_only=True, tier2_only=True, tier3_only=True, tier4_only=True)
        t5 = build_test_suite(tier5_only=True)
        full = build_test_suite()
        self.assertEqual(t1_4.countTestCases() + t5.countTestCases(), full.countTestCases())


if __name__ == "__main__":
    unittest.main()
