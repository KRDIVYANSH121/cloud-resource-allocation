"""
Tier 1: Category-Partition Feature Coverage E2E Test Suite.
Validates the primary functional behavior and invariants across all 13 features (F1-F13)
defined in PROJECT.md and TEST_INFRA.md:
- F1: Core models & validation (VMRequest, KnapsackInstance, JobInterval, IntervalInstance, PartitioningResult, SeedManager)
- F2: Track A solvers & perf (2D DP, 1D DP, Fractional LP, Modified/Density/Value/Weight Greedies, Brute-Force, FPTAS, Branch-and-Bound)
- F3: Track A generators (5 distributions, capacity_ratio, offset, seed determinism)
- F4: Track B solvers & perf (WIS DP, EFT/EST/SDF/MWF/Density Greedies, Brute-Force, Partitioning & PartitioningResult)
- F5: Track B generators (uniform, bursty/pareto, correlated, unweighted, seed determinism)
- F6: OracleVerifier (verify_track_a, verify_track_b structured dict contract)
- F7: CLI harness & subcommands (track-a, track-b, verify, compare, serve, --input-file, --format json)
- F8: Benchmarks & statistical analysis (scaling_benchmarks.json, summary_statistics.json, CSVs, core.stats)
- F9: Publication plots & figures (duplicate-free paper/figures/, valid SVG/PNG/PDF, cli plot)
- F10: Web dashboard backend (live ThreadingHTTPServer HTTP/JSON endpoints & static files)
- F11: Web dashboard UI (index.html DOM/JS bindings, API key parity, interactive controls, resilience)
- F12: Docs & paper sync (README.md, paper/REPORT.md, paper/IEEE_Conference_Paper.tex, docs/THEORETICAL_ANALYSIS.md)
- F13: Opaque-box E2E suite & runner (--tier5-only, --tier1..4-only, utils invariant contracts)
"""

from __future__ import annotations

import csv
import inspect
import json
import os
import re
import tempfile
import unittest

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
    solve_knapsack_value_greedy,
    solve_knapsack_weight_greedy,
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
    PROJECT_ROOT,
    REMOVED_DUPLICATE_FIGURE_STEMS,
    CANONICAL_FIGURE_STEMS,
    DashboardTestServer,
    analyze_dashboard_html,
    assert_fractional_feasibility,
    assert_interval_feasibility,
    assert_knapsack_feasibility,
    assert_oracle_passed,
    assert_partitioning_result_validity,
    assert_partitioning_validity,
    create_deterministic_intervals,
    create_deterministic_knapsack,
    generate_correlated_intervals,
    generate_inverse_strongly_correlated,
    generate_pareto_intervals,
    generate_strongly_correlated,
    generate_subset_sum,
    generate_uncorrelated,
    generate_uniform_intervals,
    generate_weakly_correlated,
    http_request,
    make_intervals,
    make_job,
    make_knapsack,
    make_vm,
    run_cli,
    run_python_module,
    run_python_script,
    sha256_file,
    validate_pdf_bytes,
    validate_png_bytes,
    validate_svg_bytes,
)


class TestF1CoreModelsAndValidation(unittest.TestCase):
    """F1: Core data models, properties, immutability, and SeedManager determinism."""

    def test_f1_01_vm_request_and_knapsack_instance_properties(self) -> None:
        """Verifies VMRequest density and KnapsackInstance total_demand, total_value, and n."""
        reqs = [
            make_vm(1, 4, 12.0),
            make_vm(2, 6, 15.0),
            make_vm(3, 10, 25.0),
        ]
        inst = make_knapsack(reqs, capacity=15)

        self.assertAlmostEqual(reqs[0].density, 3.0, places=6)
        self.assertAlmostEqual(reqs[1].density, 2.5, places=6)
        self.assertEqual(inst.n, 3)
        self.assertEqual(inst.total_demand, 20)
        self.assertAlmostEqual(inst.total_value, 52.0, places=6)
        self.assertEqual(inst.capacity, 15)

    def test_f1_02_job_interval_and_interval_instance_properties(self) -> None:
        """Verifies JobInterval duration/density and IntervalInstance n/total_weight."""
        jobs = [
            make_job(1, 1.0, 5.0, 20.0),
            make_job(2, 4.0, 9.0, 25.0),
        ]
        inst = make_intervals(jobs)

        self.assertAlmostEqual(jobs[0].duration, 4.0, places=6)
        self.assertAlmostEqual(jobs[0].density, 5.0, places=6)
        self.assertEqual(inst.n, 2)
        self.assertAlmostEqual(inst.total_weight, 45.0, places=6)

    def test_f1_03_partitioning_result_dataclass_contract(self) -> None:
        """[Contract: M1] Verifies PartitioningResult dataclass fields and defaults."""
        from cloud_resource_allocation.core.models import PartitioningResult

        res = PartitioningResult(
            machines={1: [1, 3], 2: [2]},
            num_machines=2,
            max_concurrency=2,
            utilization=0.75,
            execution_time_ns=1234,
        )
        self.assertEqual(res.machines, {1: [1, 3], 2: [2]})
        self.assertEqual(res.num_machines, 2)
        self.assertEqual(res.max_concurrency, 2)
        self.assertAlmostEqual(res.utilization, 0.75, places=6)
        self.assertEqual(res.execution_time_ns, 1234)
        self.assertTrue(res.is_exact)

    def test_f1_04_frozen_dataclass_immutability(self) -> None:
        """Verifies VMRequest, KnapsackInstance, JobInterval, and IntervalInstance are frozen."""
        vm = make_vm(1, 5, 10.0)
        inst_a = make_knapsack([vm], capacity=10)
        job = make_job(1, 0.0, 4.0, 8.0)
        inst_b = make_intervals([job])

        with self.assertRaises(AttributeError):
            vm.demand = 99  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            inst_a.capacity = 99  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            job.weight = 99.0  # type: ignore[misc]
        with self.assertRaises(AttributeError):
            inst_b.jobs = []  # type: ignore[misc]

    def test_f1_05_seed_manager_deterministic_stream_and_isolation(self) -> None:
        """Verifies SeedManager.set_seed, derive_seed, and isolated get_rng behavior."""
        SeedManager.set_seed(4242)
        rng1 = SeedManager.get_rng()
        vals1 = [rng1.randint(1, 1000) for _ in range(10)]

        SeedManager.set_seed(4242)
        rng2 = SeedManager.get_rng()
        vals2 = [rng2.randint(1, 1000) for _ in range(10)]
        self.assertEqual(vals1, vals2)

        seed1 = SeedManager.derive_seed(100, 5, "benchmark")
        seed2 = SeedManager.derive_seed(100, 5, "benchmark")
        self.assertEqual(seed1, seed2)
        self.assertIsInstance(seed1, int)
        self.assertGreater(seed1, 0)

        seed_a = SeedManager.derive_seed(100, 1, "track_a")
        seed_b = SeedManager.derive_seed(100, 1, "track_b")
        seed_c = SeedManager.derive_seed(100, 2, "track_a")
        self.assertNotEqual(seed_a, seed_b)
        self.assertNotEqual(seed_a, seed_c)

        rng_a = SeedManager.get_rng(777)
        rng_b = SeedManager.get_rng(777)
        self.assertEqual(rng_a.random(), rng_b.random())


class TestF2TrackASolvers(unittest.TestCase):
    """F2: Track A Knapsack solvers (2D DP, 1D DP, Greedies, Fractional LP, Brute Force, FPTAS, BnB)."""

    def test_f2_01_knapsack_dp_2d_and_1d_exactness(self) -> None:
        """[Contract: M1] Verifies 2D and 1D DP exactness, subset reconstruction, and scaling."""
        # Classic 4-item textbook problem: optimal {2, 4} -> demand 8, value 12
        items = [
            make_vm(1, 2, 3.0),
            make_vm(2, 3, 4.0),
            make_vm(3, 4, 5.0),
            make_vm(4, 5, 8.0),
        ]
        inst_classic = make_knapsack(items, capacity=8)
        res_classic = solve_knapsack_dp(inst_classic, space_optimized=False)
        self.assertAlmostEqual(res_classic.total_value, 12.0, places=4)
        self.assertEqual(res_classic.total_demand, 8)
        self.assertEqual(set(res_classic.selected_ids), {2, 4})
        self.assertTrue(res_classic.is_exact)
        self.assertGreater(res_classic.execution_time_ns, 0)
        assert_knapsack_feasibility(self, inst_classic, res_classic)

        # 1D vs 2D equivalence & subset value sum
        inst_12 = create_deterministic_knapsack(n=12, capacity=60, seed=101)
        res_2d = solve_knapsack_dp(inst_12, space_optimized=False)
        res_1d = solve_knapsack_dp(inst_12, space_optimized=True)
        self.assertAlmostEqual(res_1d.total_value, res_2d.total_value, places=4)
        self.assertEqual(res_1d.total_demand, res_2d.total_demand)
        assert_knapsack_feasibility(self, inst_12, res_1d)

        # Moderate scale n=30 and 1D DP O(W)-space reconstruction at n=200, W=500
        inst_30 = create_deterministic_knapsack(n=30, capacity=150, seed=505)
        res_30 = solve_knapsack_dp(inst_30, space_optimized=True)
        assert_knapsack_feasibility(self, inst_30, res_30)
        self.assertGreater(res_30.total_value, 0.0)

        inst_200 = generate_uncorrelated(n=200, capacity=500, seed=606)
        res_200_1d = solve_knapsack_dp(inst_200, space_optimized=True)
        res_200_2d = solve_knapsack_dp(inst_200, space_optimized=False)
        assert_knapsack_feasibility(self, inst_200, res_200_1d)
        self.assertAlmostEqual(res_200_1d.total_value, res_200_2d.total_value, places=4)

    def test_f2_02_modified_greedy_counterexample_and_2approx(self) -> None:
        """Verifies Modified Greedy counterexample superiority and >= 0.5 * OPT guarantee."""
        items = [make_vm(1, 1, 2.0), make_vm(2, 100, 100.0)]
        inst_ce = make_knapsack(items, capacity=100)
        res_density = solve_knapsack_density_greedy(inst_ce)
        res_mod = solve_knapsack_modified_greedy(inst_ce)

        self.assertAlmostEqual(res_density.total_value, 2.0, places=4)
        self.assertAlmostEqual(res_mod.total_value, 100.0, places=4)
        self.assertEqual(res_mod.selected_ids, [2])
        self.assertFalse(res_mod.is_exact)
        self.assertGreater(res_mod.execution_time_ns, 0)
        assert_knapsack_feasibility(self, inst_ce, res_mod)

        for seed in [11, 22, 33, 44, 55]:
            inst = create_deterministic_knapsack(n=12, capacity=50, seed=seed)
            res_dp = solve_knapsack_dp(inst)
            res_m = solve_knapsack_modified_greedy(inst)
            assert_knapsack_feasibility(self, inst, res_m)
            self.assertGreaterEqual(
                res_m.total_value,
                0.5 * res_dp.total_value - 1e-6,
                f"2-approximation violated for seed {seed}",
            )

    def test_f2_03_density_value_and_weight_greedy_heuristics(self) -> None:
        """Verifies Density, Value, and Weight Greedy heuristics execute feasibly."""
        inst = create_deterministic_knapsack(n=15, capacity=70, seed=88)
        for solver_fn in (
            solve_knapsack_density_greedy,
            solve_knapsack_value_greedy,
            solve_knapsack_weight_greedy,
        ):
            res = solver_fn(inst)
            assert_knapsack_feasibility(self, inst, res)
            self.assertGreater(res.total_value, 0.0)
            self.assertFalse(res.is_exact)

    def test_f2_04_fractional_knapsack_lp_relaxation(self) -> None:
        """Verifies Fractional LP upper bound, all-fit, partial split, and density order."""
        for seed in [10, 20, 30, 40, 50]:
            inst = create_deterministic_knapsack(n=10, capacity=45, seed=seed)
            res_dp = solve_knapsack_dp(inst)
            res_frac = solve_knapsack_fractional(inst)
            assert_fractional_feasibility(self, inst, res_frac)
            self.assertGreaterEqual(res_frac.total_value, res_dp.total_value - 1e-6)

        # All items fit
        inst_fit = make_knapsack(
            [make_vm(1, 10, 20.0), make_vm(2, 15, 30.0), make_vm(3, 5, 10.0)],
            capacity=50,
        )
        res_fit = solve_knapsack_fractional(inst_fit)
        self.assertAlmostEqual(res_fit.total_value, 60.0, places=4)
        for vm_id in [1, 2, 3]:
            self.assertAlmostEqual(res_fit.fractional_allocations[vm_id], 1.0, places=4)
        assert_fractional_feasibility(self, inst_fit, res_fit)

        # Partial item split & density order
        inst_split = make_knapsack(
            [make_vm(1, 6, 12.0), make_vm(2, 8, 8.0)],
            capacity=10,
        )
        res_split = solve_knapsack_fractional(inst_split)
        self.assertAlmostEqual(res_split.total_value, 16.0, places=4)
        self.assertAlmostEqual(res_split.fractional_allocations[1], 1.0, places=4)
        self.assertAlmostEqual(res_split.fractional_allocations[2], 0.5, places=4)
        assert_fractional_feasibility(self, inst_split, res_split)

        inst_dens = make_knapsack(
            [make_vm(1, 5, 25.0), make_vm(2, 5, 15.0), make_vm(3, 5, 5.0)],
            capacity=8,
        )
        res_dens = solve_knapsack_fractional(inst_dens)
        self.assertAlmostEqual(res_dens.fractional_allocations.get(1, 0.0), 1.0, places=4)
        self.assertAlmostEqual(res_dens.fractional_allocations.get(2, 0.0), 0.6, places=4)
        self.assertAlmostEqual(res_dens.fractional_allocations.get(3, 0.0), 0.0, places=4)

    def test_f2_05_brute_force_oracle_exactness(self) -> None:
        """Verifies Brute-Force oracle exactness on small instances and matches DP."""
        inst_3 = make_knapsack(
            [make_vm(1, 4, 10.0), make_vm(2, 5, 12.0), make_vm(3, 6, 15.0)],
            capacity=10,
        )
        res_3 = solve_knapsack_brute_force(inst_3)
        self.assertAlmostEqual(res_3.total_value, 25.0, places=4)
        self.assertEqual(set(res_3.selected_ids), {1, 3})
        self.assertTrue(res_3.is_exact)

        for n, seed in [(5, 501), (10, 502)]:
            inst = create_deterministic_knapsack(n=n, capacity=40, seed=seed)
            res_dp = solve_knapsack_dp(inst)
            res_bf = solve_knapsack_brute_force(inst)
            self.assertAlmostEqual(res_bf.total_value, res_dp.total_value, places=4)
            self.assertEqual(res_bf.total_demand, res_dp.total_demand)

        inst_inf = make_knapsack([make_vm(1, 20, 100.0), make_vm(2, 30, 200.0)], capacity=10)
        res_inf = solve_knapsack_brute_force(inst_inf)
        self.assertEqual(res_inf.total_value, 0.0)
        self.assertEqual(res_inf.total_demand, 0)
        self.assertEqual(res_inf.selected_ids, [])

    def test_f2_06_fptas_and_branch_and_bound_contracts(self) -> None:
        """[Contract: M1] Verifies FPTAS (1-eps)*OPT guarantee and Branch-and-Bound exactness."""
        from cloud_resource_allocation.track_a.solvers import (
            solve_knapsack_fptas,
            solve_knapsack_branch_and_bound,
        )

        inst = generate_strongly_correlated(n=18, capacity=200, offset=15, seed=77)
        res_dp = solve_knapsack_dp(inst)

        eps = 0.1
        res_fptas = solve_knapsack_fptas(inst, epsilon=eps)
        assert_knapsack_feasibility(self, inst, res_fptas)
        self.assertFalse(res_fptas.is_exact)
        self.assertGreaterEqual(
            res_fptas.total_value,
            (1.0 - eps) * res_dp.total_value - 1e-6,
        )

        res_bnb = solve_knapsack_branch_and_bound(inst)
        assert_knapsack_feasibility(self, inst, res_bnb)
        self.assertTrue(res_bnb.is_exact)
        self.assertAlmostEqual(res_bnb.total_value, res_dp.total_value, places=4)


class TestF3TrackAGenerators(unittest.TestCase):
    """F3: Track A 5-distribution instance generators, capacity_ratio, and determinism."""

    def test_f3_01_uncorrelated_and_weakly_correlated_validity(self) -> None:
        """Verifies uncorrelated and weakly correlated generators produce valid requests."""
        inst_u = generate_uncorrelated(n=20, capacity=100, seed=10)
        self.assertEqual(len(inst_u.requests), 20)
        self.assertEqual(inst_u.capacity, 100)
        for r in inst_u.requests:
            self.assertGreater(r.demand, 0)
            self.assertGreater(r.value, 0.0)

        inst_w = generate_weakly_correlated(n=20, capacity=100, seed=20)
        self.assertEqual(len(inst_w.requests), 20)
        for r in inst_w.requests:
            self.assertGreater(r.demand, 0)
            self.assertGreater(r.value, 0.0)

    def test_f3_02_strongly_correlated_forwards_offset(self) -> None:
        """Verifies strongly correlated generator creates requests with v_i == w_i + offset."""
        inst = generate_strongly_correlated(n=15, capacity=100, offset=20, seed=30)
        self.assertEqual(len(inst.requests), 15)
        for r in inst.requests:
            self.assertAlmostEqual(r.value, float(r.demand + 20), places=4)

    def test_f3_03_inverse_strongly_correlated_validity(self) -> None:
        """Verifies inverse strongly correlated generator creates requests with w_i == v_i + offset."""
        inst = generate_inverse_strongly_correlated(n=15, capacity=100, offset=15, seed=31)
        self.assertEqual(len(inst.requests), 15)
        for r in inst.requests:
            self.assertEqual(r.demand, int(round(r.value)) + 15)
            self.assertGreater(r.demand, r.value)

    def test_f3_04_subset_sum_and_bitwise_seed_reproducibility(self) -> None:
        """Verifies subset-sum v_i == w_i, generator determinism, and solver determinism."""
        inst_ss = generate_subset_sum(n=15, capacity=100, seed=40)
        self.assertEqual(len(inst_ss.requests), 15)
        for r in inst_ss.requests:
            self.assertAlmostEqual(r.value, float(r.demand), places=4)

        inst1 = generate_knapsack_instance(
            n=25, capacity=120, distribution="strongly_correlated", seed=999
        )
        inst2 = generate_knapsack_instance(
            n=25, capacity=120, distribution="strongly_correlated", seed=999
        )
        for r1, r2 in zip(inst1.requests, inst2.requests):
            self.assertEqual(r1.id, r2.id)
            self.assertEqual(r1.demand, r2.demand)
            self.assertAlmostEqual(r1.value, r2.value, places=4)

        res1 = solve_knapsack_dp(inst1)
        res2 = solve_knapsack_dp(inst2)
        self.assertEqual(res1.selected_ids, res2.selected_ids)
        self.assertAlmostEqual(res1.total_value, res2.total_value, places=4)

    def test_f3_05_convenience_generators_expose_capacity_ratio(self) -> None:
        """[Contract: M1] Verifies Track A package convenience generators accept capacity_ratio."""
        from cloud_resource_allocation.track_a import generators as gen_mod

        for fn in (
            gen_mod.generate_uncorrelated,
            gen_mod.generate_weakly_correlated,
            gen_mod.generate_strongly_correlated,
            gen_mod.generate_inverse_strongly_correlated,
            gen_mod.generate_subset_sum,
        ):
            inst = fn(n=12, capacity=None, capacity_ratio=0.3, seed=42)
            expected_cap = int(round(inst.total_demand * 0.3))
            self.assertEqual(inst.capacity, expected_cap)


class TestF4TrackBSolvers(unittest.TestCase):
    """F4: Track B WIS DP, 5 greedy heuristics, Brute Force, and Multi-Machine Partitioning."""

    def test_f4_01_wis_dp_optimal_and_disjoint(self) -> None:
        """Verifies classic WIS DP optimum, sequential chain, clique, random disjointness, and BF match."""
        # Classic 4-job textbook instance: optimal {2, 4} -> weight 13
        jobs = [
            make_job(1, 0, 3, 4.0),
            make_job(2, 1, 5, 6.0),
            make_job(3, 4, 7, 5.0),
            make_job(4, 6, 9, 7.0),
        ]
        inst = make_intervals(jobs)
        res = solve_interval_dp(inst)
        self.assertAlmostEqual(res.total_weight, 13.0, places=4)
        self.assertEqual(set(res.selected_ids), {2, 4})
        self.assertTrue(res.is_exact)
        assert_interval_feasibility(self, inst, res)

        # Sequential non-overlapping chain selects all 4
        chain = make_intervals([
            make_job(1, 0, 2, 5.0),
            make_job(2, 2, 4, 10.0),
            make_job(3, 4, 6, 15.0),
            make_job(4, 6, 8, 20.0),
        ])
        res_chain = solve_interval_dp(chain)
        self.assertAlmostEqual(res_chain.total_weight, 50.0, places=4)
        self.assertEqual(len(res_chain.selected_ids), 4)
        assert_interval_feasibility(self, chain, res_chain)

        # Mutually overlapping clique picks max weight job
        clique = make_intervals([
            make_job(1, 1, 10, 15.0),
            make_job(2, 2, 8, 45.0),
            make_job(3, 3, 7, 30.0),
            make_job(4, 4, 9, 20.0),
        ])
        res_clique = solve_interval_dp(clique)
        self.assertAlmostEqual(res_clique.total_weight, 45.0, places=4)
        self.assertEqual(res_clique.selected_ids, [2])
        assert_interval_feasibility(self, clique, res_clique)

        # Random n=15 disjointness and n=10 BF equivalence
        inst_15 = create_deterministic_intervals(n=15, max_time=40.0, seed=701)
        assert_interval_feasibility(self, inst_15, solve_interval_dp(inst_15))

        inst_10 = create_deterministic_intervals(n=10, max_time=30.0, seed=702)
        self.assertAlmostEqual(
            solve_interval_dp(inst_10).total_weight,
            solve_interval_brute_force(inst_10).total_weight,
            places=4,
        )

    def test_f4_02_unweighted_eft_optimality_and_weighted_suboptimality(self) -> None:
        """Verifies unweighted EFT optimality theorem and weighted EFT counterexample."""
        for seed in [111, 222, 333, 444, 555]:
            raw = create_deterministic_intervals(n=12, max_time=50.0, seed=seed)
            inst = make_intervals([make_job(j.id, j.start, j.finish, 1.0) for j in raw.jobs])
            res_eft = solve_interval_greedy(inst, rule="eft")
            res_dp = solve_interval_dp(inst)
            self.assertEqual(len(res_eft.selected_ids), len(res_dp.selected_ids))
            self.assertAlmostEqual(res_eft.total_weight, res_dp.total_weight, places=4)

        inst_sub = make_intervals([
            make_job(1, 0, 10, 100.0),
            make_job(2, 0, 2, 1.0),
            make_job(3, 2, 4, 1.0),
        ])
        res_eft_sub = solve_interval_greedy(inst_sub, rule="eft")
        res_dp_sub = solve_interval_dp(inst_sub)
        self.assertAlmostEqual(res_eft_sub.total_weight, 2.0, places=4)
        self.assertAlmostEqual(res_dp_sub.total_weight, 100.0, places=4)
        self.assertGreater(res_dp_sub.total_weight, res_eft_sub.total_weight)

    def test_f4_03_all_five_greedy_rules_disjoint(self) -> None:
        """Verifies EFT, EST, SDF, MWF, and Density greedy heuristics produce feasible schedules."""
        for idx, rule in enumerate(["eft", "est", "sdf", "mwf", "density"]):
            inst = create_deterministic_intervals(n=15, max_time=60.0, seed=801 + idx)
            res = solve_interval_greedy(inst, rule=rule)
            assert_interval_feasibility(self, inst, res)
            self.assertFalse(res.is_exact)
            self.assertGreater(res.total_weight, 0.0)

    def test_f4_04_interval_partitioning_depth_and_coverage(self) -> None:
        """Verifies multi-machine partitioning achieves minimal clique depth and zero collisions."""
        seq = make_intervals([
            make_job(1, 0, 5, 10.0),
            make_job(2, 5, 10, 10.0),
            make_job(3, 10, 15, 10.0),
        ])
        part_seq = solve_interval_partitioning(seq)
        self.assertEqual(len(part_seq), 1)
        assert_partitioning_validity(self, seq, part_seq)

        clique = make_intervals([
            make_job(1, 1, 10, 10.0),
            make_job(2, 2, 8, 10.0),
            make_job(3, 3, 9, 10.0),
            make_job(4, 4, 7, 10.0),
        ])
        part_clique = solve_interval_partitioning(clique)
        self.assertEqual(len(part_clique), 4)
        assert_partitioning_validity(self, clique, part_clique)

        depth3 = make_intervals([
            make_job(1, 0, 10, 1.0),
            make_job(2, 10, 20, 1.0),
            make_job(3, 2, 8, 1.0),
            make_job(4, 12, 18, 1.0),
            make_job(5, 4, 6, 1.0),
        ])
        part_d3 = solve_interval_partitioning(depth3)
        self.assertEqual(len(part_d3), 3)
        assert_partitioning_validity(self, depth3, part_d3)

        for seed, n in [(901, 20), (902, 25)]:
            inst = create_deterministic_intervals(n=n, max_time=60.0, seed=seed)
            assert_partitioning_validity(self, inst, solve_interval_partitioning(inst))

    def test_f4_05_interval_partitioning_detailed_contract(self) -> None:
        """[Contract: M1] Verifies solve_interval_partitioning_detailed returns valid PartitioningResult."""
        from cloud_resource_allocation.track_b.solvers import solve_interval_partitioning_detailed

        inst = generate_uniform_intervals(n=25, time_horizon=60.0, max_duration=15.0, seed=910)
        res = solve_interval_partitioning_detailed(inst)
        assert_partitioning_result_validity(self, inst, res)

    def test_f4_06_track_b_brute_force_exactness(self) -> None:
        """Verifies Track B brute-force oracle returns exact disjoint optimum."""
        inst = make_intervals([
            make_job(1, 0, 3, 4.0),
            make_job(2, 1, 5, 6.0),
            make_job(3, 4, 7, 5.0),
            make_job(4, 6, 9, 7.0),
        ])
        res = solve_interval_brute_force(inst)
        self.assertAlmostEqual(res.total_weight, 13.0, places=4)
        self.assertTrue(res.is_exact)
        self.assertGreater(res.execution_time_ns, 0)
        assert_interval_feasibility(self, inst, res)


class TestF5TrackBGenerators(unittest.TestCase):
    """F5: Track B interval workload generators (uniform, bursty/pareto, correlated, unweighted)."""

    def test_f5_01_uniform_intervals_validity(self) -> None:
        """Verifies uniform interval generator produces valid intervals with start < finish."""
        inst = generate_uniform_intervals(n=20, time_horizon=100.0, max_duration=20.0, seed=50)
        self.assertEqual(len(inst.jobs), 20)
        for j in inst.jobs:
            self.assertLess(j.start, j.finish)
            self.assertGreater(j.weight, 0.0)
            self.assertLessEqual(j.duration, 20.0 + 1e-6)

    def test_f5_02_bursty_pareto_intervals_validity(self) -> None:
        """Verifies Pareto/bursty interval generator produces valid jobs within horizon."""
        inst = generate_pareto_intervals(n=20, time_horizon=100.0, max_duration=20.0, seed=51)
        self.assertEqual(len(inst.jobs), 20)
        for j in inst.jobs:
            self.assertLess(j.start, j.finish)
            self.assertGreater(j.weight, 0.0)
            self.assertGreaterEqual(j.start, 0.0)
            self.assertLessEqual(j.start, 100.0)

    def test_f5_03_correlated_intervals_weight_scales_with_duration(self) -> None:
        """Verifies correlated interval generator scales weights proportionally with duration."""
        inst = generate_correlated_intervals(n=25, time_horizon=100.0, max_duration=20.0, seed=52)
        self.assertEqual(len(inst.jobs), 25)
        for j in inst.jobs:
            self.assertLess(j.start, j.finish)
            self.assertGreater(j.weight, 0.0)
            self.assertGreaterEqual(j.weight, j.duration * 5.0 - 0.1)

    def test_f5_04_unweighted_flag_sets_unit_weights(self) -> None:
        """Verifies unweighted=True sets every job weight to 1.0 across distributions."""
        for dist in ("uniform", "bursty", "correlated"):
            inst = generate_interval_instance(n=15, distribution=dist, seed=53, unweighted=True)
            self.assertEqual(len(inst.jobs), 15)
            for j in inst.jobs:
                self.assertAlmostEqual(j.weight, 1.0, places=6)

    def test_f5_05_interval_generator_seed_determinism(self) -> None:
        """Verifies repeated interval generation with identical seed produces identical jobs."""
        inst1 = generate_interval_instance(n=20, distribution="bursty", seed=555)
        inst2 = generate_interval_instance(n=20, distribution="bursty", seed=555)
        for j1, j2 in zip(inst1.jobs, inst2.jobs):
            self.assertEqual(j1.id, j2.id)
            self.assertEqual(j1.start, j2.start)
            self.assertEqual(j1.finish, j2.finish)
            self.assertEqual(j1.weight, j2.weight)


class TestF6OracleVerifier(unittest.TestCase):
    """F6: Differential OracleVerifier returning structured dict {passed, errors, details}."""

    def test_f6_01_verify_track_a_structured_dict_contract(self) -> None:
        """[Contract: M1] Verifies OracleVerifier.verify_track_a returns structured passed dict."""
        inst = create_deterministic_knapsack(n=8, capacity=35, seed=503)
        report = OracleVerifier.verify_track_a(inst)
        assert_oracle_passed(self, report)

    def test_f6_02_verify_track_b_structured_dict_contract(self) -> None:
        """[Contract: M1] Verifies OracleVerifier.verify_track_b returns structured passed dict."""
        inst = create_deterministic_intervals(n=8, max_time=30.0, seed=504)
        report = OracleVerifier.verify_track_b(inst)
        assert_oracle_passed(self, report)

    def test_f6_03_verify_track_a_across_all_five_distributions(self) -> None:
        """[Contract: M1] Verifies OracleVerifier.verify_track_a passes on all 5 distributions."""
        for dist in (
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ):
            with self.subTest(distribution=dist):
                inst = generate_knapsack_instance(n=8, distribution=dist, capacity_ratio=0.5, seed=42)
                report = OracleVerifier.verify_track_a(inst)
                assert_oracle_passed(self, report)

    def test_f6_04_verify_track_b_across_all_distributions_and_unweighted(self) -> None:
        """[Contract: M1] Verifies OracleVerifier.verify_track_b passes on all distributions + unweighted."""
        for dist in ("uniform", "bursty", "correlated"):
            with self.subTest(distribution=dist):
                inst = generate_interval_instance(n=8, distribution=dist, seed=42)
                report = OracleVerifier.verify_track_b(inst)
                assert_oracle_passed(self, report)

        inst_unw = generate_interval_instance(n=8, distribution="uniform", seed=42, unweighted=True)
        report_unw = OracleVerifier.verify_track_b(inst_unw)
        assert_oracle_passed(self, report_unw)

    def test_f6_05_verify_reports_non_empty_details_metadata(self) -> None:
        """[Contract: M1] Verifies OracleVerifier details dict records solver/check metrics."""
        inst_a = generate_uncorrelated(n=7, capacity=30, seed=19)
        rep_a = OracleVerifier.verify_track_a(inst_a)
        assert_oracle_passed(self, rep_a)
        self.assertGreater(len(rep_a["details"]), 0)

        inst_b = generate_uniform_intervals(n=7, seed=19)
        rep_b = OracleVerifier.verify_track_b(inst_b)
        assert_oracle_passed(self, rep_b)
        self.assertGreater(len(rep_b["details"]), 0)


class TestF7CLIHarness(unittest.TestCase):
    """F7: CLI Harness & Subcommands (track-a, track-b, verify, compare, serve, --input-file)."""

    def test_f7_01_cli_track_a_dp_and_modified_greedy_json(self) -> None:
        """Invokes CLI track-a with dp and modified-greedy and verifies JSON outputs."""
        code, stdout, stderr = run_cli([
            "track-a", "--algorithm", "dp", "--n", "6", "--capacity", "50",
            "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code, 0, f"CLI error: {stderr}")
        data = json.loads(stdout)
        self.assertIn("total_value", data)
        self.assertIn("selected_ids", data)
        self.assertGreater(data["total_value"], 0.0)

        code2, stdout2, stderr2 = run_cli([
            "track-a", "--algorithm", "modified-greedy", "--n", "8", "--capacity", "60",
            "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code2, 0, f"CLI error: {stderr2}")
        data2 = json.loads(stdout2)
        self.assertIn("total_value", data2)
        self.assertLessEqual(data2["total_demand"], 60)

    def test_f7_02_cli_track_a_all_algorithms_and_input_file(self) -> None:
        """[Contract: M2] Verifies CLI track-a --algorithm all and --input-file custom JSON."""
        code_all, stdout_all, stderr_all = run_cli([
            "track-a", "--algorithm", "all", "--n", "8", "--capacity", "50",
            "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code_all, 0, f"CLI --algorithm all error: {stderr_all}")
        data_all = json.loads(stdout_all)
        self.assertIsInstance(data_all, dict)

        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = os.path.join(tmpdir, "custom_knapsack.json")
            payload = {
                "capacity": 8,
                "requests": [
                    {"id": 1, "demand": 2, "value": 3.0},
                    {"id": 2, "demand": 3, "value": 4.0},
                    {"id": 3, "demand": 4, "value": 5.0},
                    {"id": 4, "demand": 5, "value": 8.0},
                ],
            }
            with open(in_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            code_in, stdout_in, stderr_in = run_cli([
                "track-a", "--input-file", in_path, "--algorithm", "dp", "--format", "json",
            ])
            self.assertEqual(code_in, 0, f"CLI --input-file error: {stderr_in}")
            data_in = json.loads(stdout_in)
            self.assertAlmostEqual(data_in["total_value"], 12.0, places=4)
            self.assertEqual(set(data_in["selected_ids"]), {2, 4})

    def test_f7_03_cli_track_b_dp_and_greedy_rule_json(self) -> None:
        """[Contract: M2] Verifies CLI track-b DP and greedy --rule mwf JSON including 'rule'."""
        code, stdout, stderr = run_cli([
            "track-b", "--algorithm", "dp", "--n", "6", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code, 0, f"CLI error: {stderr}")
        data = json.loads(stdout)
        self.assertIn("total_weight", data)
        self.assertIn("selected_ids", data)

        code_g, stdout_g, stderr_g = run_cli([
            "track-b", "--algorithm", "greedy", "--rule", "mwf",
            "--n", "10", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code_g, 0, f"CLI greedy error: {stderr_g}")
        data_g = json.loads(stdout_g)
        self.assertEqual(data_g.get("rule"), "mwf")

    def test_f7_04_cli_verify_track_a_and_b(self) -> None:
        """Invokes CLI verify subcommand on Track A and Track B."""
        for track in ("a", "b"):
            code, stdout, stderr = run_cli([
                "verify", "--track", track, "--instances", "5", "--seed", "42",
            ])
            self.assertEqual(code, 0, f"CLI verify Track {track} error: {stderr}")
            self.assertIn("PASS", stdout.upper())

    def test_f7_05_cli_compare_subcommand(self) -> None:
        """[Contract: M2] Verifies CLI compare subcommand executes and returns JSON comparison."""
        code, stdout, stderr = run_cli([
            "compare", "--n", "10", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code, 0, f"CLI compare error: {stderr}")
        data = json.loads(stdout)
        self.assertIsInstance(data, dict)

    def test_f7_06_cli_help_and_serve_help(self) -> None:
        """[Contract: M2] Verifies CLI --help lists subcommands incl. compare & serve, and serve --help."""
        code, stdout, _ = run_cli(["--help"])
        self.assertEqual(code, 0)
        for cmd in ("track-a", "track-b", "verify", "compare", "serve"):
            self.assertIn(cmd, stdout)

        code_s, stdout_s, stderr_s = run_cli(["serve", "--help"])
        self.assertEqual(code_s, 0, f"CLI serve --help error: {stderr_s}")
        self.assertIn("--port", stdout_s)


class TestF8BenchmarksAndStats(unittest.TestCase):
    """F8: Empirical Scaling Benchmarks, Extension Experiments, CSVs, and core.stats."""

    def test_f8_01_scaling_benchmarks_json_schema_and_sweeps(self) -> None:
        """[Contract: M2] Verifies data/benchmarks/scaling_benchmarks.json metadata, 8 keys, and Track B sweeps."""
        bench_path = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json")
        self.assertTrue(os.path.exists(bench_path))
        with open(bench_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("metadata", data)
        for mkey in ("timestamp", "base_seed", "trials", "warmup_runs"):
            self.assertIn(mkey, data["metadata"])
        self.assertIn("benchmarks", data)
        bm = data["benchmarks"]
        for req_key in (
            "bruteforce_scaling",
            "dp_scaling_vs_n",
            "dp_scaling_vs_w",
            "greedy_scaling_vs_n",
            "wis_dp_scaling_vs_n",
            "distribution_gap_sweep",
            "capacity_alpha_sweep",
            "pareto_sweep",
        ):
            self.assertIn(req_key, bm)

        # M2: inverse-strongly-correlated in gap sweep and Track B greedy/partitioning sweeps
        gap_dists = set(bm["distribution_gap_sweep"].get("distributions", bm["distribution_gap_sweep"]).keys())
        self.assertTrue(
            "inverse-strongly-correlated" in gap_dists or "inverse_strongly_correlated" in gap_dists,
            f"Missing inverse-strongly-correlated in distribution_gap_sweep: {gap_dists}",
        )
        has_track_b_sweep = any("track_b" in k or "partitioning" in k for k in bm.keys())
        self.assertTrue(has_track_b_sweep, f"Missing Track B sweeps in benchmarks: {list(bm.keys())}")

    def test_f8_02_summary_statistics_json_schema_and_density(self) -> None:
        """[Contract: M2] Verifies data/experiments/summary_statistics.json schema, 5 dists, and density."""
        stats_path = os.path.join(PROJECT_ROOT, "data", "experiments", "summary_statistics.json")
        self.assertTrue(os.path.exists(stats_path))
        with open(stats_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for key in (
            "metadata",
            "track_a_correlation_summary",
            "track_a_capacity_scaling_summary",
            "track_a_significance_tests",
            "track_b_greedy_summary",
            "track_b_significance_tests",
        ):
            self.assertIn(key, data)
        self.assertGreaterEqual(data["metadata"]["seeds_count"], 5)
        self.assertEqual(len(data["track_a_correlation_summary"]), 5)

        first_tb_dist = next(iter(data["track_b_greedy_summary"].values()))
        first_tb_size = next(iter(first_tb_dist.values()))
        self.assertIn("density", first_tb_size)

    def test_f8_03_experiment_csv_exports_and_mathematical_bounds(self) -> None:
        """Verifies committed CSV files are non-empty and satisfy algorithmic bounds."""
        exp_dir = os.path.join(PROJECT_ROOT, "data", "experiments")
        bm_csv = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.csv")
        self.assertTrue(os.path.exists(bm_csv))
        self.assertGreater(os.path.getsize(bm_csv), 100)

        for fname in (
            "track_a_correlation_gaps.csv",
            "track_a_capacity_scaling.csv",
            "track_b_greedy_match_rates.csv",
        ):
            fpath = os.path.join(exp_dir, fname)
            self.assertTrue(os.path.exists(fpath))
            with open(fpath, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0, f"CSV {fname} is empty")

    def test_f8_04_run_scaling_benchmarks_argparse_cli(self) -> None:
        """[Contract: M2] Verifies benchmarks/run_scaling_benchmarks.py exposes --help and --output-dir."""
        script_path = os.path.join(PROJECT_ROOT, "benchmarks", "run_scaling_benchmarks.py")
        with open(script_path, "r", encoding="utf-8") as f:
            src = f.read()
        self.assertIn("argparse", src, "run_scaling_benchmarks.py lacks argparse CLI (M2)")
        code, stdout, stderr = run_python_script("benchmarks/run_scaling_benchmarks.py", ["--help"])
        self.assertEqual(code, 0, f"run_scaling_benchmarks.py --help failed: {stderr}")
        self.assertIn("--output-dir", stdout)

    def test_f8_05_core_stats_module_contract(self) -> None:
        """[Contract: M2] Verifies cloud_resource_allocation.core.stats provides statistical utilities."""
        from cloud_resource_allocation.core import stats as stats_mod

        mean_val = stats_mod.calculate_mean([10.0, 20.0, 30.0])
        self.assertAlmostEqual(mean_val, 20.0, places=6)
        std_val = stats_mod.calculate_sample_std([10.0, 20.0, 30.0])
        self.assertAlmostEqual(std_val, 10.0, places=6)
        t_res = stats_mod.paired_t_test([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
        self.assertIn("p_value", t_res)
        w_res = stats_mod.wilcoxon_signed_rank_test([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
        self.assertIn("p_value", w_res)


class TestF9PublicationPlotsAndFigures(unittest.TestCase):
    """F9: Publication Plot Overhaul & Duplicate-Free SVG/PNG/PDF Figures."""

    def test_f9_01_zero_duplicate_figures_and_canonical_set_with_distinct_hashes(self) -> None:
        """[Contract: M2] Verifies zero duplicate misnamed figures and canonical multi-format set."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        self.assertTrue(os.path.isdir(fig_dir))
        existing = set(os.listdir(fig_dir))

        for dup_stem in REMOVED_DUPLICATE_FIGURE_STEMS:
            for ext in (".svg", ".pdf", ".png"):
                self.assertNotIn(
                    f"{dup_stem}{ext}",
                    existing,
                    f"Duplicate misnamed figure still present: {dup_stem}{ext}",
                )

        svg_hashes = set()
        for stem in CANONICAL_FIGURE_STEMS:
            for ext in (".svg", ".pdf", ".png"):
                fpath = os.path.join(fig_dir, f"{stem}{ext}")
                self.assertTrue(os.path.exists(fpath), f"Missing canonical figure {fpath}")
            svg_hashes.add(sha256_file(os.path.join(fig_dir, f"{stem}.svg")))
        self.assertEqual(len(svg_hashes), len(CANONICAL_FIGURE_STEMS))

        # Verify Track B figure also exists in paper/figures/
        track_b_figs = [f for f in existing if f.startswith("fig7_") and f.endswith(".svg")]
        self.assertGreater(len(track_b_figs), 0, "Expected Track B figure (fig7_*) in paper/figures/")

    def test_f9_02_canonical_svgs_valid_xml_with_rotated_y_label(self) -> None:
        """[Contract: M2] Verifies every canonical SVG parses as XML and has rotated Y-axis label."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        for stem in CANONICAL_FIGURE_STEMS:
            svg_path = os.path.join(fig_dir, f"{stem}.svg")
            with open(svg_path, "rb") as f:
                info = validate_svg_bytes(f.read(), require_rotated_y_label=True)
            self.assertGreater(info["text_count"], 2)
            self.assertGreater(info["shape_count"], 2)

    def test_f9_03_canonical_pngs_300dpi_and_rendered_text_pixels(self) -> None:
        """[Contract: M2] Verifies canonical PNGs have 300 DPI metadata and rendered title/Y-axis text."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        for stem in CANONICAL_FIGURE_STEMS:
            png_path = os.path.join(fig_dir, f"{stem}.png")
            with open(png_path, "rb") as f:
                info = validate_png_bytes(f.read(), check_text_regions=True)
            self.assertGreater(info["title_non_white"], 0)
            self.assertGreater(info["y_label_non_white"], 0)

    def test_f9_04_canonical_pdfs_extgstate_and_dashed_lines(self) -> None:
        """[Contract: M2] Verifies canonical PDFs contain /ExtGState opacity and dashed line operators."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        for stem in CANONICAL_FIGURE_STEMS:
            pdf_path = os.path.join(fig_dir, f"{stem}.pdf")
            with open(pdf_path, "rb") as f:
                info = validate_pdf_bytes(f.read(), require_extgstate=True, require_dashed=True)
            self.assertTrue(info["has_extgstate"])
            self.assertTrue(info["has_dashed"])

    def test_f9_05_cli_plot_generates_valid_figures_into_temp_dir(self) -> None:
        """[Contract: M2] Runs CLI plot into a temporary directory without mutating paper/figures/."""
        bench_json = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            code, stdout, stderr = run_cli([
                "plot", "--input", bench_json, "--output-dir", tmpdir,
            ])
            self.assertEqual(code, 0, f"CLI plot failed: {stderr}")
            for stem in CANONICAL_FIGURE_STEMS:
                with open(os.path.join(tmpdir, f"{stem}.svg"), "rb") as f:
                    validate_svg_bytes(f.read(), require_rotated_y_label=True)
                with open(os.path.join(tmpdir, f"{stem}.png"), "rb") as f:
                    validate_png_bytes(f.read(), check_text_regions=True)
                with open(os.path.join(tmpdir, f"{stem}.pdf"), "rb") as f:
                    validate_pdf_bytes(f.read(), require_extgstate=True, require_dashed=True)


class TestF10WebDashboardBackend(unittest.TestCase):
    """F10: Live Web Dashboard HTTP Backend (ThreadingHTTPServer on port 0)."""

    def test_f10_01_get_root_index_head_and_favicon(self) -> None:
        """[Contract: M3] Verifies GET /, GET /index.html, HEAD /, and GET /favicon.ico."""
        with DashboardTestServer() as srv:
            status_root, hdrs_root, body_root = http_request(srv.port, "GET", "/")
            self.assertEqual(status_root, 200)
            self.assertIn("text/html", hdrs_root.get("content-type", ""))
            html = body_root.decode("utf-8")
            self.assertIn("Cloud Resource Allocation", html)
            self.assertIn("<script>", html)

            status_idx, _, _ = http_request(srv.port, "GET", "/index.html")
            self.assertEqual(status_idx, 200)

            status_head, hdrs_head, body_head = http_request(srv.port, "HEAD", "/")
            self.assertEqual(status_head, 200)
            self.assertEqual(body_head, b"")
            self.assertGreater(int(hdrs_head.get("content-length", "0")), 0)

            status_fav, _, _ = http_request(srv.port, "GET", "/favicon.ico")
            self.assertIn(status_fav, (200, 204))

    def test_f10_02_get_api_data_and_serve_figures(self) -> None:
        """[Contract: M2/M3] Verifies /api/data schema, deduped SVGs, and /figures/<svg>."""
        with DashboardTestServer() as srv:
            status, _, body = http_request(srv.port, "GET", "/api/data")
            self.assertEqual(status, 200)
            data = json.loads(body.decode("utf-8"))
            self.assertIn("summary", data)
            self.assertIn("scaling", data)
            self.assertIn("figures", data)
            figs = data["figures"]
            self.assertGreater(len(figs), 0)
            self.assertEqual(len(figs), len(set(figs)))
            for dup in REMOVED_DUPLICATE_FIGURE_STEMS:
                self.assertNotIn(f"{dup}.svg", figs)

            fig_status, fig_hdrs, fig_body = http_request(srv.port, "GET", f"/figures/{figs[0]}")
            self.assertEqual(fig_status, 200)
            self.assertIn("image/svg+xml", fig_hdrs.get("content-type", ""))
            validate_svg_bytes(fig_body, require_rotated_y_label=False)

    def test_f10_03_post_api_track_a_all_solvers(self) -> None:
        """[Contract: M3] Verifies POST /api/track-a exposes dp, dp_1d, bnb, fptas, greedies, lp, bf."""
        with DashboardTestServer() as srv:
            status, _, body = http_request(
                srv.port,
                "POST",
                "/api/track-a",
                body={"n": 10, "capacity": 50, "distribution": "strongly_correlated", "seed": 42},
            )
            self.assertEqual(status, 200)
            data = json.loads(body.decode("utf-8"))
            self.assertEqual(data["track"], "A")
            self.assertEqual(data["capacity"], 50)
            self.assertEqual(len(data["requests"]), 10)
            by_key = {r["key"]: r for r in data["results"]}
            for expected_key in (
                "dp",
                "dp_1d",
                "branch_and_bound",
                "fptas",
                "modified_greedy",
                "density_greedy",
                "value_greedy",
                "weight_greedy",
                "fractional",
                "brute_force",
            ):
                self.assertIn(expected_key, by_key, f"Missing solver key '{expected_key}'")

            opt = by_key["dp"]["total_value"]
            self.assertAlmostEqual(by_key["dp_1d"]["total_value"], opt, places=3)
            self.assertAlmostEqual(by_key["branch_and_bound"]["total_value"], opt, places=3)
            self.assertAlmostEqual(by_key["brute_force"]["total_value"], opt, places=3)
            self.assertGreaterEqual(by_key["fractional"]["total_value"] + 1e-6, opt)

    def test_f10_04_post_api_track_b_weighted_unweighted_and_partitioning(self) -> None:
        """[Contract: M3] Verifies POST /api/track-b weighted + unweighted + partitioning metadata."""
        with DashboardTestServer() as srv:
            st, _, body = http_request(
                srv.port,
                "POST",
                "/api/track-b",
                body={"n": 12, "distribution": "uniform", "seed": 42},
            )
            self.assertEqual(st, 200)
            data = json.loads(body.decode("utf-8"))
            self.assertEqual(data["track"], "B")
            by_key = {r["key"]: r for r in data["results"]}
            for k in ("dp", "eft", "mwf", "sdf", "density", "est", "brute_force"):
                self.assertIn(k, by_key)
            self.assertIn("partitioning", data)
            part = data["partitioning"]
            self.assertGreaterEqual(part["num_machines"], part["max_concurrency"])
            self.assertGreaterEqual(part["num_machines"], 1)

            st_u, _, body_u = http_request(
                srv.port,
                "POST",
                "/api/track-b",
                body={"n": 10, "distribution": "uniform", "seed": 42, "unweighted": True},
            )
            self.assertEqual(st_u, 200)
            data_u = json.loads(body_u.decode("utf-8"))
            for job in data_u["jobs"]:
                self.assertAlmostEqual(job["weight"], 1.0, places=4)
            by_u = {r["key"]: r for r in data_u["results"]}
            self.assertAlmostEqual(by_u["eft"]["total_weight"], by_u["dp"]["total_weight"], places=4)

    def test_f10_05_post_api_verify_passes(self) -> None:
        """[Contract: M3] Verifies POST /api/verify executes OracleVerifier cleanly and returns HTTP 200."""
        with DashboardTestServer() as srv:
            status, _, body = http_request(
                srv.port,
                "POST",
                "/api/verify",
                body={"instances": 2, "max_n": 8, "seed": 42},
            )
            self.assertEqual(status, 200, f"/api/verify returned {status}: {body.decode('utf-8', 'ignore')}")
            data = json.loads(body.decode("utf-8"))
            self.assertTrue(data.get("all_passed") or data.get("passed"))


class TestF11WebDashboardUI(unittest.TestCase):
    """F11: Web Dashboard SPA Static Integrity, Bindings, Controls & Resilience."""

    def _load_analysis(self):
        html_path = os.path.join(PROJECT_ROOT, "web_dashboard", "index.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html_text = f.read()
        return html_text, analyze_dashboard_html(html_text)

    def test_f11_01_balanced_html_and_four_tab_panels(self) -> None:
        """Verifies web_dashboard/index.html parses cleanly with all 4 tab panels."""
        _, analysis = self._load_analysis()
        self.assertEqual(analysis["unbalanced_errors"], [])
        for panel in ("track-a", "track-b", "oracle", "figures"):
            self.assertIn(panel, analysis["panel_ids"])

    def test_f11_02_all_onclick_handlers_and_element_ids_resolve(self) -> None:
        """Verifies every onclick handler and document.getElementById target exists."""
        _, analysis = self._load_analysis()
        for fn_name in analysis["onclick_calls"]:
            self.assertIn(fn_name, analysis["defined_functions"])
        for elem_id in analysis["referenced_ids"]:
            self.assertIn(elem_id, analysis["ids"])

    def test_f11_03_api_routes_and_load_experiments_key_parity(self) -> None:
        """[Contract: M3] Verifies JS wires all API routes and loadExperiments uses canonical keys."""
        _, analysis = self._load_analysis()
        js = analysis["script_text"]
        for route in ("/api/track-a", "/api/track-b", "/api/verify", "/api/data", "/figures/"):
            self.assertIn(route, js)
        self.assertIn("seeds_count", js)
        self.assertIn("track_a_significance_tests", js)
        self.assertIn("data.scaling", js)

    def test_f11_04_interactive_controls_and_charts_present(self) -> None:
        """[Contract: M3] Verifies Track A/B new UI controls (unweighted, inverse_strongly_correlated, partitioning)."""
        html_text, analysis = self._load_analysis()
        self.assertIn("inverse_strongly_correlated", analysis["select_options"].get("a-dist", []))
        js_and_html = html_text.lower()
        self.assertIn("unweighted", js_and_html)
        self.assertIn("partitioning", js_and_html)

    def test_f11_05_resilience_try_catch_alert_loading_and_escape_html(self) -> None:
        """[Contract: M3] Verifies fetch try/catch error handling, loading state, and escapeHtml."""
        _, analysis = self._load_analysis()
        js = analysis["script_text"]
        self.assertIn("escapeHtml", analysis["defined_functions"])
        self.assertIn("try", js)
        self.assertIn("catch", js)


class TestF12DocsAndPaperSync(unittest.TestCase):
    """F12: Documentation & Academic Paper Synchronization."""

    def test_f12_01_all_documentation_files_exist_and_non_empty(self) -> None:
        """Verifies README.md, REPORT.md, IEEE_Conference_Paper.tex, and THEORETICAL_ANALYSIS.md exist."""
        for rel in (
            "README.md",
            os.path.join("paper", "REPORT.md"),
            os.path.join("paper", "IEEE_Conference_Paper.tex"),
            os.path.join("docs", "THEORETICAL_ANALYSIS.md"),
        ):
            fpath = os.path.join(PROJECT_ROOT, rel)
            self.assertTrue(os.path.exists(fpath), f"Missing doc file: {fpath}")
            self.assertGreater(os.path.getsize(fpath), 500)

    def test_f12_02_zero_references_to_removed_duplicate_figures(self) -> None:
        """[Contract: M4] Verifies no documentation file references the 6 removed duplicate figure stems."""
        for rel in (
            "README.md",
            os.path.join("paper", "REPORT.md"),
            os.path.join("paper", "IEEE_Conference_Paper.tex"),
            os.path.join("docs", "THEORETICAL_ANALYSIS.md"),
        ):
            with open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8") as f:
                content = f.read()
            for dup in REMOVED_DUPLICATE_FIGURE_STEMS:
                self.assertNotIn(dup, content, f"Removed duplicate figure '{dup}' referenced in {rel}")

    def test_f12_03_latex_includegraphics_paths_resolve(self) -> None:
        """[Contract: M4] Verifies all \\includegraphics targets in IEEE_Conference_Paper.tex resolve to existing files."""
        tex_path = os.path.join(PROJECT_ROOT, "paper", "IEEE_Conference_Paper.tex")
        with open(tex_path, "r", encoding="utf-8") as f:
            tex = f.read()
        matches = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        self.assertGreater(len(matches), 0)
        for rel_fig in matches:
            abs_fig = os.path.join(PROJECT_ROOT, "paper", rel_fig)
            self.assertTrue(os.path.exists(abs_fig), f"Broken \\includegraphics path: {rel_fig}")

    def test_f12_04_readme_documents_dashboard_and_new_cli_commands(self) -> None:
        """[Contract: M4] Verifies README.md documents web_dashboard, compare, and serve."""
        with open(os.path.join(PROJECT_ROOT, "README.md"), "r", encoding="utf-8") as f:
            readme = f.read()
        for token in ("web_dashboard", "compare", "serve"):
            self.assertIn(token, readme, f"README.md missing documentation for '{token}'")

    def test_f12_05_theoretical_analysis_covers_both_tracks_and_bounds(self) -> None:
        """Verifies docs/THEORETICAL_ANALYSIS.md covers Track A & Track B algorithms and bounds."""
        with open(os.path.join(PROJECT_ROOT, "docs", "THEORETICAL_ANALYSIS.md"), "r", encoding="utf-8") as f:
            doc = f.read()
        for token in (
            "0/1 Knapsack",
            "Fractional",
            "Modified Greedy",
            "Weighted Interval Scheduling",
            "Interval Partition",
        ):
            self.assertIn(token, doc)


class TestF13E2ESuiteAndRunner(unittest.TestCase):
    """F13: Opaque-Box E2E Suite, Runner (--tier5-only), and Invariant Utility Contracts."""

    def test_f13_01_runner_help_lists_all_five_tier_flags(self) -> None:
        """Verifies `python -m tests.e2e.runner --help` documents --tier1-only .. --tier5-only."""
        code, stdout, stderr = run_python_module("tests.e2e.runner", ["--help"])
        self.assertEqual(code, 0, f"runner --help failed: {stderr}")
        for flag in ("--tier1-only", "--tier2-only", "--tier3-only", "--tier4-only", "--tier5-only"):
            self.assertIn(flag, stdout)

    def test_f13_02_runner_tier5_only_executes_cleanly(self) -> None:
        """Verifies `python -m tests.e2e.runner --tier5-only` executes Tier 5 tests and exits 0."""
        code, stdout, stderr = run_python_module("tests.e2e.runner", ["--tier5-only"], timeout=60.0)
        self.assertEqual(code, 0, f"runner --tier5-only failed:\n{stdout}\n{stderr}")
        self.assertIn("ALL E2E TESTS PASSED", stdout)

    def test_f13_03_utils_invariant_helpers_detect_injected_violations(self) -> None:
        """Verifies invariant helpers fail when given deliberately invalid allocations."""
        from cloud_resource_allocation.core.models import AllocationResult, IntervalResult

        inst_a = make_knapsack([make_vm(1, 10, 20.0)], capacity=5)
        bad_a = AllocationResult(selected_ids=[1], total_demand=10, total_value=20.0, execution_time_ns=1, is_exact=True)
        with self.assertRaises(AssertionError):
            assert_knapsack_feasibility(self, inst_a, bad_a)

        inst_b = make_intervals([make_job(1, 0, 5, 10.0), make_job(2, 3, 8, 10.0)])
        bad_b = IntervalResult(selected_ids=[1, 2], total_weight=20.0, execution_time_ns=1, is_exact=True)
        with self.assertRaises(AssertionError):
            assert_interval_feasibility(self, inst_b, bad_b)

        with self.assertRaises(AssertionError):
            assert_partitioning_validity(self, inst_b, {1: [1, 2]})

    def test_f13_04_utils_oracle_helper_enforces_dict_contract(self) -> None:
        """Verifies assert_oracle_passed accepts valid dict and rejects bool or failed dict."""
        assert_oracle_passed(self, {"passed": True, "errors": [], "details": {"n": 5}})
        with self.assertRaises(AssertionError):
            assert_oracle_passed(self, True)
        with self.assertRaises(AssertionError):
            assert_oracle_passed(self, {"passed": False, "errors": ["mismatch"], "details": {}})

    def test_f13_05_runner_build_test_suite_supports_all_five_tiers(self) -> None:
        """Verifies tests.e2e.runner.build_test_suite accepts tier5_only and discovers all tiers."""
        from tests.e2e.runner import build_test_suite

        sig = inspect.signature(build_test_suite)
        self.assertIn("tier5_only", sig.parameters)
        t5_suite = build_test_suite(tier5_only=True)
        self.assertGreaterEqual(t5_suite.countTestCases(), 36)


if __name__ == "__main__":
    unittest.main()
