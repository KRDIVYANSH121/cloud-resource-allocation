"""
Comprehensive Unit & Oracle Tests for Track A (Knapsack VM Allocation).
Covers base cases, validation, invariants, counterexamples, and brute-force oracle verification.
"""

import unittest
from cloud_resource_allocation.core.models import VMRequest, KnapsackInstance
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.core.oracle_verifier import OracleVerifier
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
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
    generate_uncorrelated,
    generate_weakly_correlated,
    generate_strongly_correlated,
    generate_inverse_strongly_correlated,
    generate_subset_sum,
)


class TestTrackASolvers(unittest.TestCase):
    """Test suite for Track A Knapsack solvers."""

    def test_validation_constraints(self) -> None:
        """VMRequest demand > 0, value > 0, KnapsackInstance capacity >= 0."""
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=0, value=10.0)
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=-5, value=10.0)
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=5, value=0.0)
        with self.assertRaises(ValueError):
            VMRequest(id=1, demand=5, value=-1.0)
        with self.assertRaises(ValueError):
            KnapsackInstance(requests=[], capacity=-10)

    def test_base_cases(self) -> None:
        """Empty request list, zero capacity, capacity too small for any item."""
        # Empty requests
        empty_inst = KnapsackInstance(requests=[], capacity=50)
        dp_res = solve_knapsack_dp(empty_inst)
        self.assertEqual(dp_res.selected_ids, [])
        self.assertEqual(dp_res.total_demand, 0)
        self.assertEqual(dp_res.total_value, 0.0)
        self.assertTrue(dp_res.is_exact)

        # Zero capacity
        items = [VMRequest(id=1, demand=10, value=20.0)]
        zero_cap = KnapsackInstance(requests=items, capacity=0)
        dp_zero = solve_knapsack_dp(zero_cap)
        self.assertEqual(dp_zero.selected_ids, [])
        self.assertEqual(dp_zero.total_demand, 0)
        self.assertEqual(dp_zero.total_value, 0.0)

        # Capacity too small for any item
        small_cap = KnapsackInstance(requests=[VMRequest(id=1, demand=10, value=25.0)], capacity=5)
        dp_small = solve_knapsack_dp(small_cap)
        self.assertEqual(dp_small.selected_ids, [])
        self.assertEqual(dp_small.total_value, 0.0)

    def test_single_item_fits_and_exceeds(self) -> None:
        """Single item either completely admitted or rejected."""
        req = VMRequest(id=1, demand=15, value=45.0)
        # Fits
        inst_fit = KnapsackInstance(requests=[req], capacity=20)
        res_fit = solve_knapsack_dp(inst_fit)
        self.assertEqual(res_fit.selected_ids, [1])
        self.assertEqual(res_fit.total_demand, 15)
        self.assertEqual(res_fit.total_value, 45.0)

        # Exceeds
        inst_exceed = KnapsackInstance(requests=[req], capacity=10)
        res_exceed = solve_knapsack_dp(inst_exceed)
        self.assertEqual(res_exceed.selected_ids, [])
        self.assertEqual(res_exceed.total_value, 0.0)

    def test_all_items_fit(self) -> None:
        """When capacity exceeds sum of demands, all items are admitted."""
        requests = [
            VMRequest(id=1, demand=10, value=20.0),
            VMRequest(id=2, demand=20, value=30.0),
            VMRequest(id=3, demand=30, value=50.0),
        ]
        inst = KnapsackInstance(requests=requests, capacity=100)
        res = solve_knapsack_dp(inst)
        self.assertEqual(set(res.selected_ids), {1, 2, 3})
        self.assertEqual(res.total_demand, 60)
        self.assertEqual(res.total_value, 100.0)

    def test_greedy_pathological_counterexample(self) -> None:
        """
        Verify the classic counterexample where pure density greedy achieves an arbitrarily
        bad approximation ratio, while Modified Greedy guarantees >= 50% of OPT.
        W = 100, Item 1: (w=1, v=2), Item 2: (w=100, v=100).
        """
        item1 = VMRequest(id=1, demand=1, value=2.0)    # density = 2.0
        item2 = VMRequest(id=2, demand=100, value=100.0) # density = 1.0
        inst = KnapsackInstance(requests=[item1, item2], capacity=100)

        dens_res = solve_knapsack_density_greedy(inst)
        opt_res = solve_knapsack_dp(inst)
        mod_res = solve_knapsack_modified_greedy(inst)

        # Pure density greedy chooses item 1 with value 2.0
        self.assertEqual(dens_res.selected_ids, [1])
        self.assertEqual(dens_res.total_value, 2.0)

        # OPT selects item 2 with value 100.0
        self.assertEqual(opt_res.selected_ids, [2])
        self.assertEqual(opt_res.total_value, 100.0)

        # Modified greedy takes max(V_dens, v_max) = max(2.0, 100.0) = 100.0
        self.assertEqual(mod_res.selected_ids, [2])
        self.assertEqual(mod_res.total_value, 100.0)
        self.assertGreaterEqual(mod_res.total_value, 0.5 * opt_res.total_value)

    def test_heuristic_variants(self) -> None:
        """Verify value-greedy and weight-greedy heuristics satisfy capacity."""
        requests = [
            VMRequest(id=1, demand=10, value=50.0),
            VMRequest(id=2, demand=40, value=100.0),
            VMRequest(id=3, demand=5, value=15.0),
        ]
        inst = KnapsackInstance(requests=requests, capacity=45)
        val_res = solve_knapsack_value_greedy(inst)
        wt_res = solve_knapsack_weight_greedy(inst)

        self.assertLessEqual(val_res.total_demand, 45)
        self.assertLessEqual(wt_res.total_demand, 45)

    def test_brute_force_size_limit(self) -> None:
        """Brute-force oracle must reject n > 20 with ValueError."""
        large_requests = [VMRequest(id=i, demand=5, value=10.0) for i in range(1, 22)]
        inst = KnapsackInstance(requests=large_requests, capacity=50)
        with self.assertRaises(ValueError):
            solve_knapsack_brute_force(inst)

    def test_1d_and_2d_dp_equivalence(self) -> None:
        """1D space-optimized DP must match 2D DP total value and satisfy feasibility."""
        for seed in [11, 22, 33, 44, 55]:
            inst = generate_knapsack_instance(n=15, distribution="uncorrelated", seed=seed)
            res_2d = solve_knapsack_dp(inst, space_optimized=False)
            res_1d = solve_knapsack_dp(inst, space_optimized=True)
            self.assertAlmostEqual(res_2d.total_value, res_1d.total_value, places=6)
            self.assertLessEqual(res_1d.total_demand, inst.capacity)
            id_map = {r.id: r for r in inst.requests}
            self.assertEqual(res_1d.total_demand, sum(id_map[rid].demand for rid in res_1d.selected_ids))
            self.assertAlmostEqual(res_1d.total_value, sum(id_map[rid].value for rid in res_1d.selected_ids), places=6)

        # Fast-path when capacity >= total_demand (huge capacity without O(W) allocation)
        reqs = [VMRequest(id=1, demand=10, value=20.0), VMRequest(id=2, demand=15, value=30.0)]
        huge_inst = KnapsackInstance(requests=reqs, capacity=10**9)
        res_2d_huge = solve_knapsack_dp(huge_inst, space_optimized=False)
        res_1d_huge = solve_knapsack_dp(huge_inst, space_optimized=True)
        self.assertEqual(res_2d_huge.selected_ids, [1, 2])
        self.assertEqual(res_1d_huge.selected_ids, [1, 2])
        self.assertEqual(res_1d_huge.total_demand, 25)
        self.assertEqual(res_1d_huge.total_value, 50.0)

    def test_1d_dp_mixed_scale_exactness(self) -> None:
        """1D Hirschberg DP must not drop strictly improving right-half items on mixed-scale values."""
        inst_mixed = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=5, value=1e13),
                VMRequest(id=2, demand=5, value=5.0),
                VMRequest(id=3, demand=100, value=1.0),
            ],
            capacity=10,
        )
        res_2d = solve_knapsack_dp(inst_mixed, space_optimized=False)
        res_1d = solve_knapsack_dp(inst_mixed, space_optimized=True)
        self.assertEqual(res_1d.selected_ids, [1, 2])
        self.assertEqual(res_1d.total_demand, 10)
        self.assertEqual(res_1d.total_value, res_2d.total_value)
        self.assertEqual(res_1d.total_value, 1e13 + 5.0)
        oracle_mixed = OracleVerifier.verify_track_a(inst_mixed)
        self.assertTrue(oracle_mixed["passed"], oracle_mixed["errors"])

        inst_tie_like = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=2, value=1e9),
                VMRequest(id=2, demand=2, value=1e9 + 0.0005),
            ],
            capacity=2,
        )
        res_1d_tie = solve_knapsack_dp(inst_tie_like, space_optimized=True)
        self.assertEqual(res_1d_tie.selected_ids, [2])
        self.assertEqual(res_1d_tie.total_value, 1e9 + 0.0005)
        oracle_tie = OracleVerifier.verify_track_a(inst_tie_like)
        self.assertTrue(oracle_tie["passed"], oracle_tie["errors"])

    def test_fractional_knapsack_solver(self) -> None:
        """Fractional LP solver admits partial items and upper-bounds 0/1 OPT."""
        reqs = [
            VMRequest(id=1, demand=10, value=60.0),
            VMRequest(id=2, demand=20, value=100.0),
            VMRequest(id=3, demand=30, value=120.0),
        ]
        inst = KnapsackInstance(requests=reqs, capacity=50)
        frac_res = solve_knapsack_fractional(inst)
        dp_res = solve_knapsack_dp(inst)

        self.assertTrue(frac_res.is_exact)
        self.assertAlmostEqual(frac_res.total_value, 240.0, places=6)
        self.assertEqual(frac_res.total_demand, 50)
        self.assertAlmostEqual(frac_res.fractional_allocations[3], 2.0 / 3.0, places=6)
        self.assertGreaterEqual(frac_res.total_value, dp_res.total_value - 1e-9)

    def test_fptas_approximation_and_validation(self) -> None:
        """FPTAS satisfies (1 - epsilon) * OPT guarantee and validates epsilon."""
        for bad_eps in (True, False, "0.1"):
            with self.assertRaises(TypeError):
                solve_knapsack_fptas(KnapsackInstance(requests=[], capacity=10), epsilon=bad_eps)  # type: ignore[arg-type]
        for bad_val in (0.0, 1.0, -0.2, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                solve_knapsack_fptas(KnapsackInstance(requests=[], capacity=10), epsilon=bad_val)

        # Infeasible high-value item must not corrupt K scaling
        reqs = [
            VMRequest(id=1, demand=1000, value=1e9),
            VMRequest(id=2, demand=10, value=60.0),
            VMRequest(id=3, demand=20, value=100.0),
        ]
        inst = KnapsackInstance(requests=reqs, capacity=20)
        fptas_res = solve_knapsack_fptas(inst, epsilon=0.1)
        self.assertFalse(fptas_res.is_exact)
        self.assertEqual(fptas_res.total_value, 100.0)
        self.assertLessEqual(fptas_res.total_demand, 20)

        for eps in (0.25, 0.1, 0.05):
            r_inst = generate_knapsack_instance(n=20, distribution="weakly-correlated", seed=77)
            opt = solve_knapsack_dp(r_inst)
            approx = solve_knapsack_fptas(r_inst, epsilon=eps)
            self.assertFalse(approx.is_exact)
            self.assertLessEqual(approx.total_demand, r_inst.capacity)
            self.assertGreaterEqual(approx.total_value, (1.0 - eps) * opt.total_value - 1e-9)

    def test_fptas_subnormal_values(self) -> None:
        """FPTAS must not divide by zero when subnormal v_max causes (eps * v_max) / m to underflow."""
        inst = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=2, value=1e-323),
                VMRequest(id=2, demand=2, value=1e-323),
                VMRequest(id=3, demand=2, value=1e-323),
            ],
            capacity=4,
        )
        res = solve_knapsack_fptas(inst, epsilon=0.1)
        self.assertFalse(res.is_exact)
        self.assertEqual(res.total_demand, 4)
        self.assertEqual(len(res.selected_ids), 2)
        self.assertEqual(res.total_value, 2e-323)

    def test_branch_and_bound_exact_and_huge_capacity(self) -> None:
        """Branch-and-Bound matches exact DP/BF and scales to huge capacities."""
        for dist in ("uncorrelated", "weakly-correlated", "strongly-correlated", "inverse-strongly-correlated", "subset-sum"):
            inst = generate_knapsack_instance(n=18, distribution=dist, seed=555)
            bnb_res = solve_knapsack_branch_and_bound(inst)
            dp_res = solve_knapsack_dp(inst)
            self.assertTrue(bnb_res.is_exact)
            self.assertAlmostEqual(bnb_res.total_value, dp_res.total_value, places=6)
            self.assertLessEqual(bnb_res.total_demand, inst.capacity)

        # Huge capacity W = 10^9 where DP table would OOM
        reqs = [
            VMRequest(id=i, demand=10**7 + i * 123456, value=float(100 + i * 17))
            for i in range(1, 25)
        ]
        huge_inst = KnapsackInstance(requests=reqs, capacity=10**9)
        bnb_huge = solve_knapsack_branch_and_bound(huge_inst)
        self.assertTrue(bnb_huge.is_exact)
        self.assertLessEqual(bnb_huge.total_demand, huge_inst.capacity)
        self.assertGreater(bnb_huge.total_value, 0.0)

    def test_oracle_equivalence_across_distributions(self) -> None:
        """
        Automated brute-force oracle verification on n <= 20 across >= 25 random instances
        spanning all 5 distributions including inverse-strongly-correlated.
        """
        distributions = [
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ]
        test_count = 0
        base_seed = 1001

        for dist in distributions:
            for idx in range(7):  # 7 * 5 = 35 instances (> 25 requirement)
                test_count += 1
                seed = SeedManager.derive_seed(base_seed, idx, f"test_{dist}")
                n = 4 + (idx % 12)  # n between 4 and 15
                inst = generate_knapsack_instance(
                    n=n,
                    distribution=dist,
                    capacity_ratio=0.4 + 0.05 * (idx % 6),
                    seed=seed,
                )
                res = OracleVerifier.verify_track_a(inst)
                self.assertTrue(res["passed"], f"{dist} idx={idx} failed: {res['errors']}")

        self.assertGreaterEqual(test_count, 25)

    def test_brute_force_tiny_and_near_equal_no_overwrite(self) -> None:
        """Brute-force tie-breaker must never overwrite a strictly higher-value subset."""
        inst_tiny = KnapsackInstance(
            requests=[VMRequest(id=2, demand=1, value=9e-10), VMRequest(id=1, demand=1, value=1e-10)],
            capacity=1,
        )
        bf_tiny = solve_knapsack_brute_force(inst_tiny)
        self.assertEqual(bf_tiny.selected_ids, [2])
        self.assertEqual(bf_tiny.total_value, 9e-10)

        inst_near = KnapsackInstance(
            requests=[VMRequest(id=1, demand=1, value=1.0), VMRequest(id=2, demand=1, value=1.0 + 5e-10)],
            capacity=1,
        )
        bf_near = solve_knapsack_brute_force(inst_near)
        self.assertEqual(bf_near.selected_ids, [2])
        self.assertEqual(bf_near.total_value, 1.0 + 5e-10)

        inst_two_vs_one = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=1, value=1e-10),
                VMRequest(id=2, demand=1, value=1e-10),
                VMRequest(id=3, demand=2, value=1.5e-10),
            ],
            capacity=2,
        )
        bf_two = solve_knapsack_brute_force(inst_two_vs_one)
        self.assertEqual(bf_two.selected_ids, [1, 2])
        self.assertEqual(bf_two.total_value, 2e-10)

        # Exact tie still prefers fewer items
        inst_exact_tie = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=1, value=1e-10),
                VMRequest(id=2, demand=1, value=1e-10),
                VMRequest(id=3, demand=2, value=2e-10),
            ],
            capacity=2,
        )
        bf_tie = solve_knapsack_brute_force(inst_exact_tie)
        self.assertEqual(bf_tie.selected_ids, [3])
        self.assertEqual(bf_tie.total_value, 2e-10)

    def test_mixed_scale_float64_absorption_all_solvers(self) -> None:
        """Exact solvers (2D DP, 1D DP, B&B, BF) and accumulators avoid mixed-scale float64 absorption."""
        cases = [
            (
                [
                    VMRequest(id=1, demand=2, value=0.00059),
                    VMRequest(id=2, demand=2, value=0.00059),
                    VMRequest(id=3, demand=3, value=0.00090),
                    VMRequest(id=4, demand=1, value=1e13),
                ],
                {1, 2, 4},
            ),
            (
                [
                    VMRequest(id=1, demand=1, value=1e13),
                    VMRequest(id=2, demand=2, value=0.00059),
                    VMRequest(id=3, demand=2, value=0.00059),
                    VMRequest(id=4, demand=3, value=0.00090),
                ],
                {1, 2, 3},
            ),
            (
                [
                    VMRequest(id=1, demand=2, value=0.59),
                    VMRequest(id=2, demand=2, value=0.59),
                    VMRequest(id=3, demand=3, value=0.90),
                    VMRequest(id=4, demand=1, value=1e16),
                ],
                {1, 2, 4},
            ),
            (
                [
                    VMRequest(id=1, demand=1, value=1e16),
                    VMRequest(id=2, demand=2, value=0.59),
                    VMRequest(id=3, demand=2, value=0.59),
                    VMRequest(id=4, demand=3, value=0.90),
                ],
                {1, 2, 3},
            ),
        ]
        for reqs, expected_ids in cases:
            inst = KnapsackInstance(requests=reqs, capacity=5)
            bf = solve_knapsack_brute_force(inst)
            dp2 = solve_knapsack_dp(inst, space_optimized=False)
            dp1 = solve_knapsack_dp(inst, space_optimized=True)
            bnb = solve_knapsack_branch_and_bound(inst)
            self.assertEqual(set(bf.selected_ids), expected_ids)
            self.assertEqual(set(dp2.selected_ids), expected_ids)
            self.assertEqual(set(dp1.selected_ids), expected_ids)
            self.assertEqual(set(bnb.selected_ids), expected_ids)
            ov = OracleVerifier.verify_track_a(inst, tolerance=1e-6)
            self.assertTrue(ov["passed"], ov["errors"])
            ov_exact = OracleVerifier.verify_track_a(inst, tolerance=0.0)
            self.assertTrue(ov_exact["passed"], ov_exact["errors"])


if __name__ == "__main__":
    unittest.main()
