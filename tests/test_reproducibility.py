"""
Reproducibility Tests for Cloud Resource Allocation.
Verifies that all solvers, generators, and seed derivation mechanisms
produce 100% bitwise deterministic outputs when using identical seeds.
"""

import unittest
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
    generate_inverse_strongly_correlated,
)
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_modified_greedy,
    solve_knapsack_fractional,
    solve_knapsack_fptas,
    solve_knapsack_branch_and_bound,
    solve_knapsack_brute_force,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning,
    solve_interval_partitioning_detailed,
    solve_interval_brute_force,
)


class TestReproducibility(unittest.TestCase):
    """Test suite for deterministic reproducibility."""

    def test_seed_derivation_determinism(self) -> None:
        """derive_seed must produce identical values for identical inputs and unique values for distinct inputs."""
        seed1 = SeedManager.derive_seed(42, 1, "test_stage")
        seed2 = SeedManager.derive_seed(42, 1, "test_stage")
        self.assertEqual(seed1, seed2)

        seed3 = SeedManager.derive_seed(42, 2, "test_stage")
        self.assertNotEqual(seed1, seed3)

        seed4 = SeedManager.derive_seed(42, 1, "other_stage")
        self.assertNotEqual(seed1, seed4)

        # Range check: positive 31-bit integer
        self.assertGreaterEqual(seed1, 0)
        self.assertLessEqual(seed1, 0x7FFFFFFF)

    def test_track_a_generation_and_solver_reproducibility(self) -> None:
        """Track A instance generation and solver outputs must be identical across repeated runs."""
        for seed in [123, 456, 789]:
            inst_a = generate_knapsack_instance(n=20, distribution="weakly-correlated", seed=seed)
            inst_b = generate_knapsack_instance(n=20, distribution="weakly-correlated", seed=seed)

            # Assert identical instances
            self.assertEqual(inst_a.capacity, inst_b.capacity)
            self.assertEqual(len(inst_a.requests), len(inst_b.requests))
            for r_a, r_b in zip(inst_a.requests, inst_b.requests):
                self.assertEqual(r_a.id, r_b.id)
                self.assertEqual(r_a.demand, r_b.demand)
                self.assertEqual(r_a.value, r_b.value)

            # Assert identical DP results (2D and 1D)
            dp_a = solve_knapsack_dp(inst_a)
            dp_b = solve_knapsack_dp(inst_b)
            self.assertEqual(dp_a.selected_ids, dp_b.selected_ids)
            self.assertEqual(dp_a.total_demand, dp_b.total_demand)
            self.assertEqual(dp_a.total_value, dp_b.total_value)

            dp1_a = solve_knapsack_dp(inst_a, space_optimized=True)
            dp1_b = solve_knapsack_dp(inst_b, space_optimized=True)
            self.assertEqual(dp1_a.selected_ids, dp1_b.selected_ids)
            self.assertEqual(dp1_a.total_demand, dp1_b.total_demand)
            self.assertEqual(dp1_a.total_value, dp1_b.total_value)

            # Assert identical FPTAS & Branch-and-Bound results
            fptas_a = solve_knapsack_fptas(inst_a, epsilon=0.1)
            fptas_b = solve_knapsack_fptas(inst_b, epsilon=0.1)
            self.assertEqual(fptas_a.selected_ids, fptas_b.selected_ids)
            self.assertEqual(fptas_a.total_value, fptas_b.total_value)

            bnb_a = solve_knapsack_branch_and_bound(inst_a)
            bnb_b = solve_knapsack_branch_and_bound(inst_b)
            self.assertEqual(bnb_a.selected_ids, bnb_b.selected_ids)
            self.assertEqual(bnb_a.total_value, bnb_b.total_value)

            # Assert identical inverse-strongly-correlated generator
            inv_a = generate_inverse_strongly_correlated(n=15, seed=seed)
            inv_b = generate_inverse_strongly_correlated(n=15, seed=seed)
            self.assertEqual(inv_a, inv_b)

            # Assert identical Modified Greedy results
            mod_a = solve_knapsack_modified_greedy(inst_a)
            mod_b = solve_knapsack_modified_greedy(inst_b)
            self.assertEqual(mod_a.selected_ids, mod_b.selected_ids)
            self.assertEqual(mod_a.total_demand, mod_b.total_demand)
            self.assertEqual(mod_a.total_value, mod_b.total_value)

            # Assert identical Fractional results
            frac_a = solve_knapsack_fractional(inst_a)
            frac_b = solve_knapsack_fractional(inst_b)
            self.assertEqual(frac_a.selected_ids, frac_b.selected_ids)
            self.assertEqual(frac_a.total_value, frac_b.total_value)

    def test_track_b_generation_and_solver_reproducibility(self) -> None:
        """Track B instance generation and solver outputs must be identical across repeated runs."""
        for seed in [321, 654, 987]:
            inst_a = generate_interval_instance(n=20, distribution="bursty", seed=seed)
            inst_b = generate_interval_instance(n=20, distribution="bursty", seed=seed)

            # Assert identical instances
            self.assertEqual(len(inst_a.jobs), len(inst_b.jobs))
            for j_a, j_b in zip(inst_a.jobs, inst_b.jobs):
                self.assertEqual(j_a.id, j_b.id)
                self.assertEqual(j_a.start, j_b.start)
                self.assertEqual(j_a.finish, j_b.finish)
                self.assertEqual(j_a.weight, j_b.weight)

            # Assert identical DP results
            dp_a = solve_interval_dp(inst_a)
            dp_b = solve_interval_dp(inst_b)
            self.assertEqual(dp_a.selected_ids, dp_b.selected_ids)
            self.assertEqual(dp_a.total_weight, dp_b.total_weight)

            # Assert identical greedy results across all 5 rules
            for rule in ("eft", "est", "sdf", "mwf", "density"):
                g_a = solve_interval_greedy(inst_a, rule=rule)
                g_b = solve_interval_greedy(inst_b, rule=rule)
                self.assertEqual(g_a.selected_ids, g_b.selected_ids)
                self.assertEqual(g_a.total_weight, g_b.total_weight)

            # Assert identical Partitioning results (plain and detailed)
            part_a = solve_interval_partitioning(inst_a)
            part_b = solve_interval_partitioning(inst_b)
            self.assertEqual(part_a, part_b)

            det_a = solve_interval_partitioning_detailed(inst_a)
            det_b = solve_interval_partitioning_detailed(inst_b)
            self.assertEqual(det_a.machines, det_b.machines)
            self.assertEqual(det_a.num_machines, det_b.num_machines)
            self.assertEqual(det_a.utilization, det_b.utilization)


if __name__ == "__main__":
    unittest.main()
