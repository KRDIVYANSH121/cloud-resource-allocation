"""
Comprehensive Unit & Oracle Tests for Track B (Weighted Interval Scheduling).
Covers base cases, validation, pairwise non-overlap invariant, unweighted EFT optimality,
multi-machine partitioning depth, counterexamples, and brute-force oracle verification.
"""

import unittest
from cloud_resource_allocation.core.models import (
    JobInterval,
    IntervalInstance,
    PartitioningResult,
)
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.core.oracle_verifier import OracleVerifier
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning,
    solve_interval_partitioning_detailed,
    solve_interval_brute_force,
    _intervals_overlap,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance


class TestTrackBSolvers(unittest.TestCase):
    """Test suite for Track B Weighted Interval Scheduling solvers."""

    def test_validation_constraints(self) -> None:
        """JobInterval start < finish and weight > 0."""
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=10.0, finish=10.0, weight=5.0)
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=15.0, finish=10.0, weight=5.0)
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=5.0, finish=10.0, weight=0.0)
        with self.assertRaises(ValueError):
            JobInterval(id=1, start=5.0, finish=10.0, weight=-5.0)

    def test_base_cases(self) -> None:
        """Empty job list and single interval."""
        empty_inst = IntervalInstance(jobs=[])
        dp_res = solve_interval_dp(empty_inst)
        self.assertEqual(dp_res.selected_ids, [])
        self.assertEqual(dp_res.total_weight, 0.0)
        self.assertTrue(dp_res.is_exact)

        part_res = solve_interval_partitioning(empty_inst)
        self.assertEqual(part_res, {})

        single_job = JobInterval(id=1, start=1.0, finish=5.0, weight=25.0)
        single_inst = IntervalInstance(jobs=[single_job])
        res_single = solve_interval_dp(single_inst)
        self.assertEqual(res_single.selected_ids, [1])
        self.assertEqual(res_single.total_weight, 25.0)

    def test_pairwise_non_overlap_invariant(self) -> None:
        """All selected intervals must be pairwise non-overlapping."""
        for seed in [101, 202, 303]:
            inst = generate_interval_instance(n=25, distribution="uniform", seed=seed)
            for algo in ["dp", "eft", "est", "sdf", "mwf", "density"]:
                if algo == "dp":
                    res = solve_interval_dp(inst)
                else:
                    res = solve_interval_greedy(inst, rule=algo)

                lookup = {j.id: j for j in inst.jobs}
                selected = [lookup[jid] for jid in res.selected_ids]
                k = len(selected)
                for i in range(k):
                    for j in range(i + 1, k):
                        self.assertFalse(
                            _intervals_overlap(selected[i], selected[j]),
                            f"Algorithm '{algo}' produced overlapping intervals: "
                            f"{selected[i]} and {selected[j]}"
                        )

    def test_unweighted_eft_optimality(self) -> None:
        """For unweighted requests (v_i = 1.0), Greedy EFT must achieve the exact DP optimum."""
        for seed in [111, 222, 333, 444, 555]:
            inst = generate_interval_instance(n=30, distribution="uniform", seed=seed, unweighted=True)
            dp_res = solve_interval_dp(inst)
            eft_res = solve_interval_greedy(inst, rule="eft")
            self.assertAlmostEqual(dp_res.total_weight, eft_res.total_weight, places=6)
            self.assertEqual(len(dp_res.selected_ids), len(eft_res.selected_ids))

    def test_weighted_counterexample(self) -> None:
        """
        Verify the counterexample where EFT fails on weighted requests:
        Job 1: [0, 3), v1=10
        Job 2: [2, 5), v2=100
        Job 3: [4, 7), v3=10
        EFT selects {1, 3} with weight 20.
        DP selects {2} with weight 100.
        """
        j1 = JobInterval(id=1, start=0.0, finish=3.0, weight=10.0)
        j2 = JobInterval(id=2, start=2.0, finish=5.0, weight=100.0)
        j3 = JobInterval(id=3, start=4.0, finish=7.0, weight=10.0)
        inst = IntervalInstance(jobs=[j1, j2, j3])

        eft_res = solve_interval_greedy(inst, rule="eft")
        dp_res = solve_interval_dp(inst)

        self.assertEqual(eft_res.selected_ids, [1, 3])
        self.assertEqual(eft_res.total_weight, 20.0)

        self.assertEqual(dp_res.selected_ids, [2])
        self.assertEqual(dp_res.total_weight, 100.0)

    def test_multi_machine_partitioning_depth(self) -> None:
        """
        Multi-machine partitioning must use exactly d machines, where
        d = max concurrency (depth), and jobs on any single machine never overlap.
        """
        for seed in [501, 502, 503]:
            inst = generate_interval_instance(n=30, distribution="bursty", seed=seed)
            machines = solve_interval_partitioning(inst)

            # Check that every job is allocated exactly once
            allocated_ids = []
            for jids in machines.values():
                allocated_ids.extend(jids)
            self.assertEqual(len(allocated_ids), inst.n)
            self.assertEqual(set(allocated_ids), {j.id for j in inst.jobs})

            # Check that on each machine, no two jobs overlap
            lookup = {j.id: j for j in inst.jobs}
            for m_id, jids in machines.items():
                m_jobs = [lookup[jid] for jid in jids]
                k = len(m_jobs)
                for i in range(k):
                    for j in range(i + 1, k):
                        self.assertFalse(
                            _intervals_overlap(m_jobs[i], m_jobs[j]),
                            f"Machine {m_id} contains overlapping jobs {m_jobs[i]} and {m_jobs[j]}"
                        )

            # Compute maximum concurrency depth by sweep-line
            events = []
            for j in inst.jobs:
                events.append((j.start, 1))
                events.append((j.finish, -1))
            # Sort events: if times equal, finish (-1) comes before start (+1)
            events.sort(key=lambda ev: (ev[0], ev[1]))

            curr_depth = 0
            max_depth = 0
            for _, delta in events:
                curr_depth += delta
                if curr_depth > max_depth:
                    max_depth = curr_depth

            self.assertEqual(len(machines), max_depth)

    def test_multi_machine_partitioning_detailed_and_density_greedy(self) -> None:
        """Verify solve_interval_partitioning_detailed metadata and density greedy rule."""
        empty_det = solve_interval_partitioning_detailed(IntervalInstance(jobs=[]))
        self.assertIsInstance(empty_det, PartitioningResult)
        self.assertEqual(empty_det.num_machines, 0)
        self.assertEqual(empty_det.max_concurrency, 0)
        self.assertEqual(empty_det.utilization, 0.0)
        self.assertTrue(empty_det.is_exact)

        inst = generate_interval_instance(n=25, distribution="correlated", seed=707)
        det = solve_interval_partitioning_detailed(inst)
        plain = solve_interval_partitioning(inst)
        self.assertEqual(det.machines, plain)
        self.assertEqual(det.num_machines, len(plain))
        self.assertEqual(det.num_machines, det.max_concurrency)
        self.assertGreater(det.utilization, 0.0)
        self.assertLessEqual(det.utilization, 1.0)
        self.assertTrue(det.is_exact)

        dens_res = solve_interval_greedy(inst, rule="density")
        dp_res = solve_interval_dp(inst)
        self.assertFalse(dens_res.is_exact)
        self.assertLessEqual(dens_res.total_weight, dp_res.total_weight + 1e-9)

    def test_brute_force_size_limit(self) -> None:
        """Brute force must reject n > 20 with ValueError."""
        large_jobs = [JobInterval(id=i, start=float(i), finish=float(i + 2), weight=10.0) for i in range(1, 22)]
        inst = IntervalInstance(jobs=large_jobs)
        with self.assertRaises(ValueError):
            solve_interval_brute_force(inst)

    def test_oracle_equivalence_across_workloads(self) -> None:
        """
        Automated brute-force oracle verification on n <= 20 across >= 25 random instances
        spanning uniform, bursty, and correlated distributions (weighted & unweighted).
        """
        distributions = ["uniform", "bursty", "correlated"]
        test_count = 0
        base_seed = 2001

        for dist in distributions:
            for idx in range(10):  # 10 * 3 = 30 instances (> 25 requirement)
                test_count += 1
                seed = SeedManager.derive_seed(base_seed, idx, f"test_{dist}")
                n = 4 + (idx % 12)  # n between 4 and 15
                inst = generate_interval_instance(
                    n=n,
                    distribution=dist,
                    seed=seed,
                    unweighted=(idx % 3 == 0),
                )
                res = OracleVerifier.verify_track_b(inst)
                self.assertTrue(res["passed"], f"{dist} idx={idx} failed: {res['errors']}")

        self.assertGreaterEqual(test_count, 25)

    def test_brute_force_tiny_and_near_equal_no_overwrite(self) -> None:
        """Brute-force tie-breaker must never overwrite a strictly heavier subset."""
        inst_tiny = IntervalInstance(
            jobs=[
                JobInterval(id=2, start=0.0, finish=2.0, weight=9e-10),
                JobInterval(id=1, start=0.0, finish=2.0, weight=1e-10),
            ]
        )
        bf_tiny = solve_interval_brute_force(inst_tiny)
        self.assertEqual(bf_tiny.selected_ids, [2])
        self.assertEqual(bf_tiny.total_weight, 9e-10)

        inst_near = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=0.0, finish=2.0, weight=1.0),
                JobInterval(id=2, start=0.0, finish=2.0, weight=1.0 + 5e-10),
            ]
        )
        bf_near = solve_interval_brute_force(inst_near)
        self.assertEqual(bf_near.selected_ids, [2])
        self.assertEqual(bf_near.total_weight, 1.0 + 5e-10)

        inst_two_vs_one = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=0.0, finish=1.0, weight=1e-10),
                JobInterval(id=2, start=1.0, finish=2.0, weight=1e-10),
                JobInterval(id=3, start=0.0, finish=2.0, weight=1.5e-10),
            ]
        )
        bf_two = solve_interval_brute_force(inst_two_vs_one)
        self.assertEqual(bf_two.selected_ids, [1, 2])
        self.assertEqual(bf_two.total_weight, 2e-10)

        # Exact tie still prefers fewer items
        inst_exact_tie = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=0.0, finish=1.0, weight=1e-10),
                JobInterval(id=2, start=1.0, finish=2.0, weight=1e-10),
                JobInterval(id=3, start=0.0, finish=2.0, weight=2e-10),
            ]
        )
        bf_tie = solve_interval_brute_force(inst_exact_tie)
        self.assertEqual(bf_tie.selected_ids, [3])
        self.assertEqual(bf_tie.total_weight, 2e-10)

    def test_mixed_scale_dp_and_oracle(self) -> None:
        """Track B DP and brute force must preserve mixed-scale weights without float64 absorption."""
        inst = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=0.0, finish=1.0, weight=1e13),
                JobInterval(id=2, start=1.0, finish=2.0, weight=0.00059),
                JobInterval(id=3, start=2.0, finish=3.0, weight=0.00059),
                JobInterval(id=4, start=1.0, finish=3.0, weight=0.00090),
            ]
        )
        dp_res = solve_interval_dp(inst)
        bf_res = solve_interval_brute_force(inst)
        self.assertEqual(dp_res.selected_ids, [1, 2, 3])
        self.assertEqual(bf_res.selected_ids, [1, 2, 3])
        ov = OracleVerifier.verify_track_b(inst, tolerance=0.0)
        self.assertTrue(ov["passed"], ov["errors"])


if __name__ == "__main__":
    unittest.main()
