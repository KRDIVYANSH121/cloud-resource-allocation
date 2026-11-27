"""
Unit tests for Core Models validation (F1), Package Exports, Generator Edge Cases (F3/F5),
OracleVerifier structured dict & negative failure detection (F6), and memory/performance invariants.
"""

from __future__ import annotations
import math
import time
import tracemalloc
import unittest
from unittest.mock import patch

from cloud_resource_allocation import (
    VMRequest,
    KnapsackInstance,
    AllocationResult,
    JobInterval,
    IntervalInstance,
    IntervalResult,
    PartitioningResult,
    OracleVerifier,
)
from cloud_resource_allocation.core import PartitioningResult as CorePartitioningResult
from cloud_resource_allocation.track_b import (
    PartitioningResult as TrackBPartitioningResult,
    solve_interval_partitioning_detailed,
)
from cloud_resource_allocation.track_b.models import (
    PartitioningResult as TrackBModelsPartitioningResult,
)
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
    generate_uncorrelated,
    generate_weakly_correlated,
    generate_strongly_correlated,
    generate_inverse_strongly_correlated,
    generate_subset_sum,
)
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_fptas,
    solve_knapsack_branch_and_bound,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance
from cloud_resource_allocation.track_b.solvers import solve_interval_greedy


class TestCoreModelsAndExports(unittest.TestCase):
    """F1: Strict type/finite/unique-ID validation & PartitioningResult exports."""

    def test_partitioning_result_exports_identical(self) -> None:
        self.assertIs(PartitioningResult, CorePartitioningResult)
        self.assertIs(PartitioningResult, TrackBPartitioningResult)
        self.assertIs(PartitioningResult, TrackBModelsPartitioningResult)

        pr = PartitioningResult(
            machines={1: [1, 2]},
            num_machines=1,
            max_concurrency=1,
            utilization=0.75,
            execution_time_ns=100,
        )
        self.assertTrue(pr.is_exact)
        self.assertEqual(pr.num_machines, 1)

    def test_vm_request_type_and_finite_validation(self) -> None:
        # Reject bool and non-int for id and demand
        for bad_int in (True, False, 1.5, "1", None):
            with self.assertRaises(TypeError):
                VMRequest(id=bad_int, demand=5, value=10.0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                VMRequest(id=1, demand=bad_int, value=10.0)  # type: ignore[arg-type]

        # Reject bool and non-numeric for value
        for bad_num in (True, False, "10.0", None):
            with self.assertRaises(TypeError):
                VMRequest(id=1, demand=5, value=bad_num)  # type: ignore[arg-type]

        # Reject NaN / +/-inf for value
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                VMRequest(id=1, demand=5, value=non_finite)

    def test_knapsack_instance_validation_and_unique_ids(self) -> None:
        r1 = VMRequest(id=1, demand=5, value=10.0)
        r1_dup = VMRequest(id=1, demand=3, value=8.0)

        for bad_cap in (True, False, 10.5, "10"):
            with self.assertRaises(TypeError):
                KnapsackInstance(requests=[r1], capacity=bad_cap)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            KnapsackInstance(requests=["not_a_request"], capacity=10)  # type: ignore[list-item]

        with self.assertRaises(ValueError):
            KnapsackInstance(requests=[r1, r1_dup], capacity=10)

    def test_job_interval_and_instance_validation(self) -> None:
        for bad_id in (True, False, 1.0, "1"):
            with self.assertRaises(TypeError):
                JobInterval(id=bad_id, start=0.0, finish=5.0, weight=1.0)  # type: ignore[arg-type]

        for bad_num in (True, False, "1.0", None):
            with self.assertRaises(TypeError):
                JobInterval(id=1, start=bad_num, finish=5.0, weight=1.0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                JobInterval(id=1, start=0.0, finish=bad_num, weight=1.0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                JobInterval(id=1, start=0.0, finish=5.0, weight=bad_num)  # type: ignore[arg-type]

        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                JobInterval(id=1, start=non_finite, finish=5.0, weight=1.0)
            with self.assertRaises(ValueError):
                JobInterval(id=1, start=0.0, finish=non_finite, weight=1.0)
            with self.assertRaises(ValueError):
                JobInterval(id=1, start=0.0, finish=5.0, weight=non_finite)

        j1 = JobInterval(id=1, start=0.0, finish=2.0, weight=5.0)
        j1_dup = JobInterval(id=1, start=3.0, finish=4.0, weight=7.0)
        with self.assertRaises(TypeError):
            IntervalInstance(jobs=["not_a_job"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            IntervalInstance(jobs=[j1, j1_dup])


class TestGeneratorEdgeCases(unittest.TestCase):
    """F3 & F5: Track A & Track B generator validation and edge-case fixes."""

    def test_track_a_capacity_ratio_zero_and_validation(self) -> None:
        inst = generate_knapsack_instance(n=10, capacity_ratio=0.0, seed=42)
        self.assertEqual(inst.capacity, 0)

        for fn in (
            generate_uncorrelated,
            generate_weakly_correlated,
            generate_strongly_correlated,
            generate_inverse_strongly_correlated,
            generate_subset_sum,
        ):
            zero_inst = fn(n=5, capacity_ratio=0.0, seed=7)
            self.assertEqual(zero_inst.capacity, 0)

        with self.assertRaises(TypeError):
            generate_knapsack_instance(n=True, seed=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            generate_knapsack_instance(n=5, capacity=False, seed=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            generate_knapsack_instance(n=5, capacity_ratio=True, seed=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, capacity_ratio=-0.1, seed=1)
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, capacity_ratio=1.1, seed=1)
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, capacity_ratio=float("nan"), seed=1)
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, r_range=0, seed=1)
        with self.assertRaises(ValueError):
            generate_knapsack_instance(n=5, offset=-1, seed=1)

    def test_track_b_sub_unit_duration_and_validation(self) -> None:
        for dist in ("uniform", "bursty", "correlated"):
            inst = generate_interval_instance(
                n=20,
                distribution=dist,
                time_horizon=10.0,
                max_duration=0.25,
                seed=123,
            )
            self.assertEqual(inst.n, 20)
            for job in inst.jobs:
                self.assertGreater(job.duration, 0.0)
                self.assertLessEqual(job.duration, 0.25)

        tiny_inst = generate_interval_instance(
            n=10, time_horizon=0.5, max_duration=0.002, seed=42
        )
        for job in tiny_inst.jobs:
            self.assertGreater(job.duration, 0.0)
            self.assertLessEqual(job.duration, 0.002)

        for bad_n in (True, False):
            with self.assertRaises(TypeError):
                generate_interval_instance(n=bad_n)  # type: ignore[arg-type]
        for bad_val in (0.0, -5.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                generate_interval_instance(n=5, time_horizon=bad_val)
            with self.assertRaises(ValueError):
                generate_interval_instance(n=5, max_duration=bad_val)
        with self.assertRaises(TypeError):
            generate_interval_instance(n=5, time_horizon=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            generate_interval_instance(n=5, max_duration=False)  # type: ignore[arg-type]


class TestOracleVerifierAndPerformance(unittest.TestCase):
    """F2, F4, F6: OracleVerifier dict schema, negative failure detection, and memory/perf sanity."""

    def test_oracle_verifier_track_a_dict_and_edge_cases(self) -> None:
        # Empty instance
        res_empty = OracleVerifier.verify_track_a(KnapsackInstance(requests=[], capacity=10))
        self.assertIsInstance(res_empty, dict)
        self.assertTrue(res_empty["passed"], res_empty["errors"])
        self.assertEqual(res_empty["errors"], [])
        self.assertIn("details", res_empty)
        self.assertIn("checks", res_empty["details"])

        # Zero capacity
        inst_zero = generate_knapsack_instance(n=10, capacity_ratio=0.0, seed=99)
        res_zero = OracleVerifier.verify_track_a(inst_zero)
        self.assertTrue(res_zero["passed"], res_zero["errors"])

        # n > 20 raises ValueError
        too_big = generate_knapsack_instance(n=21, seed=1)
        with self.assertRaises(ValueError):
            OracleVerifier.verify_track_a(too_big)

        # Negative / non-finite / bool tolerance rejected
        small_a = generate_knapsack_instance(n=5, seed=1)
        for bad_tol in (-1e-6, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                OracleVerifier.verify_track_a(small_a, tolerance=bad_tol)
        with self.assertRaises(TypeError):
            OracleVerifier.verify_track_a(small_a, tolerance=True)  # type: ignore[arg-type]

    def test_oracle_verifier_track_b_dict_and_edge_cases(self) -> None:
        # Empty instance
        res_empty = OracleVerifier.verify_track_b(IntervalInstance(jobs=[]))
        self.assertTrue(res_empty["passed"], res_empty["errors"])
        self.assertEqual(res_empty["details"]["max_concurrency"], 0)
        self.assertEqual(res_empty["details"]["partitioning_utilization"], 0.0)

        # Unweighted instance
        inst_unw = generate_interval_instance(n=12, distribution="correlated", seed=77, unweighted=True)
        res_unw = OracleVerifier.verify_track_b(inst_unw)
        self.assertTrue(res_unw["passed"], res_unw["errors"])
        self.assertTrue(res_unw["details"]["is_unweighted"])
        self.assertTrue(res_unw["details"]["checks"]["unweighted_eft"])

        # n > 20 raises ValueError
        too_big = generate_interval_instance(n=21, seed=1)
        with self.assertRaises(ValueError):
            OracleVerifier.verify_track_b(too_big)

        # Negative / non-finite / bool tolerance rejected
        small_b = generate_interval_instance(n=5, seed=1)
        for bad_tol in (-1e-6, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                OracleVerifier.verify_track_b(small_b, tolerance=bad_tol)
        with self.assertRaises(TypeError):
            OracleVerifier.verify_track_b(small_b, tolerance=False)  # type: ignore[arg-type]

    def test_oracle_verifier_regression_mixed_scale_and_tiny_weights(self) -> None:
        """Regression checks for mixed-scale 1D DP and tiny weighted Track B classification."""
        inst_a1 = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=5, value=1e13),
                VMRequest(id=2, demand=5, value=5.0),
                VMRequest(id=3, demand=100, value=1.0),
            ],
            capacity=10,
        )
        res_a1 = OracleVerifier.verify_track_a(inst_a1)
        self.assertTrue(res_a1["passed"], res_a1["errors"])
        self.assertTrue(res_a1["details"]["checks"]["dp_1d"])

        inst_a2 = KnapsackInstance(
            requests=[
                VMRequest(id=1, demand=2, value=1e9),
                VMRequest(id=2, demand=2, value=1e9 + 0.0005),
            ],
            capacity=2,
        )
        res_a2 = OracleVerifier.verify_track_a(inst_a2)
        self.assertTrue(res_a2["passed"], res_a2["errors"])
        self.assertTrue(res_a2["details"]["checks"]["dp_1d"])

        inst_b_tiny_weighted = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=1.0, finish=2.0, weight=1e-10),
                JobInterval(id=2, start=0.0, finish=10.0, weight=5e-10),
                JobInterval(id=3, start=3.0, finish=4.0, weight=1e-10),
            ]
        )
        res_b = OracleVerifier.verify_track_b(inst_b_tiny_weighted)
        self.assertTrue(res_b["passed"], res_b["errors"])
        self.assertFalse(res_b["details"]["is_unweighted"])

        inst_b_tiny_equal = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=1.0, finish=2.0, weight=1e-10),
                JobInterval(id=2, start=0.0, finish=10.0, weight=1e-10),
                JobInterval(id=3, start=3.0, finish=4.0, weight=1e-10),
            ]
        )
        res_b_eq = OracleVerifier.verify_track_b(inst_b_tiny_equal)
        self.assertTrue(res_b_eq["passed"], res_b_eq["errors"])
        self.assertTrue(res_b_eq["details"]["is_unweighted"])

    def test_oracle_verifier_regression_challenger3_edge_cases(self) -> None:
        """Regression checks for near-equal Track B weights, tiny-tol BF, and mixed-scale Track A."""
        # 1. Near-equal large/moderate/unit Track B weights must NOT be misclassified as unweighted
        for weights in (
            [1e-10, 5e-10, 1e-10],
            [1e12, 1e12 + 1.0],
            [1e4, 1e4 + 5e-6],
            [1.0, 1.0 + 1e-10],
        ):
            inst_w = IntervalInstance(
                jobs=[
                    JobInterval(id=i + 1, start=float(i), finish=float(i + 2), weight=w)
                    for i, w in enumerate(weights)
                ]
            )
            res_w = OracleVerifier.verify_track_b(inst_w)
            self.assertTrue(res_w["passed"], f"weights={weights} errors={res_w['errors']}")
            self.assertFalse(res_w["details"]["is_unweighted"], f"weights={weights}")

        # Equal weights including tolerance=0.0 stay unweighted
        inst_eq = IntervalInstance(
            jobs=[
                JobInterval(id=1, start=0.0, finish=2.0, weight=1e12),
                JobInterval(id=2, start=1.0, finish=3.0, weight=1e12),
            ]
        )
        res_eq0 = OracleVerifier.verify_track_b(inst_eq, tolerance=0.0)
        self.assertTrue(res_eq0["passed"], res_eq0["errors"])
        self.assertTrue(res_eq0["details"]["is_unweighted"])

        # 2. Tight tolerance=1e-11 on tiny / near-equal BF values/weights
        res_a_tiny = OracleVerifier.verify_track_a(
            KnapsackInstance(
                requests=[VMRequest(id=2, demand=1, value=9e-10), VMRequest(id=1, demand=1, value=1e-10)],
                capacity=1,
            ),
            tolerance=1e-11,
        )
        self.assertTrue(res_a_tiny["passed"], res_a_tiny["errors"])

        res_a_near = OracleVerifier.verify_track_a(
            KnapsackInstance(
                requests=[VMRequest(id=1, demand=1, value=1.0), VMRequest(id=2, demand=1, value=1.0 + 5e-10)],
                capacity=1,
            ),
            tolerance=1e-11,
        )
        self.assertTrue(res_a_near["passed"], res_a_near["errors"])

        res_b_tiny = OracleVerifier.verify_track_b(
            IntervalInstance(
                jobs=[
                    JobInterval(id=2, start=0.0, finish=2.0, weight=9e-10),
                    JobInterval(id=1, start=0.0, finish=2.0, weight=1e-10),
                ]
            ),
            tolerance=1e-11,
        )
        self.assertTrue(res_b_tiny["passed"], res_b_tiny["errors"])

        res_b_2v1 = OracleVerifier.verify_track_b(
            IntervalInstance(
                jobs=[
                    JobInterval(id=1, start=0.0, finish=1.0, weight=1e-10),
                    JobInterval(id=2, start=1.0, finish=2.0, weight=1e-10),
                    JobInterval(id=3, start=0.0, finish=2.0, weight=1.5e-10),
                ]
            ),
            tolerance=1e-11,
        )
        self.assertTrue(res_b_2v1["passed"], res_b_2v1["errors"])

        # 3. Mixed-scale Track A absorption (large last and large first)
        for reqs in (
            [VMRequest(1, 2, 0.00059), VMRequest(2, 2, 0.00059), VMRequest(3, 3, 0.00090), VMRequest(4, 1, 1e13)],
            [VMRequest(1, 1, 1e13), VMRequest(2, 2, 0.00059), VMRequest(3, 2, 0.00059), VMRequest(4, 3, 0.00090)],
            [VMRequest(1, 2, 0.59), VMRequest(2, 2, 0.59), VMRequest(3, 3, 0.90), VMRequest(4, 1, 1e16)],
            [VMRequest(1, 1, 1e16), VMRequest(2, 2, 0.59), VMRequest(3, 2, 0.59), VMRequest(4, 3, 0.90)],
        ):
            res_mix = OracleVerifier.verify_track_a(KnapsackInstance(requests=reqs, capacity=5))
            self.assertTrue(res_mix["passed"], res_mix["errors"])

    def test_oracle_verifier_negative_failure_detection(self) -> None:
        inst_a = generate_knapsack_instance(n=8, distribution="uncorrelated", seed=1234)
        bad_res = AllocationResult(
            selected_ids=[1, 1],
            total_demand=999999,
            total_value=999999.0,
            execution_time_ns=1,
            is_exact=True,
        )
        with patch(
            "cloud_resource_allocation.core.oracle_verifier.solve_knapsack_dp",
            return_value=bad_res,
        ):
            out = OracleVerifier.verify_track_a(inst_a)
            self.assertFalse(out["passed"])
            self.assertTrue(len(out["errors"]) >= 1)
            with self.assertRaises(AssertionError):
                OracleVerifier.verify_track_a(inst_a, raise_on_failure=True)

        inst_b = generate_interval_instance(n=8, distribution="uniform", seed=1234)
        j_all = inst_b.jobs
        bad_int_res = IntervalResult(
            selected_ids=[j_all[0].id, j_all[0].id],
            total_weight=999999.0,
            execution_time_ns=1,
            is_exact=True,
        )
        with patch(
            "cloud_resource_allocation.core.oracle_verifier.solve_interval_dp",
            return_value=bad_int_res,
        ):
            out_b = OracleVerifier.verify_track_b(inst_b)
            self.assertFalse(out_b["passed"])
            self.assertTrue(len(out_b["errors"]) >= 1)
            with self.assertRaises(AssertionError):
                OracleVerifier.verify_track_b(inst_b, raise_on_failure=True)

    def test_1d_dp_peak_memory_is_o_w(self) -> None:
        inst_small_n = generate_knapsack_instance(n=300, capacity=2000, seed=42)
        inst_large_n = generate_knapsack_instance(n=1200, capacity=2000, seed=42)

        tracemalloc.start()
        tracemalloc.reset_peak()
        res_small = solve_knapsack_dp(inst_small_n, space_optimized=True)
        _, peak_small = tracemalloc.get_traced_memory()

        tracemalloc.reset_peak()
        res_large = solve_knapsack_dp(inst_large_n, space_optimized=True)
        _, peak_large = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self.assertGreater(res_small.total_value, 0)
        self.assertGreater(res_large.total_value, 0)
        # Peak memory stays O(W) (~32-64 KB for W=2000), well below an O(n*W) table (~19 MB for n=1200, W=2000)
        self.assertLess(peak_large, 512 * 1024)
        self.assertLess(peak_large, peak_small * 2.5 + 32768)

    def test_track_b_greedy_speed_sanity(self) -> None:
        inst = generate_interval_instance(n=2000, distribution="uniform", time_horizon=5000.0, max_duration=50.0, seed=10)
        t0 = time.perf_counter()
        for rule in ("eft", "est", "sdf", "mwf", "density"):
            res = solve_interval_greedy(inst, rule=rule)
            self.assertGreater(len(res.selected_ids), 0)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0)


if __name__ == "__main__":
    unittest.main()
