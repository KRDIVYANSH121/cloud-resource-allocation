"""
Tier 4: Real-World Application Scenarios E2E Test Suite.
Comprehensive end-to-end cloud production workloads and multi-module integration tests
for Project P5: Cloud Resource Allocation across 7 scenarios (S1-S7, 21 tests):
- Scenario S1: Multi-Tenant Cloud Server VM Admission Control (256 GB RAM, 50 VMs)
- Scenario S2: Martello-Toth / Pisinger Benchmark Stress Evaluation (incl. inverse_strongly_correlated)
- Scenario S3: Dedicated AI Accelerator (GPU) Non-Preemptive Job Scheduling (24h window, 40 jobs)
- Scenario S4: Google Cluster Trace Batch Partitioning Workload (100 Pareto jobs, detailed PartitioningResult)
- Scenario S5: End-to-End CLI Batch Experiment Pipeline (verify, track-a, track-b, compare, benchmark, plot, --tier5-only)
- Scenario S6: Mixed Dual-Track Cloud Data Center Inflow (Unified spatial & temporal orchestration)
- Scenario S7: Live Interactive Web Dashboard & Publication Artifact Pipeline (HTTP port 0 + data/ + paper/figures/ + docs)
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import time
import unittest
from typing import Dict, List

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
from cloud_resource_allocation.track_a.generators import (
    generate_knapsack_instance,
    generate_strongly_correlated,
    generate_subset_sum,
    generate_uncorrelated,
    generate_weakly_correlated,
)
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_brute_force,
    solve_knapsack_density_greedy,
    solve_knapsack_dp,
    solve_knapsack_fractional,
    solve_knapsack_modified_greedy,
)
from cloud_resource_allocation.track_b.generators import (
    generate_correlated_intervals,
    generate_interval_instance,
    generate_pareto_intervals,
    generate_uniform_intervals,
)
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_brute_force,
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning,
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
    assert_partitioning_result_validity,
    assert_partitioning_validity,
    compute_max_interval_concurrency,
    compute_statistics,
    generate_inverse_strongly_correlated,
    http_request,
    make_intervals,
    make_job,
    make_knapsack,
    make_vm,
    run_cli,
    run_python_module,
    sha256_file,
    validate_pdf_bytes,
    validate_png_bytes,
    validate_svg_bytes,
)


# =============================================================================
# SCENARIO S1: Multi-Tenant Cloud Server VM Admission Control
# =============================================================================
class TestScenarioS1MultiTenantVMAdmission(unittest.TestCase):
    """
    Scenario S1: Multi-Tenant Cloud Server VM Admission Control.
    High-density host server with 256 GB RAM capacity facing a sudden inflow
    of 50 heterogeneous VM requests (compute-optimized, memory-optimized, burstable).
    """

    def _generate_production_vm_workload(self, seed: int = 1001) -> KnapsackInstance:
        rng = SeedManager.get_rng(seed)
        requests: List[VMRequest] = []
        vm_id = 1

        for _ in range(15):
            val = round(rng.uniform(24.0, 32.0), 2)
            requests.append(VMRequest(id=vm_id, demand=8, value=val))
            vm_id += 1

        for _ in range(15):
            val = round(rng.uniform(42.0, 54.0), 2)
            requests.append(VMRequest(id=vm_id, demand=32, value=val))
            vm_id += 1

        for _ in range(20):
            val = round(rng.uniform(10.0, 15.0), 2)
            requests.append(VMRequest(id=vm_id, demand=4, value=val))
            vm_id += 1

        return KnapsackInstance(requests=requests, capacity=256)

    def test_s1_dp_optimal_revenue_and_feasibility(self) -> None:
        """[Contract: M1] Verifies 0/1 DP, FPTAS, and BnB revenue maximization under 256 GB RAM."""
        from cloud_resource_allocation.track_a.solvers import (
            solve_knapsack_fptas,
            solve_knapsack_branch_and_bound,
        )

        inst = self._generate_production_vm_workload(seed=1001)
        res_dp = solve_knapsack_dp(inst)

        assert_knapsack_feasibility(self, inst, res_dp)
        self.assertLessEqual(res_dp.total_demand, 256)
        self.assertGreaterEqual(res_dp.total_demand, 240)
        self.assertGreater(res_dp.total_value, 500.0)
        self.assertTrue(res_dp.is_exact)

        res_fptas = solve_knapsack_fptas(inst, epsilon=0.05)
        assert_knapsack_feasibility(self, inst, res_fptas)
        self.assertGreaterEqual(res_fptas.total_value, 0.95 * res_dp.total_value - 1e-6)

        sub_inst = KnapsackInstance(requests=inst.requests[:20], capacity=128)
        res_sub_dp = solve_knapsack_dp(sub_inst)
        res_sub_bnb = solve_knapsack_branch_and_bound(sub_inst)
        assert_knapsack_feasibility(self, sub_inst, res_sub_bnb)
        self.assertAlmostEqual(res_sub_bnb.total_value, res_sub_dp.total_value, places=4)

    def test_s1_modified_greedy_latency_and_approximation(self) -> None:
        """Verifies Modified Greedy executes in <10ms and satisfies 2-approximation floor."""
        inst = self._generate_production_vm_workload(seed=1001)

        t_start = time.perf_counter()
        res_mod = solve_knapsack_modified_greedy(inst)
        elapsed_sec = time.perf_counter() - t_start

        self.assertLess(elapsed_sec, 0.010)
        assert_knapsack_feasibility(self, inst, res_mod)

        res_dp = solve_knapsack_dp(inst)
        self.assertGreaterEqual(res_mod.total_value, 0.50 * res_dp.total_value)

    def test_s1_fractional_lp_bound_and_cli_parity(self) -> None:
        """Verifies Fractional Knapsack LP upper bound and CLI track-a invocation parity."""
        inst = self._generate_production_vm_workload(seed=1001)
        res_dp = solve_knapsack_dp(inst)
        res_frac = solve_knapsack_fractional(inst)

        assert_fractional_feasibility(self, inst, res_frac)
        self.assertGreaterEqual(res_frac.total_value + 1e-6, res_dp.total_value)

        code, stdout, stderr = run_cli([
            "track-a", "--algorithm", "dp", "--n", "50", "--capacity", "256",
            "--seed", "1001", "--format", "json",
        ])
        self.assertEqual(code, 0, f"CLI Track A failed: {stderr}")
        data = json.loads(stdout)
        self.assertEqual(data["capacity"], 256)
        self.assertLessEqual(data["total_demand"], 256)
        self.assertGreater(data["total_value"], 0.0)


# =============================================================================
# SCENARIO S2: Martello-Toth / Pisinger Stress Evaluation
# =============================================================================
class TestScenarioS2MartelloTothStressEvaluation(unittest.TestCase):
    """
    Scenario S2: Stress testing knapsack solvers against Martello-Toth & Pisinger
    hard benchmark distributions (Strongly Correlated, Inverse Strongly Correlated, Subset-Sum).
    """

    def test_s2_strongly_correlated_stress(self) -> None:
        """Stress tests DP, Modified Greedy, and Fractional LP on Strongly Correlated instances."""
        for s in [201, 202, 203]:
            with self.subTest(seed=s):
                inst = generate_strongly_correlated(n=35, capacity=800, offset=15, seed=s)
                res_dp = solve_knapsack_dp(inst)
                res_mod = solve_knapsack_modified_greedy(inst)
                res_frac = solve_knapsack_fractional(inst)

                assert_knapsack_feasibility(self, inst, res_dp)
                assert_knapsack_feasibility(self, inst, res_mod)
                assert_fractional_feasibility(self, inst, res_frac)

                self.assertLessEqual(res_dp.total_value, res_frac.total_value + 1e-5)
                self.assertGreaterEqual(res_mod.total_value + 1e-6, 0.5 * res_dp.total_value)

    def test_s2_inverse_strongly_correlated_stress(self) -> None:
        """[Contract: M1] Stress tests DP, Modified/Density Greedy, LP, FPTAS, and BnB on inverse_strongly_correlated."""
        from cloud_resource_allocation.track_a.solvers import (
            solve_knapsack_fptas,
            solve_knapsack_branch_and_bound,
        )

        for s in [251, 252, 253]:
            with self.subTest(seed=s):
                inst = generate_inverse_strongly_correlated(n=20, capacity=500, offset=15, seed=s)
                res_dp = solve_knapsack_dp(inst)
                res_mod = solve_knapsack_modified_greedy(inst)
                res_dens = solve_knapsack_density_greedy(inst)
                res_frac = solve_knapsack_fractional(inst)
                res_fptas = solve_knapsack_fptas(inst, epsilon=0.05)
                res_bnb = solve_knapsack_branch_and_bound(inst)

                for r in (res_dp, res_mod, res_dens, res_fptas, res_bnb):
                    assert_knapsack_feasibility(self, inst, r)
                assert_fractional_feasibility(self, inst, res_frac)

                self.assertAlmostEqual(res_bnb.total_value, res_dp.total_value, places=4)
                self.assertGreaterEqual(res_fptas.total_value + 1e-6, 0.95 * res_dp.total_value)
                self.assertLessEqual(res_dp.total_value, res_frac.total_value + 1e-5)
                self.assertGreaterEqual(res_mod.total_value + 1e-6, 0.5 * res_dp.total_value)

    def test_s2_subset_sum_stress(self) -> None:
        """Stress tests on Subset-Sum instances (v_i == w_i)."""
        for s in [301, 302, 303]:
            with self.subTest(seed=s):
                inst = generate_subset_sum(n=30, capacity=750, seed=s)
                res_dp = solve_knapsack_dp(inst)
                res_mod = solve_knapsack_modified_greedy(inst)

                assert_knapsack_feasibility(self, inst, res_dp)
                assert_knapsack_feasibility(self, inst, res_mod)

                self.assertAlmostEqual(res_dp.total_value, float(res_dp.total_demand), places=4)
                self.assertAlmostEqual(res_mod.total_value, float(res_mod.total_demand), places=4)
                self.assertLessEqual(res_dp.total_demand, 750)
                self.assertLessEqual(res_mod.total_demand, 750)
                self.assertGreaterEqual(res_mod.total_value + 1e-6, 0.5 * res_dp.total_value)

    def test_s2_deterministic_stress_reproducibility(self) -> None:
        """Verifies deterministic repeatability across repeated stress tests with fixed seed."""
        fixed_seed = 4040
        inst_1 = generate_strongly_correlated(n=30, capacity=600, seed=fixed_seed)
        inst_2 = generate_strongly_correlated(n=30, capacity=600, seed=fixed_seed)

        res_dp1 = solve_knapsack_dp(inst_1)
        res_dp2 = solve_knapsack_dp(inst_2)

        self.assertEqual(res_dp1.selected_ids, res_dp2.selected_ids)
        self.assertEqual(res_dp1.total_demand, res_dp2.total_demand)
        self.assertEqual(res_dp1.total_value, res_dp2.total_value)


# =============================================================================
# SCENARIO S3: Dedicated AI Accelerator (GPU) Non-Preemptive Job Scheduling
# =============================================================================
class TestScenarioS3DedicatedAIAcceleratorScheduling(unittest.TestCase):
    """
    Scenario S3: Dedicated AI Accelerator (GPU) Non-Preemptive Job Scheduling.
    40 non-preemptive GPU jobs competing over a 24-hour window.
    """

    def _generate_ai_gpu_workload(self, seed: int = 42) -> IntervalInstance:
        rng = SeedManager.get_rng(seed)
        jobs: List[JobInterval] = []
        job_id = 1

        for _ in range(10):
            start = round(rng.uniform(0.0, 17.0), 2)
            dur = round(rng.uniform(4.0, 7.0), 2)
            weight = round(rng.uniform(70.0, 95.0), 2)
            jobs.append(JobInterval(id=job_id, start=start, finish=round(start + dur, 2), weight=weight))
            job_id += 1

        for _ in range(15):
            start = round(rng.uniform(0.0, 21.0), 2)
            dur = round(rng.uniform(1.5, 3.0), 2)
            weight = round(rng.uniform(35.0, 55.0), 2)
            jobs.append(JobInterval(id=job_id, start=start, finish=round(start + dur, 2), weight=weight))
            job_id += 1

        for _ in range(15):
            start = round(rng.uniform(0.0, 23.0), 2)
            dur = round(rng.uniform(0.25, 1.0), 2)
            weight = round(rng.uniform(10.0, 20.0), 2)
            jobs.append(JobInterval(id=job_id, start=start, finish=round(start + dur, 2), weight=weight))
            job_id += 1

        return IntervalInstance(jobs=jobs)

    def test_s3_continuous_time_disjointness_and_dp_optimality(self) -> None:
        """Verifies Interval DP produces zero temporal overlap and maximizes priority weight."""
        inst = self._generate_ai_gpu_workload(seed=42)
        res_dp = solve_interval_dp(inst)

        assert_interval_feasibility(self, inst, res_dp)
        self.assertGreater(len(res_dp.selected_ids), 0)
        self.assertGreater(res_dp.total_weight, 150.0)
        self.assertTrue(res_dp.is_exact)

        id_to_job = {j.id: j for j in inst.jobs}
        for jid in res_dp.selected_ids:
            job = id_to_job[jid]
            self.assertGreaterEqual(job.start, 0.0)
            self.assertLessEqual(job.finish, 34.0)

    def test_s3_greedy_dispatch_comparison(self) -> None:
        """Compares DP against all 5 greedy dispatching heuristics (EFT, EST, SDF, MWF, Density)."""
        inst = self._generate_ai_gpu_workload(seed=42)
        res_dp = solve_interval_dp(inst)

        for rule in ("eft", "est", "sdf", "mwf", "density"):
            res_g = solve_interval_greedy(inst, rule=rule)
            assert_interval_feasibility(self, inst, res_g)
            self.assertGreaterEqual(res_dp.total_weight + 1e-6, res_g.total_weight)

    def test_s3_cli_ai_accelerator_pipeline(self) -> None:
        """Verifies CLI track-b execution on AI accelerator workload via subprocess."""
        code, stdout, stderr = run_cli([
            "track-b", "--algorithm", "dp", "--n", "40",
            "--distribution", "correlated", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code, 0, f"CLI Track B error: {stderr}")
        data = json.loads(stdout)
        self.assertEqual(data["track"], "B")
        self.assertGreater(len(data["selected_ids"]), 0)
        self.assertGreater(data["total_weight"], 0.0)


# =============================================================================
# SCENARIO S4: Google Cluster Trace Batch Partitioning Workload
# =============================================================================
class TestScenarioS4ClusterBatchPartitioningTraceWorkload(unittest.TestCase):
    """
    Scenario S4: Cluster Batch Partitioning Trace Workload.
    100 batch jobs simulated with Google cluster trace characteristics.
    """

    def test_s4_partitioning_cluster_sizing_and_validity(self) -> None:
        """[Contract: M1] Verifies minimum machines == clique depth and PartitioningResult validity."""
        from cloud_resource_allocation.track_b.solvers import solve_interval_partitioning_detailed

        inst = generate_pareto_intervals(n=100, time_horizon=120.0, max_duration=30.0, seed=4242)
        expected_machines = compute_max_interval_concurrency(inst.jobs)

        partitioning = solve_interval_partitioning(inst)
        self.assertEqual(len(partitioning), expected_machines)
        assert_partitioning_validity(self, inst, partitioning)
        self.assertEqual(sum(len(jids) for jids in partitioning.values()), 100)

        detailed = solve_interval_partitioning_detailed(inst)
        assert_partitioning_result_validity(self, inst, detailed)

    def test_s4_machine_utilization_and_load(self) -> None:
        """Analyzes per-machine load balancing and verifies machine reuse ordering."""
        inst = generate_pareto_intervals(n=100, time_horizon=120.0, max_duration=30.0, seed=4242)
        partitioning = solve_interval_partitioning(inst)

        id_to_job = {j.id: j for j in inst.jobs}
        machine_durations: Dict[int, float] = {}
        for m_id, job_ids in partitioning.items():
            total_dur = sum(id_to_job[jid].duration for jid in job_ids)
            machine_durations[m_id] = total_dur
            self.assertGreater(total_dur, 0.0)

        m_max = max(partitioning.keys())
        self.assertGreaterEqual(machine_durations[1], machine_durations[m_max] - 1e-6)

    def test_s4_cli_cluster_trace_partitioning(self) -> None:
        """Verifies CLI track-b partitioning execution with bursty Pareto distribution."""
        code, stdout, stderr = run_cli([
            "track-b", "--algorithm", "partitioning", "--n", "100",
            "--distribution", "bursty", "--seed", "4242", "--format", "json",
        ])
        self.assertEqual(code, 0, f"CLI Track B Partitioning error: {stderr}")
        data = json.loads(stdout)
        self.assertEqual(data["algorithm"], "partitioning")
        self.assertEqual(data["n"], 100)
        self.assertGreater(data["machines_required"], 0)
        self.assertIn("allocations", data)


# =============================================================================
# SCENARIO S5: End-to-End CLI Batch Experiment Pipeline
# =============================================================================
class TestScenarioS5EndToEndCLIBatchExperimentPipeline(unittest.TestCase):
    """
    Scenario S5: End-to-End CLI Batch Experiment Pipeline.
    Simulates a DevOps/cloud operator executing verify, track-a (--algorithm all),
    track-b, compare, benchmark, plot (temp dir), and E2E runner --tier5-only.
    """

    def test_s5_cli_full_toolchain_workflow(self) -> None:
        """[Contract: M2] Executes full operator CLI workflow end-to-end without mutating repo data/."""
        code_v, stdout_v, stderr_v = run_cli([
            "verify", "--track", "both", "--instances", "3", "--max-n", "8", "--seed", "42",
        ])
        self.assertEqual(code_v, 0, f"CLI verify failed: {stderr_v}")
        self.assertIn("ALL ORACLE & INVARIANT VERIFICATION CHECKS PASSED", stdout_v)

        seeds = [501, 502, 503, 504, 505]
        dp_values = []
        mod_values = []
        wis_dp_weights = []
        partitioning_machines = []

        for s in seeds:
            code_dp, stdout_dp, _ = run_cli([
                "track-a", "--algorithm", "dp", "--n", "20", "--capacity", "100",
                "--distribution", "weakly-correlated", "--seed", str(s), "--format", "json",
            ])
            self.assertEqual(code_dp, 0)
            dp_values.append(json.loads(stdout_dp)["total_value"])

            code_mod, stdout_mod, _ = run_cli([
                "track-a", "--algorithm", "modified-greedy", "--n", "20", "--capacity", "100",
                "--distribution", "weakly-correlated", "--seed", str(s), "--format", "json",
            ])
            self.assertEqual(code_mod, 0)
            mod_values.append(json.loads(stdout_mod)["total_value"])

            code_b, stdout_b, _ = run_cli([
                "track-b", "--algorithm", "dp", "--n", "20",
                "--distribution", "bursty", "--seed", str(s), "--format", "json",
            ])
            self.assertEqual(code_b, 0)
            wis_dp_weights.append(json.loads(stdout_b)["total_weight"])

            code_p, stdout_p, _ = run_cli([
                "track-b", "--algorithm", "partitioning", "--n", "20",
                "--distribution", "bursty", "--seed", str(s), "--format", "json",
            ])
            self.assertEqual(code_p, 0)
            partitioning_machines.append(json.loads(stdout_p)["machines_required"])

        mean_dp, _ = compute_statistics(dp_values)
        mean_mod, _ = compute_statistics(mod_values)
        mean_wis, _ = compute_statistics(wis_dp_weights)
        mean_mach, _ = compute_statistics([float(m) for m in partitioning_machines])

        self.assertGreater(mean_dp, 0.0)
        self.assertGreater(mean_mod, 0.0)
        self.assertGreater(mean_wis, 0.0)
        self.assertGreater(mean_mach, 0.0)
        self.assertGreaterEqual(mean_mod, 0.50 * mean_dp)

        # M2 additions: track-a --algorithm all, compare, benchmark+plot into temp dir, runner --tier5-only
        code_all, stdout_all, stderr_all = run_cli([
            "track-a", "--algorithm", "all", "--n", "8", "--capacity", "50", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code_all, 0, f"track-a --algorithm all failed: {stderr_all}")
        self.assertIsInstance(json.loads(stdout_all), dict)

        code_cmp, stdout_cmp, stderr_cmp = run_cli([
            "compare", "--n", "10", "--seed", "42", "--format", "json",
        ])
        self.assertEqual(code_cmp, 0, f"compare failed: {stderr_cmp}")
        self.assertIsInstance(json.loads(stdout_cmp), dict)

        with tempfile.TemporaryDirectory() as tmpdir:
            bm_dir = os.path.join(tmpdir, "bm")
            fig_dir = os.path.join(tmpdir, "figs")
            code_bm, _, stderr_bm = run_cli([
                "benchmark", "--suite", "bruteforce", "--sizes", "5", "6",
                "--trials", "1", "--warmup", "0", "--output-dir", bm_dir,
            ])
            self.assertEqual(code_bm, 0, f"benchmark failed: {stderr_bm}")
            with open(os.path.join(bm_dir, "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
                self.assertIn("metadata", json.load(f))

            bench_json = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json")
            code_pl, _, stderr_pl = run_cli(["plot", "--input", bench_json, "--output-dir", fig_dir])
            self.assertEqual(code_pl, 0, f"plot failed: {stderr_pl}")
            self.assertTrue(os.path.exists(os.path.join(fig_dir, f"{CANONICAL_FIGURE_STEMS[0]}.svg")))

        code_t5, stdout_t5, stderr_t5 = run_python_module("tests.e2e.runner", ["--tier5-only"], timeout=60.0)
        self.assertEqual(code_t5, 0, f"runner --tier5-only failed: {stdout_t5}\n{stderr_t5}")


# =============================================================================
# SCENARIO S6: Mixed Dual-Track Cloud Data Center Inflow
# =============================================================================
class TestScenarioS6MixedDualTrackDataCenterInflow(unittest.TestCase):
    """
    Scenario S6: Mixed Dual-Track Cloud Data Center Inflow.
    Unified spatial & temporal orchestration and deterministic RNG isolation.
    """

    def test_s6_unified_spatial_temporal_orchestration(self) -> None:
        """Simulates incoming cloud burst of 40 VM requests and 40 temporal jobs."""
        master_seed = 6006
        seed_a = SeedManager.derive_seed(master_seed, 1, "spatial_inflow")
        seed_b = SeedManager.derive_seed(master_seed, 2, "temporal_inflow")

        inst_a = generate_knapsack_instance(n=40, distribution="weakly_correlated", capacity_ratio=0.5, seed=seed_a)
        res_a_dp = solve_knapsack_dp(inst_a)
        res_a_mod = solve_knapsack_modified_greedy(inst_a)
        assert_knapsack_feasibility(self, inst_a, res_a_dp)
        assert_knapsack_feasibility(self, inst_a, res_a_mod)
        self.assertGreaterEqual(res_a_mod.total_value, 0.5 * res_a_dp.total_value)

        inst_b = generate_interval_instance(n=40, distribution="correlated", seed=seed_b)
        res_b_dp = solve_interval_dp(inst_b)
        part_b = solve_interval_partitioning(inst_b)
        assert_interval_feasibility(self, inst_b, res_b_dp)
        assert_partitioning_validity(self, inst_b, part_b)

        self.assertEqual(sum(len(jids) for jids in part_b.values()), 40)
        self.assertGreater(len(res_a_dp.selected_ids), 0)

    def test_s6_rng_isolation_and_reproducibility(self) -> None:
        """Verifies Track A operations do not contaminate Track B deterministic RNG sequences."""
        base_seed = 7007
        seed_b = SeedManager.derive_seed(base_seed, 1, "track_b_stage")

        inst_b_direct = generate_interval_instance(n=25, distribution="uniform", seed=seed_b)
        res_b_direct = solve_interval_dp(inst_b_direct)

        seed_a = SeedManager.derive_seed(base_seed, 1, "track_a_stage")
        inst_a = generate_knapsack_instance(n=50, distribution="strongly_correlated", seed=seed_a)
        _ = solve_knapsack_dp(inst_a)

        inst_b_after = generate_interval_instance(n=25, distribution="uniform", seed=seed_b)
        res_b_after = solve_interval_dp(inst_b_after)

        self.assertEqual(res_b_direct.selected_ids, res_b_after.selected_ids)
        self.assertEqual(res_b_direct.total_weight, res_b_after.total_weight)

    def test_s6_admitted_vms_lifecycle_scheduling(self) -> None:
        """Maps admitted VMs from Track A packing into temporal maintenance intervals in Track B."""
        inst_a = generate_knapsack_instance(n=30, distribution="uncorrelated", capacity_ratio=0.4, seed=8008)
        res_a = solve_knapsack_dp(inst_a)
        assert_knapsack_feasibility(self, inst_a, res_a)

        admitted_vms = [r for r in inst_a.requests if r.id in res_a.selected_ids]
        self.assertGreater(len(admitted_vms), 0)

        intervals = []
        for idx, vm in enumerate(admitted_vms):
            s = float(idx * 2)
            dur = float(max(1.0, vm.demand / 15.0))
            intervals.append(JobInterval(id=vm.id, start=s, finish=s + dur, weight=vm.value))

        inst_lifecycle = make_intervals(intervals)
        assert_interval_feasibility(self, inst_lifecycle, solve_interval_dp(inst_lifecycle))
        assert_partitioning_validity(self, inst_lifecycle, solve_interval_partitioning(inst_lifecycle))


# =============================================================================
# SCENARIO S7: Live Interactive Web Dashboard & Publication Artifact Pipeline
# =============================================================================
class TestScenarioS7WebDashboardAndPublicationPipeline(unittest.TestCase):
    """
    Scenario S7: Live Interactive Web Dashboard & Publication Artifact Pipeline.
    End-to-end validation across live HTTP ThreadingHTTPServer (port 0), UI bindings,
    benchmark/experiment outputs, publication plots, and documentation cross-references.
    """

    def test_s7_live_dashboard_full_user_workflow(self) -> None:
        """[Contract: M3] Simulates complete interactive browser workflow over live HTTP loopback."""
        with DashboardTestServer() as srv:
            # 1. Load SPA HTML
            st_html, hdrs_html, raw_html = http_request(srv.port, "GET", "/")
            self.assertEqual(st_html, 200)
            self.assertIn("text/html", hdrs_html.get("content-type", ""))
            html_info = analyze_dashboard_html(raw_html.decode("utf-8"))
            self.assertEqual(html_info["unbalanced_errors"], [])
            for panel in ("track-a", "track-b", "oracle", "figures"):
                self.assertIn(panel, html_info["panel_ids"])

            # 2. Fetch /api/data and first SVG figure
            st_data, _, raw_data = http_request(srv.port, "GET", "/api/data")
            self.assertEqual(st_data, 200)
            api_data = json.loads(raw_data.decode("utf-8"))
            self.assertGreater(len(api_data["figures"]), 0)
            st_fig, _, raw_fig = http_request(srv.port, "GET", f"/figures/{api_data['figures'][0]}")
            self.assertEqual(st_fig, 200)
            validate_svg_bytes(raw_fig, require_rotated_y_label=False)

            # 3. Interactive Track A (including capacity=0 and standard run)
            st_a0, _, raw_a0 = http_request(
                srv.port, "POST", "/api/track-a", body={"n": 6, "capacity": 0, "seed": 42}
            )
            self.assertEqual(st_a0, 200)
            self.assertEqual(json.loads(raw_a0.decode("utf-8"))["capacity"], 0)

            st_a, _, raw_a = http_request(
                srv.port,
                "POST",
                "/api/track-a",
                body={"n": 12, "capacity": 80, "distribution": "inverse_strongly_correlated", "seed": 42},
            )
            self.assertEqual(st_a, 200)
            data_a = json.loads(raw_a.decode("utf-8"))
            keys_a = {r["key"]: r for r in data_a["results"]}
            for k in ("dp", "dp_1d", "branch_and_bound", "fptas", "modified_greedy", "fractional"):
                self.assertIn(k, keys_a)

            # 4. Interactive Track B (weighted + unweighted + partitioning)
            st_b, _, raw_b = http_request(
                srv.port, "POST", "/api/track-b", body={"n": 12, "distribution": "bursty", "seed": 42}
            )
            self.assertEqual(st_b, 200)
            data_b = json.loads(raw_b.decode("utf-8"))
            self.assertIn("partitioning", data_b)

            # 5. Interactive Oracle Verification
            st_v, _, raw_v = http_request(
                srv.port, "POST", "/api/verify", body={"instances": 2, "max_n": 8, "seed": 42}
            )
            self.assertEqual(st_v, 200)
            data_v = json.loads(raw_v.decode("utf-8"))
            self.assertTrue(data_v.get("all_passed") or data_v.get("passed"))

    def test_s7_benchmark_to_publication_figures_pipeline(self) -> None:
        """[Contract: M2] Verifies canonical paper/figures/ and temp-dir CLI plot regeneration."""
        fig_dir = os.path.join(PROJECT_ROOT, "paper", "figures")
        existing = set(os.listdir(fig_dir))
        for dup in REMOVED_DUPLICATE_FIGURE_STEMS:
            for ext in (".svg", ".pdf", ".png"):
                self.assertNotIn(f"{dup}{ext}", existing)

        svg_hashes = set()
        for stem in CANONICAL_FIGURE_STEMS:
            with open(os.path.join(fig_dir, f"{stem}.svg"), "rb") as f:
                validate_svg_bytes(f.read(), require_rotated_y_label=True)
            with open(os.path.join(fig_dir, f"{stem}.png"), "rb") as f:
                validate_png_bytes(f.read(), check_text_regions=True)
            with open(os.path.join(fig_dir, f"{stem}.pdf"), "rb") as f:
                validate_pdf_bytes(f.read(), require_extgstate=True, require_dashed=True)
            svg_hashes.add(sha256_file(os.path.join(fig_dir, f"{stem}.svg")))
        self.assertEqual(len(svg_hashes), len(CANONICAL_FIGURE_STEMS))

        bench_json = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            code, _, stderr = run_cli(["plot", "--input", bench_json, "--output-dir", tmpdir])
            self.assertEqual(code, 0, f"cli plot failed: {stderr}")
            for stem in CANONICAL_FIGURE_STEMS:
                self.assertTrue(os.path.exists(os.path.join(tmpdir, f"{stem}.png")))

    def test_s7_experiments_summary_and_dashboard_parity(self) -> None:
        """[Contract: M2/M3] Verifies quick experiment bounds and live /api/data parity with committed data/."""
        with tempfile.TemporaryDirectory() as tmpdir:
            code, _, stderr = run_cli(
                ["experiment", "--quick", "--seeds", "42,137", "--output-dir", tmpdir],
                timeout=45.0,
            )
            self.assertEqual(code, 0, f"experiment --quick failed: {stderr}")
            with open(os.path.join(tmpdir, "summary_statistics.json"), "r", encoding="utf-8") as f:
                quick_summary = json.load(f)
            self.assertEqual(quick_summary["metadata"]["seeds_count"], 2)

            with open(os.path.join(tmpdir, "track_a_correlation_gaps.csv"), "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0)
            for row in rows:
                if row["algorithm"] == "modified_greedy":
                    self.assertGreaterEqual(float(row["approx_ratio"]), 0.5 - 1e-6)

        with open(os.path.join(PROJECT_ROOT, "data", "experiments", "summary_statistics.json"), "r", encoding="utf-8") as f:
            committed_summary = json.load(f)
        with open(os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
            committed_scaling = json.load(f)

        with DashboardTestServer() as srv:
            st, _, raw = http_request(srv.port, "GET", "/api/data")
            self.assertEqual(st, 200)
            api_data = json.loads(raw.decode("utf-8"))
            self.assertEqual(api_data["summary"]["metadata"], committed_summary["metadata"])
            self.assertEqual(
                set(api_data["scaling"]["benchmarks"].keys()),
                set(committed_scaling["benchmarks"].keys()),
            )

    def test_s7_docs_and_figures_cross_reference(self) -> None:
        """[Contract: M4] Cross-checks README.md, REPORT.md, IEEE_Conference_Paper.tex, and THEORETICAL_ANALYSIS.md."""
        with open(os.path.join(PROJECT_ROOT, "README.md"), "r", encoding="utf-8") as f:
            readme = f.read()
        for kw in ("web_dashboard", "compare", "serve"):
            self.assertIn(kw, readme)

        with open(os.path.join(PROJECT_ROOT, "paper", "IEEE_Conference_Paper.tex"), "r", encoding="utf-8") as f:
            tex = f.read()
        for rel_fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
            self.assertTrue(os.path.exists(os.path.join(PROJECT_ROOT, "paper", rel_fig)))

        for rel in (
            "README.md",
            os.path.join("paper", "REPORT.md"),
            os.path.join("paper", "IEEE_Conference_Paper.tex"),
            os.path.join("docs", "THEORETICAL_ANALYSIS.md"),
        ):
            with open(os.path.join(PROJECT_ROOT, rel), "r", encoding="utf-8") as f:
                content = f.read()
            for dup in REMOVED_DUPLICATE_FIGURE_STEMS:
                self.assertNotIn(dup, content)


if __name__ == "__main__":
    unittest.main()
