"""
Tier 3: Cross-Feature Combinations & Pairwise Interaction E2E Test Suite.
Verifies interactions between algorithms, generators, seed managers, CLI harnesses,
benchmarks, publication plots, live web dashboard, and docs across 17 tests (F1-F13).
"""

from __future__ import annotations

import json
import os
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
    assert_oracle_passed,
    assert_partitioning_result_validity,
    assert_partitioning_validity,
    compute_max_interval_concurrency,
    compute_statistics,
    http_request,
    make_intervals,
    make_job,
    make_knapsack,
    make_vm,
    run_cli,
    validate_pdf_bytes,
    validate_png_bytes,
    validate_svg_bytes,
)


class TestTier3CrossFeature(unittest.TestCase):
    """Tier 3: Pairwise Combinatorial Interactions between Features (F1-F13)."""

    # -------------------------------------------------------------------------
    # 1. Knapsack DP x Generator Distributions (5) x Capacity Ratios
    # -------------------------------------------------------------------------
    def test_01_knapsack_dp_x_generator_distributions_and_capacity_ratios(self) -> None:
        """
        Combinatorial test: all 5 distributions x 3 capacity ratios (alpha in {0.2, 0.5, 0.8}).
        Verifies DP feasibility, capacity respect, and exact match between 1D and 2D DP.
        """
        distributions = [
            "uncorrelated",
            "weakly_correlated",
            "strongly_correlated",
            "inverse_strongly_correlated",
            "subset_sum",
        ]
        capacity_ratios = [0.2, 0.5, 0.8]
        n_items = 15

        for dist in distributions:
            for alpha in capacity_ratios:
                with self.subTest(distribution=dist, alpha=alpha):
                    seed = SeedManager.derive_seed(42, int(alpha * 100), f"dp_grid_{dist}")
                    inst = generate_knapsack_instance(
                        n=n_items,
                        distribution=dist,
                        capacity_ratio=alpha,
                        seed=seed,
                    )

                    res_2d = solve_knapsack_dp(inst, space_optimized=False)
                    res_1d = solve_knapsack_dp(inst, space_optimized=True)

                    assert_knapsack_feasibility(self, inst, res_2d)
                    assert_knapsack_feasibility(self, inst, res_1d)

                    self.assertAlmostEqual(res_2d.total_value, res_1d.total_value, places=4)
                    self.assertEqual(res_2d.total_demand, res_1d.total_demand)
                    self.assertLessEqual(res_2d.total_demand, inst.capacity)

                    sum_demands = sum(r.demand for r in inst.requests)
                    self.assertEqual(inst.capacity, max(1, int(round(sum_demands * alpha))))

    # -------------------------------------------------------------------------
    # 2. Modified Greedy, FPTAS & BnB vs DP across All 5 Correlation Regimes
    # -------------------------------------------------------------------------
    def test_02_modified_greedy_2approx_bound_across_correlation_regimes(self) -> None:
        """
        [Contract: M1] Evaluates Modified Greedy, FPTAS (eps in {0.05, 0.1, 0.25}),
        and Branch-and-Bound vs DP across all 5 correlation regimes.
        """
        from cloud_resource_allocation.track_a.solvers import (
            solve_knapsack_fptas,
            solve_knapsack_branch_and_bound,
        )

        distributions = [
            "uncorrelated",
            "weakly_correlated",
            "strongly_correlated",
            "inverse_strongly_correlated",
            "subset_sum",
        ]
        seeds = [101, 202, 303, 404]

        for dist in distributions:
            for s in seeds:
                with self.subTest(distribution=dist, seed=s):
                    inst = generate_knapsack_instance(
                        n=20,
                        distribution=dist,
                        capacity_ratio=0.5,
                        seed=s,
                    )
                    res_dp = solve_knapsack_dp(inst)
                    res_mod = solve_knapsack_modified_greedy(inst)
                    res_bnb = solve_knapsack_branch_and_bound(inst)

                    assert_knapsack_feasibility(self, inst, res_mod)
                    assert_knapsack_feasibility(self, inst, res_bnb)
                    self.assertAlmostEqual(res_bnb.total_value, res_dp.total_value, places=4)

                    self.assertGreaterEqual(
                        res_mod.total_value + 1e-6,
                        0.5 * res_dp.total_value,
                        f"2-approximation violated for dist={dist}, seed={s}",
                    )

                    if res_dp.total_value > 0:
                        optimality_gap = (res_dp.total_value - res_mod.total_value) / res_dp.total_value
                        self.assertLessEqual(optimality_gap, 0.50 + 1e-6)

                    for eps in (0.05, 0.1, 0.25):
                        res_fptas = solve_knapsack_fptas(inst, epsilon=eps)
                        assert_knapsack_feasibility(self, inst, res_fptas)
                        self.assertGreaterEqual(
                            res_fptas.total_value + 1e-6,
                            (1.0 - eps) * res_dp.total_value,
                        )

    # -------------------------------------------------------------------------
    # 3. Fractional LP Relaxation Upper Bound across All 5 Distributions
    # -------------------------------------------------------------------------
    def test_03_fractional_lp_relaxation_upper_bound_across_distributions(self) -> None:
        """
        Verifies that Fractional Knapsack (LP relaxation) provides a valid upper bound
        (V_frac >= V_dp) across all 5 synthetic generator distributions.
        """
        distributions = [
            "uncorrelated",
            "weakly_correlated",
            "strongly_correlated",
            "inverse_strongly_correlated",
            "subset_sum",
        ]
        seeds = [51, 52, 53]

        for dist in distributions:
            for s in seeds:
                with self.subTest(distribution=dist, seed=s):
                    inst = generate_knapsack_instance(
                        n=20,
                        distribution=dist,
                        capacity_ratio=0.4,
                        seed=s,
                    )
                    res_dp = solve_knapsack_dp(inst)
                    res_frac = solve_knapsack_fractional(inst)

                    assert_fractional_feasibility(self, inst, res_frac)
                    self.assertGreaterEqual(
                        res_frac.total_value + 1e-6,
                        res_dp.total_value,
                        f"LP relaxation upper bound failed for {dist}",
                    )

    # -------------------------------------------------------------------------
    # 4. Interval DP x WIS Workload Distributions
    # -------------------------------------------------------------------------
    def test_04_interval_dp_x_workload_distributions(self) -> None:
        """
        Evaluates Interval DP across uniform, Pareto bursty, and correlated distributions.
        Verifies pairwise non-overlap and strictly positive weight selection.
        """
        distributions = ["uniform", "bursty", "correlated"]
        for dist in distributions:
            with self.subTest(distribution=dist):
                inst = generate_interval_instance(n=30, distribution=dist, seed=123)
                res_dp = solve_interval_dp(inst)

                assert_interval_feasibility(self, inst, res_dp)
                self.assertGreater(len(res_dp.selected_ids), 0)
                self.assertGreater(res_dp.total_weight, 0.0)

    # -------------------------------------------------------------------------
    # 5. Multi-Machine Interval Partitioning Depth d == Max Concurrency & DP Comparison
    # -------------------------------------------------------------------------
    def test_05_interval_partitioning_depth_equals_max_concurrency_and_dp_dominance(self) -> None:
        """
        Verifies that multi-machine interval partitioning depth d equals the maximum
        simultaneous interval concurrency (clique depth d), and that global DP optimum
        on a single machine is >= the weight of any single partitioned machine.
        """
        for s in [701, 702, 703]:
            with self.subTest(seed=s):
                inst = generate_uniform_intervals(n=25, time_horizon=60.0, max_duration=15.0, seed=s)
                concurrency_depth = compute_max_interval_concurrency(inst.jobs)
                partitioning = solve_interval_partitioning(inst)
                num_machines = len(partitioning)

                self.assertEqual(num_machines, concurrency_depth)
                assert_partitioning_validity(self, inst, partitioning)

                res_dp = solve_interval_dp(inst)
                id_to_job = {j.id: j for j in inst.jobs}
                for m_id, job_ids in partitioning.items():
                    m_weight = sum(id_to_job[jid].weight for jid in job_ids)
                    self.assertGreaterEqual(res_dp.total_weight + 1e-6, m_weight)

    # -------------------------------------------------------------------------
    # 6. CLI Subprocess Execution x SeedManager Reproducibility
    # -------------------------------------------------------------------------
    def test_06_cli_execution_x_seed_manager_reproducibility(self) -> None:
        """
        Executes CLI subcommands via subprocess with a fixed seed multiple times.
        Verifies identical JSON outputs and exit codes across invocations.
        """
        track_a_outputs = []
        for _ in range(3):
            code, stdout, stderr = run_cli([
                "track-a", "--algorithm", "dp", "--n", "12", "--capacity", "80",
                "--distribution", "strongly-correlated", "--seed", "999", "--format", "json",
            ])
            self.assertEqual(code, 0, f"CLI error: {stderr}")
            track_a_outputs.append(json.loads(stdout))

        for i in range(2):
            self.assertGreater(track_a_outputs[i]["execution_time_ns"], 0)
            clean_0 = {k: v for k, v in track_a_outputs[0].items() if k != "execution_time_ns"}
            clean_i = {k: v for k, v in track_a_outputs[i + 1].items() if k != "execution_time_ns"}
            self.assertEqual(clean_0, clean_i)

        track_b_outputs = []
        for _ in range(3):
            code, stdout, stderr = run_cli([
                "track-b", "--algorithm", "dp", "--n", "14",
                "--distribution", "bursty", "--seed", "999", "--format", "json",
            ])
            self.assertEqual(code, 0, f"CLI error: {stderr}")
            track_b_outputs.append(json.loads(stdout))

        for i in range(2):
            self.assertGreater(track_b_outputs[i]["execution_time_ns"], 0)
            clean_0 = {k: v for k, v in track_b_outputs[0].items() if k != "execution_time_ns"}
            clean_i = {k: v for k, v in track_b_outputs[i + 1].items() if k != "execution_time_ns"}
            self.assertEqual(clean_0, clean_i)

    # -------------------------------------------------------------------------
    # 7. OracleVerifier x All Workload Generators (Track A & Track B)
    # -------------------------------------------------------------------------
    def test_07_oracle_verifier_x_all_workload_generators(self) -> None:
        """
        [Contract: M1] Verifies OracleVerifier structured dict across all 5 Track A
        distributions and all 3 Track B distributions + unweighted mode.
        """
        knapsack_dists = [
            "uncorrelated",
            "weakly-correlated",
            "strongly-correlated",
            "inverse-strongly-correlated",
            "subset-sum",
        ]
        for dist in knapsack_dists:
            with self.subTest(track="A", distribution=dist):
                inst_a = generate_knapsack_instance(n=8, distribution=dist, capacity_ratio=0.5, seed=42)
                verified_a = OracleVerifier.verify_track_a(inst_a)
                assert_oracle_passed(self, verified_a)

        interval_dists = ["uniform", "bursty", "correlated"]
        for dist in interval_dists:
            with self.subTest(track="B", distribution=dist):
                inst_b = generate_interval_instance(n=8, distribution=dist, seed=42)
                verified_b = OracleVerifier.verify_track_b(inst_b)
                assert_oracle_passed(self, verified_b)

        inst_b_unw = generate_interval_instance(n=8, distribution="uniform", seed=42, unweighted=True)
        verified_b_unw = OracleVerifier.verify_track_b(inst_b_unw)
        assert_oracle_passed(self, verified_b_unw)

    # -------------------------------------------------------------------------
    # 8. Modified Greedy x Extreme Capacity Scaling
    # -------------------------------------------------------------------------
    def test_08_modified_greedy_x_extreme_capacity_scaling(self) -> None:
        """
        Evaluates Modified Greedy under extreme capacity constraints:
        alpha = 0.05 (extreme scarcity) vs alpha = 0.95 (extreme abundance).
        """
        inst_scarce = generate_knapsack_instance(n=30, distribution="uncorrelated", capacity_ratio=0.05, seed=888)
        res_dp_scarce = solve_knapsack_dp(inst_scarce)
        res_mod_scarce = solve_knapsack_modified_greedy(inst_scarce)
        assert_knapsack_feasibility(self, inst_scarce, res_mod_scarce)
        self.assertLessEqual(res_mod_scarce.total_demand, inst_scarce.capacity)
        self.assertGreaterEqual(res_mod_scarce.total_value + 1e-6, 0.5 * res_dp_scarce.total_value)

        inst_abundant = generate_knapsack_instance(n=30, distribution="uncorrelated", capacity_ratio=0.95, seed=888)
        res_dp_abundant = solve_knapsack_dp(inst_abundant)
        res_mod_abundant = solve_knapsack_modified_greedy(inst_abundant)
        assert_knapsack_feasibility(self, inst_abundant, res_mod_abundant)
        self.assertGreaterEqual(res_mod_abundant.total_value, 0.90 * res_dp_abundant.total_value)

    # -------------------------------------------------------------------------
    # 9. Interval Partitioning x Bursty Pareto Intervals (Heavy Contention)
    # -------------------------------------------------------------------------
    def test_09_interval_partitioning_x_bursty_pareto_heavy_contention(self) -> None:
        """
        Generates bursty Pareto intervals where job arrivals cluster heavily.
        Verifies partitioning allocates exact concurrency machines without collisions.
        """
        inst = generate_pareto_intervals(n=40, time_horizon=50.0, max_duration=20.0, seed=555)
        concurrency = compute_max_interval_concurrency(inst.jobs)

        partitioning = solve_interval_partitioning(inst)
        self.assertEqual(len(partitioning), concurrency)
        assert_partitioning_validity(self, inst, partitioning)
        self.assertEqual(sum(len(jids) for jids in partitioning.values()), 40)

    # -------------------------------------------------------------------------
    # 10. Cross-Track Pipeline: Knapsack Admitted VMs to Interval Scheduling
    # -------------------------------------------------------------------------
    def test_10_cross_track_knapsack_admitted_vms_to_interval_scheduling(self) -> None:
        """
        Simulates end-to-end cloud pipeline:
        Track A Knapsack admits VMs -> translated into Track B JobIntervals -> scheduled & partitioned.
        """
        inst_a = generate_knapsack_instance(n=30, distribution="weakly_correlated", capacity_ratio=0.5, seed=111)
        res_a = solve_knapsack_dp(inst_a)
        assert_knapsack_feasibility(self, inst_a, res_a)

        admitted_vms = [r for r in inst_a.requests if r.id in res_a.selected_ids]
        self.assertGreater(len(admitted_vms), 0)

        job_intervals = []
        for idx, vm in enumerate(admitted_vms):
            start_t = float((idx * 4) % 30)
            duration = float(max(2.0, vm.demand / 10.0))
            job_intervals.append(JobInterval(id=vm.id, start=start_t, finish=start_t + duration, weight=vm.value))

        inst_b = make_intervals(job_intervals)
        res_b_dp = solve_interval_dp(inst_b)
        assert_interval_feasibility(self, inst_b, res_b_dp)

        part_b = solve_interval_partitioning(inst_b)
        assert_partitioning_validity(self, inst_b, part_b)
        self.assertEqual(sum(len(jids) for jids in part_b.values()), len(admitted_vms))

    # -------------------------------------------------------------------------
    # 11. Cross-Track CLI Sequential Execution Pipeline
    # -------------------------------------------------------------------------
    def test_11_cross_track_cli_sequential_pipeline(self) -> None:
        """
        Executes CLI track-a to admit VMs, then passes admitted count into CLI track-b partitioning.
        """
        code_a, stdout_a, stderr_a = run_cli([
            "track-a", "--algorithm", "modified-greedy", "--n", "20", "--capacity", "120",
            "--distribution", "uncorrelated", "--format", "json", "--seed", "333",
        ])
        self.assertEqual(code_a, 0, f"Track A CLI failed: {stderr_a}")
        data_a = json.loads(stdout_a)
        admitted_count = len(data_a["selected_ids"])
        self.assertGreater(admitted_count, 0)

        code_b, stdout_b, stderr_b = run_cli([
            "track-b", "--algorithm", "partitioning", "--n", str(admitted_count),
            "--distribution", "uniform", "--format", "json", "--seed", "333",
        ])
        self.assertEqual(code_b, 0, f"Track B CLI failed: {stderr_b}")
        data_b = json.loads(stdout_b)
        self.assertEqual(data_b["n"], admitted_count)
        self.assertGreater(data_b["machines_required"], 0)

    # -------------------------------------------------------------------------
    # 12. Dynamic Capacity Scaling: DP Monotonicity & Runtime
    # -------------------------------------------------------------------------
    def test_12_dynamic_capacity_scaling_dp_monotonicity_and_runtime(self) -> None:
        """
        Varies capacity W across a broad range for fixed VM requests.
        Asserts optimal DP value V(W) is monotonically non-decreasing.
        """
        inst_base = generate_weakly_correlated(n=20, capacity=1000, seed=444)
        requests = inst_base.requests

        capacities = [50, 100, 200, 350, 500, 750, 1000]
        previous_value = -1.0

        for cap in capacities:
            inst = KnapsackInstance(requests=requests, capacity=cap)
            res_dp = solve_knapsack_dp(inst)
            assert_knapsack_feasibility(self, inst, res_dp)
            self.assertGreaterEqual(res_dp.total_value + 1e-6, previous_value)
            self.assertGreater(res_dp.execution_time_ns, 0)
            previous_value = res_dp.total_value

    # -------------------------------------------------------------------------
    # 13. Greedy Heuristic Ranking across Interval Distributions
    # -------------------------------------------------------------------------
    def test_13_greedy_heuristic_ranking_across_interval_distributions(self) -> None:
        """
        Compares interval dispatching heuristics (EFT, EST, SDF, MWF, Density)
        against DP across uniform, bursty, and correlated distributions.
        """
        rules = ["eft", "est", "sdf", "mwf", "density"]
        distributions = ["uniform", "bursty", "correlated"]

        for dist in distributions:
            with self.subTest(distribution=dist):
                inst = generate_interval_instance(n=30, distribution=dist, seed=666)
                res_dp = solve_interval_dp(inst)

                for r in rules:
                    res_greedy = solve_interval_greedy(inst, rule=r)
                    assert_interval_feasibility(self, inst, res_greedy)
                    self.assertGreaterEqual(res_dp.total_weight + 1e-6, res_greedy.total_weight)

                inst_unw = generate_interval_instance(n=30, distribution=dist, seed=666, unweighted=True)
                res_unw_dp = solve_interval_dp(inst_unw)
                res_unw_eft = solve_interval_greedy(inst_unw, rule="eft")
                self.assertAlmostEqual(res_unw_eft.total_weight, res_unw_dp.total_weight, places=4)

    # -------------------------------------------------------------------------
    # 14. Large-Scale Instance Feasibility, Performance & Determinism (n=100, n=1000)
    # -------------------------------------------------------------------------
    def test_14_large_scale_instance_feasibility_and_determinism(self) -> None:
        """
        [Contract: M1] Runs Track A & B solvers at n=100 (incl. solve_interval_partitioning_detailed)
        and verifies sub-second execution of est/sdf/mwf/density at n=1000.
        """
        from cloud_resource_allocation.track_b.solvers import solve_interval_partitioning_detailed

        scale_seed = 7777

        inst_a = generate_knapsack_instance(n=100, distribution="weakly_correlated", capacity_ratio=0.5, seed=scale_seed)
        res_a_dp1 = solve_knapsack_dp(inst_a)
        res_a_dp2 = solve_knapsack_dp(inst_a)
        res_a_mod = solve_knapsack_modified_greedy(inst_a)
        res_a_frac = solve_knapsack_fractional(inst_a)

        assert_knapsack_feasibility(self, inst_a, res_a_dp1)
        assert_knapsack_feasibility(self, inst_a, res_a_mod)
        assert_fractional_feasibility(self, inst_a, res_a_frac)
        self.assertEqual(res_a_dp1.selected_ids, res_a_dp2.selected_ids)
        self.assertEqual(res_a_dp1.total_value, res_a_dp2.total_value)

        inst_b = generate_interval_instance(n=100, distribution="correlated", seed=scale_seed)
        res_b_dp1 = solve_interval_dp(inst_b)
        res_b_dp2 = solve_interval_dp(inst_b)
        res_b_eft = solve_interval_greedy(inst_b, rule="eft")
        part_b = solve_interval_partitioning(inst_b)
        part_b_det = solve_interval_partitioning_detailed(inst_b)

        assert_interval_feasibility(self, inst_b, res_b_dp1)
        assert_interval_feasibility(self, inst_b, res_b_eft)
        assert_partitioning_validity(self, inst_b, part_b)
        assert_partitioning_result_validity(self, inst_b, part_b_det)
        self.assertEqual(res_b_dp1.selected_ids, res_b_dp2.selected_ids)
        self.assertEqual(res_b_dp1.total_weight, res_b_dp2.total_weight)

        # Sub-second greedy conflict-check scaling at n=1000
        inst_b_1000 = generate_uniform_intervals(n=1000, time_horizon=2000.0, max_duration=30.0, seed=scale_seed)
        t0 = time.perf_counter()
        for rule in ("est", "sdf", "mwf", "density"):
            res_g = solve_interval_greedy(inst_b_1000, rule=rule)
            assert_interval_feasibility(self, inst_b_1000, res_g)
        self.assertLess(time.perf_counter() - t0, 2.0)

    # -------------------------------------------------------------------------
    # 15. Multi-Seed Statistical Stability
    # -------------------------------------------------------------------------
    def test_15_multi_seed_statistical_stability(self) -> None:
        """
        Runs multi-seed evaluation (10 seeds) across Track A and Track B.
        Computes sample mean and standard deviation, verifying stability and reproducibility.
        """
        seeds = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

        values_a = [
            solve_knapsack_modified_greedy(
                generate_knapsack_instance(n=20, distribution="uncorrelated", capacity_ratio=0.5, seed=s)
            ).total_value
            for s in seeds
        ]
        mean_a, std_a = compute_statistics(values_a)
        self.assertGreater(mean_a, 0.0)
        self.assertGreater(std_a, 0.0)

        weights_b = [
            solve_interval_dp(generate_interval_instance(n=20, distribution="uniform", seed=s)).total_weight
            for s in seeds
        ]
        mean_b, std_b = compute_statistics(weights_b)
        self.assertGreater(mean_b, 0.0)
        self.assertGreater(std_b, 0.0)

        repeat_values_a = [
            solve_knapsack_modified_greedy(
                generate_knapsack_instance(n=20, distribution="uncorrelated", capacity_ratio=0.5, seed=s)
            ).total_value
            for s in seeds
        ]
        repeat_mean_a, repeat_std_a = compute_statistics(repeat_values_a)
        self.assertAlmostEqual(mean_a, repeat_mean_a, places=6)
        self.assertAlmostEqual(std_a, repeat_std_a, places=6)

    # -------------------------------------------------------------------------
    # 16. Benchmark -> Publication Plot Pipeline & Runner Integration
    # -------------------------------------------------------------------------
    def test_16_benchmark_to_publication_plots_pipeline(self) -> None:
        """
        [Contract: M2] Combines F7 CLI benchmark/plot + F8 scaling JSON + F9 SVG/PNG/PDF validation
        into a temporary directory (never mutating data/ or paper/figures/).
        """
        bench_json = os.path.join(PROJECT_ROOT, "data", "benchmarks", "scaling_benchmarks.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            bm_dir = os.path.join(tmpdir, "bm")
            fig_dir = os.path.join(tmpdir, "figs")

            code_bm, _, stderr_bm = run_cli([
                "benchmark", "--suite", "bruteforce", "--sizes", "5", "6",
                "--trials", "1", "--warmup", "0", "--output-dir", bm_dir,
            ])
            self.assertEqual(code_bm, 0, f"CLI benchmark failed: {stderr_bm}")
            with open(os.path.join(bm_dir, "scaling_benchmarks.json"), "r", encoding="utf-8") as f:
                bm_out = json.load(f)
            self.assertIn("metadata", bm_out)

            code_pl, _, stderr_pl = run_cli(["plot", "--input", bench_json, "--output-dir", fig_dir])
            self.assertEqual(code_pl, 0, f"CLI plot failed: {stderr_pl}")

            for stem in CANONICAL_FIGURE_STEMS:
                with open(os.path.join(fig_dir, f"{stem}.svg"), "rb") as f:
                    validate_svg_bytes(f.read(), require_rotated_y_label=True)
                with open(os.path.join(fig_dir, f"{stem}.png"), "rb") as f:
                    validate_png_bytes(f.read(), check_text_regions=True)
                with open(os.path.join(fig_dir, f"{stem}.pdf"), "rb") as f:
                    validate_pdf_bytes(f.read(), require_extgstate=True, require_dashed=True)

    # -------------------------------------------------------------------------
    # 17. Dashboard API <-> Data <-> HTML UI <-> Docs Cross-Feature Parity
    # -------------------------------------------------------------------------
    def test_17_dashboard_api_data_html_and_docs_parity(self) -> None:
        """
        [Contract: M2/M3/M4] Verifies parity across live HTTP /api/data, /figures/*.svg,
        web_dashboard/index.html JS bindings, and canonical paper/docs figure references.
        """
        with open(os.path.join(PROJECT_ROOT, "web_dashboard", "index.html"), "r", encoding="utf-8") as f:
            html_text = f.read()
        html_info = analyze_dashboard_html(html_text)
        self.assertEqual(html_info["unbalanced_errors"], [])
        self.assertIn("seeds_count", html_info["script_text"])

        with open(os.path.join(PROJECT_ROOT, "paper", "REPORT.md"), "r", encoding="utf-8") as f:
            report_text = f.read()

        with DashboardTestServer() as srv:
            st, _, raw = http_request(srv.port, "GET", "/api/data")
            self.assertEqual(st, 200)
            payload = json.loads(raw.decode("utf-8"))

            self.assertIn("seeds_count", payload["summary"]["metadata"])
            self.assertIn("track_a_significance_tests", payload["summary"])
            self.assertIn("benchmarks", payload["scaling"])

            figs = payload["figures"]
            self.assertEqual(len(figs), len(set(figs)))
            for dup in REMOVED_DUPLICATE_FIGURE_STEMS:
                self.assertNotIn(f"{dup}.svg", figs)
                self.assertNotIn(dup, report_text)

            for fig_name in figs:
                fst, _, fbody = http_request(srv.port, "GET", f"/figures/{fig_name}")
                self.assertEqual(fst, 200)
                validate_svg_bytes(fbody, require_rotated_y_label=True)


if __name__ == "__main__":
    unittest.main()
