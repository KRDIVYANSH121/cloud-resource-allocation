"""
Oracle Verifier Infrastructure.
Provides automated ground-truth equivalence verification between
Dynamic Programming solvers and Brute-Force oracles on small instances (n <= 20).
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
from cloud_resource_allocation.core.models import (
    VMRequest,
    KnapsackInstance,
    JobInterval,
    IntervalInstance,
    AllocationResult,
    IntervalResult,
    PartitioningResult,
)
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_dp,
    solve_knapsack_brute_force,
    solve_knapsack_modified_greedy,
    solve_knapsack_density_greedy,
    solve_knapsack_value_greedy,
    solve_knapsack_weight_greedy,
    solve_knapsack_fractional,
    solve_knapsack_fptas,
    solve_knapsack_branch_and_bound,
)
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_dp,
    solve_interval_brute_force,
    solve_interval_greedy,
    solve_interval_partitioning,
    solve_interval_partitioning_detailed,
    _intervals_overlap,
)


class OracleVerifier:
    """Verifies algorithmic correctness against exact brute-force oracles and mathematical invariants."""

    @staticmethod
    def _check_allocation_result(
        solver_name: str,
        res: AllocationResult,
        instance: KnapsackInstance,
        id_map: Dict[int, VMRequest],
        tolerance: float,
        errors: List[str],
    ) -> bool:
        ok = True
        if len(res.selected_ids) != len(set(res.selected_ids)):
            errors.append(f"{solver_name}: duplicate IDs in selected_ids {res.selected_ids}")
            ok = False

        unknown = [rid for rid in res.selected_ids if rid not in id_map]
        if unknown:
            errors.append(f"{solver_name}: unknown request IDs {unknown}")
            return False

        demand_sum = sum(id_map[rid].demand for rid in res.selected_ids)
        value_sum = math.fsum(id_map[rid].value for rid in res.selected_ids)

        if res.total_demand != demand_sum:
            errors.append(
                f"{solver_name}: total_demand {res.total_demand} != recomputed sum {demand_sum}"
            )
            ok = False
        if abs(res.total_value - value_sum) > tolerance:
            errors.append(
                f"{solver_name}: total_value {res.total_value:.6f} != recomputed sum {value_sum:.6f}"
            )
            ok = False
        if res.total_demand > instance.capacity:
            errors.append(
                f"{solver_name}: total_demand {res.total_demand} exceeds capacity {instance.capacity}"
            )
            ok = False
        return ok

    @staticmethod
    def _check_interval_result(
        solver_name: str,
        res: IntervalResult,
        id_map: Dict[int, JobInterval],
        tolerance: float,
        errors: List[str],
    ) -> bool:
        ok = True
        if len(res.selected_ids) != len(set(res.selected_ids)):
            errors.append(f"{solver_name}: duplicate IDs in selected_ids {res.selected_ids}")
            ok = False

        unknown = [jid for jid in res.selected_ids if jid not in id_map]
        if unknown:
            errors.append(f"{solver_name}: unknown job IDs {unknown}")
            return False

        selected_jobs = [id_map[jid] for jid in res.selected_ids]
        weight_sum = math.fsum(j.weight for j in selected_jobs)
        if abs(res.total_weight - weight_sum) > tolerance:
            errors.append(
                f"{solver_name}: total_weight {res.total_weight:.6f} != recomputed sum {weight_sum:.6f}"
            )
            ok = False

        k = len(selected_jobs)
        for i in range(k):
            for j in range(i + 1, k):
                if _intervals_overlap(selected_jobs[i], selected_jobs[j]):
                    errors.append(
                        f"{solver_name}: overlapping selected jobs {selected_jobs[i]} and {selected_jobs[j]}"
                    )
                    ok = False
                    break
        return ok

    @staticmethod
    def _compute_max_concurrency(jobs: List[JobInterval]) -> int:
        if not jobs:
            return 0
        events: List[Tuple[float, int]] = []
        for j in jobs:
            events.append((j.start, 1))
            events.append((j.finish, -1))
        # Finish (-1) comes before start (+1) at equal timestamps (half-open intervals)
        events.sort(key=lambda ev: (ev[0], ev[1]))
        curr = 0
        max_conc = 0
        for _, delta in events:
            curr += delta
            if curr > max_conc:
                max_conc = curr
        return max_conc

    @classmethod
    def verify_track_a(
        cls,
        instance: KnapsackInstance,
        tolerance: float = 1e-6,
        raise_on_failure: bool = False,
    ) -> Dict[str, Any]:
        """
        Verifies Track A solvers against the brute-force oracle and checks core invariants:
        - selected_ids uniqueness & membership, recomputed demand/value sums, capacity feasibility.
        - Exact equivalence with Brute Force for dp_2d, dp_1d, branch_and_bound.
        - FPTAS (epsilon=0.1) satisfies (1 - epsilon) * OPT <= val <= OPT.
        - Modified Greedy satisfies 0.5 * OPT <= val <= OPT.
        - Density, Value, Weight greedies satisfy val <= OPT.
        - Fractional LP satisfies 0 <= x_i <= 1, capacity & value sums, and V_frac >= OPT.

        Returns:
            Dict with keys {"passed": bool, "errors": List[str], "details": Dict[str, Any]}.
        """
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise TypeError(
                f"tolerance must be a real number (not bool), got {type(tolerance).__name__}"
            )
        tol = float(tolerance)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tolerance must be finite and non-negative, got {tolerance}")
        tolerance = tol

        n = instance.n
        if n > 20:
            raise ValueError(
                f"Oracle verification requires n <= 20 for brute-force execution, got n={n}"
            )

        errors: List[str] = []
        id_map = {r.id: r for r in instance.requests}

        bf_result = solve_knapsack_brute_force(instance)
        dp_2d = solve_knapsack_dp(instance, space_optimized=False)
        dp_1d = solve_knapsack_dp(instance, space_optimized=True)
        bnb_result = solve_knapsack_branch_and_bound(instance)
        fptas_eps = 0.1
        fptas_result = solve_knapsack_fptas(instance, epsilon=fptas_eps)
        mod_result = solve_knapsack_modified_greedy(instance)
        dens_result = solve_knapsack_density_greedy(instance)
        val_result = solve_knapsack_value_greedy(instance)
        wt_result = solve_knapsack_weight_greedy(instance)
        frac_result = solve_knapsack_fractional(instance)

        checks: Dict[str, bool] = {}

        # Brute-force baseline structural check
        bf_ok = cls._check_allocation_result("brute_force", bf_result, instance, id_map, tolerance, errors)
        if not bf_result.is_exact:
            errors.append("brute_force: is_exact must be True")
            bf_ok = False
        checks["brute_force"] = bf_ok

        opt_val = bf_result.total_value

        # Exact solvers
        for name, res in (
            ("dp_2d", dp_2d),
            ("dp_1d", dp_1d),
            ("branch_and_bound", bnb_result),
        ):
            ok = cls._check_allocation_result(name, res, instance, id_map, tolerance, errors)
            if not res.is_exact:
                errors.append(f"{name}: is_exact must be True")
                ok = False
            if abs(res.total_value - opt_val) > tolerance:
                errors.append(
                    f"{name}: value {res.total_value:.6f} != BF value {opt_val:.6f}"
                )
                ok = False
            checks[name] = ok

        # FPTAS check
        fptas_ok = cls._check_allocation_result("fptas", fptas_result, instance, id_map, tolerance, errors)
        if fptas_result.is_exact:
            errors.append("fptas: is_exact must be False")
            fptas_ok = False
        if fptas_result.total_value > opt_val + tolerance:
            errors.append(
                f"fptas: value {fptas_result.total_value:.6f} exceeds OPT {opt_val:.6f}"
            )
            fptas_ok = False
        if opt_val > 0 and fptas_result.total_value < (1.0 - fptas_eps) * opt_val - tolerance:
            errors.append(
                f"fptas: value {fptas_result.total_value:.6f} < (1-{fptas_eps})*OPT {(1.0 - fptas_eps) * opt_val:.6f}"
            )
            fptas_ok = False
        checks["fptas"] = fptas_ok

        # Modified Greedy 2-approximation check
        mod_ok = cls._check_allocation_result("modified_greedy", mod_result, instance, id_map, tolerance, errors)
        if mod_result.total_value > opt_val + tolerance:
            errors.append(
                f"modified_greedy: value {mod_result.total_value:.6f} exceeds OPT {opt_val:.6f}"
            )
            mod_ok = False
        if opt_val > 0 and mod_result.total_value < 0.5 * opt_val - tolerance:
            errors.append(
                f"modified_greedy: value {mod_result.total_value:.6f} < 0.5*OPT {0.5 * opt_val:.6f}"
            )
            mod_ok = False
        checks["modified_greedy"] = mod_ok

        # Pure heuristics <= OPT
        for name, res in (
            ("density_greedy", dens_result),
            ("value_greedy", val_result),
            ("weight_greedy", wt_result),
        ):
            ok = cls._check_allocation_result(name, res, instance, id_map, tolerance, errors)
            if res.total_value > opt_val + tolerance:
                errors.append(f"{name}: value {res.total_value:.6f} exceeds OPT {opt_val:.6f}")
                ok = False
            checks[name] = ok

        # Fractional LP check
        frac_ok = True
        if len(frac_result.selected_ids) != len(set(frac_result.selected_ids)):
            errors.append(f"fractional: duplicate IDs in selected_ids {frac_result.selected_ids}")
            frac_ok = False
        unknown_sel = [rid for rid in frac_result.selected_ids if rid not in id_map]
        if unknown_sel:
            errors.append(f"fractional: unknown selected IDs {unknown_sel}")
            frac_ok = False

        frac_alloc = frac_result.fractional_allocations
        unknown_alloc = [rid for rid in frac_alloc if rid not in id_map]
        if unknown_alloc:
            errors.append(f"fractional: unknown allocation IDs {unknown_alloc}")
            frac_ok = False
        else:
            for rid, fval in frac_alloc.items():
                if not (-tolerance <= fval <= 1.0 + tolerance):
                    errors.append(f"fractional: allocation for id={rid} out of [0, 1]: {fval}")
                    frac_ok = False
            frac_dem = math.fsum(fval * id_map[rid].demand for rid, fval in frac_alloc.items())
            frac_val = math.fsum(fval * id_map[rid].value for rid, fval in frac_alloc.items())
            if frac_dem > instance.capacity + tolerance:
                errors.append(
                    f"fractional: fractional demand sum {frac_dem:.6f} exceeds capacity {instance.capacity}"
                )
                frac_ok = False
            if abs(frac_val - frac_result.total_value) > tolerance:
                errors.append(
                    f"fractional: total_value {frac_result.total_value:.6f} != recomputed {frac_val:.6f}"
                )
                frac_ok = False
            if frac_result.total_demand > instance.capacity:
                errors.append(
                    f"fractional: total_demand {frac_result.total_demand} exceeds capacity {instance.capacity}"
                )
                frac_ok = False
            if abs(frac_result.total_demand - frac_dem) > tolerance:
                errors.append(
                    f"fractional: total_demand {frac_result.total_demand} != fractional demand sum {frac_dem:.6f}"
                )
                frac_ok = False
        if frac_result.total_value < opt_val - tolerance:
            errors.append(
                f"fractional: LP value {frac_result.total_value:.6f} < 0/1 OPT {opt_val:.6f}"
            )
            frac_ok = False
        checks["fractional"] = frac_ok

        passed = len(errors) == 0
        details: Dict[str, Any] = {
            "n": n,
            "capacity": instance.capacity,
            "opt_value": opt_val,
            "values": {
                "brute_force": bf_result.total_value,
                "dp_2d": dp_2d.total_value,
                "dp_1d": dp_1d.total_value,
                "branch_and_bound": bnb_result.total_value,
                "fptas": fptas_result.total_value,
                "modified_greedy": mod_result.total_value,
                "density_greedy": dens_result.total_value,
                "value_greedy": val_result.total_value,
                "weight_greedy": wt_result.total_value,
                "fractional": frac_result.total_value,
            },
            "checks": checks,
        }

        if raise_on_failure and not passed:
            raise AssertionError("; ".join(errors))

        return {"passed": passed, "errors": errors, "details": details}

    @classmethod
    def verify_track_b(
        cls,
        instance: IntervalInstance,
        tolerance: float = 1e-6,
        raise_on_failure: bool = False,
    ) -> Dict[str, Any]:
        """
        Verifies Track B solvers against the brute-force oracle and checks core invariants:
        - selected_ids uniqueness & membership, recomputed weight sum, pairwise non-overlap.
        - Exact equivalence between DP and Brute Force.
        - All 5 greedy rules (eft, est, sdf, mwf, density) valid and <= OPT.
        - Unweighted EFT matches DP weight and cardinality.
        - Interval partitioning & detailed wrapper cover all jobs once, non-overlapping per machine,
          with num_machines == max_concurrency and utilization in [0, 1].

        Returns:
            Dict with keys {"passed": bool, "errors": List[str], "details": Dict[str, Any]}.
        """
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise TypeError(
                f"tolerance must be a real number (not bool), got {type(tolerance).__name__}"
            )
        tol = float(tolerance)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tolerance must be finite and non-negative, got {tolerance}")
        tolerance = tol

        n = instance.n
        if n > 20:
            raise ValueError(
                f"Oracle verification requires n <= 20 for brute-force execution, got n={n}"
            )

        errors: List[str] = []
        id_map = {j.id: j for j in instance.jobs}

        bf_result = solve_interval_brute_force(instance)
        dp_result = solve_interval_dp(instance)

        checks: Dict[str, bool] = {}

        bf_ok = cls._check_interval_result("brute_force", bf_result, id_map, tolerance, errors)
        if not bf_result.is_exact:
            errors.append("brute_force: is_exact must be True")
            bf_ok = False
        checks["brute_force"] = bf_ok

        dp_ok = cls._check_interval_result("dp", dp_result, id_map, tolerance, errors)
        if not dp_result.is_exact:
            errors.append("dp: is_exact must be True")
            dp_ok = False
        if abs(dp_result.total_weight - bf_result.total_weight) > tolerance:
            errors.append(
                f"dp: total_weight {dp_result.total_weight:.6f} != BF weight {bf_result.total_weight:.6f}"
            )
            dp_ok = False
        checks["dp"] = dp_ok

        opt_weight = bf_result.total_weight
        greedy_weights: Dict[str, float] = {}
        eft_result: Optional[IntervalResult] = None

        for rule in ("eft", "est", "sdf", "mwf", "density"):
            g_res = solve_interval_greedy(instance, rule=rule)
            if rule == "eft":
                eft_result = g_res
            greedy_weights[rule] = g_res.total_weight
            g_ok = cls._check_interval_result(f"greedy_{rule}", g_res, id_map, tolerance, errors)
            if g_res.is_exact:
                errors.append(f"greedy_{rule}: is_exact must be False")
                g_ok = False
            if g_res.total_weight > opt_weight + tolerance:
                errors.append(
                    f"greedy_{rule}: total_weight {g_res.total_weight:.6f} exceeds OPT {opt_weight:.6f}"
                )
                g_ok = False
            checks[f"greedy_{rule}"] = g_ok

        if instance.jobs:
            w0 = instance.jobs[0].weight
            weight_tol = min(1e-12 * abs(w0), tolerance * 1e-3)
            is_unweighted = all(
                abs(j.weight - w0) <= weight_tol for j in instance.jobs
            )
        else:
            is_unweighted = False
        if is_unweighted and eft_result is not None:
            unw_ok = True
            if abs(eft_result.total_weight - dp_result.total_weight) > tolerance:
                errors.append(
                    f"unweighted_eft: weight {eft_result.total_weight:.6f} != DP weight {dp_result.total_weight:.6f}"
                )
                unw_ok = False
            if len(eft_result.selected_ids) != len(dp_result.selected_ids):
                errors.append(
                    f"unweighted_eft: count {len(eft_result.selected_ids)} != DP count {len(dp_result.selected_ids)}"
                )
                unw_ok = False
            checks["unweighted_eft"] = unw_ok

        # Partitioning & detailed wrapper checks
        max_conc = cls._compute_max_concurrency(instance.jobs)
        part_machines = solve_interval_partitioning(instance)
        part_det = solve_interval_partitioning_detailed(instance)

        def _check_machines(name: str, machines: Dict[int, List[int]]) -> bool:
            ok = True
            assigned: List[int] = []
            for m_id, jids in machines.items():
                assigned.extend(jids)
                unknown = [jid for jid in jids if jid not in id_map]
                if unknown:
                    errors.append(f"{name}: machine {m_id} has unknown job IDs {unknown}")
                    ok = False
                    continue
                m_jobs = [id_map[jid] for jid in jids]
                k = len(m_jobs)
                for i in range(k):
                    for j in range(i + 1, k):
                        if _intervals_overlap(m_jobs[i], m_jobs[j]):
                            errors.append(
                                f"{name}: machine {m_id} has overlapping jobs {m_jobs[i]} and {m_jobs[j]}"
                            )
                            ok = False
                            break
            if len(assigned) != len(set(assigned)):
                errors.append(f"{name}: duplicate job assignments across machines")
                ok = False
            if set(assigned) != set(id_map.keys()):
                errors.append(f"{name}: assigned jobs do not cover all instance jobs")
                ok = False
            if len(machines) != max_conc:
                errors.append(
                    f"{name}: machine count {len(machines)} != max_concurrency {max_conc}"
                )
                ok = False
            return ok

        part_ok = _check_machines("partitioning", part_machines)
        checks["partitioning"] = part_ok

        part_det_ok = _check_machines("partitioning_detailed", part_det.machines)
        if part_det.num_machines != max_conc:
            errors.append(
                f"partitioning_detailed: num_machines {part_det.num_machines} != max_concurrency {max_conc}"
            )
            part_det_ok = False
        if part_det.max_concurrency != max_conc:
            errors.append(
                f"partitioning_detailed: max_concurrency {part_det.max_concurrency} != expected {max_conc}"
            )
            part_det_ok = False
        if not (-tolerance <= part_det.utilization <= 1.0 + tolerance):
            errors.append(
                f"partitioning_detailed: utilization {part_det.utilization} out of [0, 1]"
            )
            part_det_ok = False
        if n == 0 and part_det.utilization != 0.0:
            errors.append(
                f"partitioning_detailed: empty instance utilization {part_det.utilization} != 0.0"
            )
            part_det_ok = False
        checks["partitioning_detailed"] = part_det_ok

        passed = len(errors) == 0
        details: Dict[str, Any] = {
            "n": n,
            "is_unweighted": is_unweighted,
            "opt_weight": opt_weight,
            "bf_weight": bf_result.total_weight,
            "dp_weight": dp_result.total_weight,
            "greedy_weights": greedy_weights,
            "max_concurrency": max_conc,
            "partitioning_machines": len(part_machines),
            "partitioning_utilization": part_det.utilization,
            "checks": checks,
        }

        if raise_on_failure and not passed:
            raise AssertionError("; ".join(errors))

        return {"passed": passed, "errors": errors, "details": details}
