"""
Track A: Spatial Capacity Packing Solvers (0/1 and Fractional Knapsack).
Implements exact DP (2D and 1D), LP relaxation, 2-approximation Modified Greedy,
heuristic greedies, and Brute-Force Oracle.
"""

from __future__ import annotations
import bisect
import math
import time
from typing import List, Optional, Tuple
from cloud_resource_allocation.core.models import (
    VMRequest,
    KnapsackInstance,
    AllocationResult,
)


def _neumaier_add(s: float, c: float, v: float) -> Tuple[float, float]:
    """Neumaier compensated float64 addition returning (sum, compensation)."""
    t = s + v
    if abs(s) >= abs(v):
        c += (s - t) + v
    else:
        c += (v - t) + s
    return t, c


def _neumaier_combine(s1: float, c1: float, s2: float, c2: float) -> Tuple[float, float]:
    """Combines two Neumaier compensated pairs (s1, c1) + (s2, c2)."""
    s, c = _neumaier_add(s1, c1, s2)
    return _neumaier_add(s, c, c2)


def _comp_gt(s1: float, c1: float, s2: float, c2: float) -> bool:
    """Returns True iff (s1 + c1) > (s2 + c2) without float64 absorption."""
    if s1 == s2:
        return c1 > c2
    if s1 > s2 and c1 >= c2:
        return True
    if s1 < s2 and c1 <= c2:
        return False
    return math.fsum((s1, c1, -s2, -c2)) > 0.0


def _knapsack_1d_row(
    requests: List[VMRequest],
    start_idx: int,
    end_idx: int,
    cap: int,
) -> Tuple[List[float], List[float]]:
    """Computes the compensated 1D DP value row over requests[start_idx:end_idx] for capacities 0..cap."""
    dp_s = [0.0] * (cap + 1)
    dp_c = [0.0] * (cap + 1)
    fsum = math.fsum
    for i in range(start_idx, end_idx):
        req = requests[i]
        w = req.demand
        if w > cap:
            continue
        v = req.value
        abs_v = abs(v)
        for c in range(cap, w - 1, -1):
            ps = dp_s[c - w]
            pc = dp_c[c - w]
            cand_s = ps + v
            if abs(ps) >= abs_v:
                cand_c = pc + ((ps - cand_s) + v)
            else:
                cand_c = pc + ((v - cand_s) + ps)
            os = dp_s[c]
            oc = dp_c[c]
            if cand_s == os:
                take = cand_c > oc
            elif cand_s > os and cand_c >= oc:
                take = True
            elif cand_s < os and cand_c <= oc:
                take = False
            else:
                take = fsum((cand_s, cand_c, -os, -oc)) > 0.0
            if take:
                dp_s[c] = cand_s
                dp_c[c] = cand_c
    return dp_s, dp_c


def _hirschberg_select(
    requests: List[VMRequest],
    l: int,
    r: int,
    cap: int,
) -> List[VMRequest]:
    """Hirschberg divide-and-conquer DP reconstruction in O(W) peak space."""
    if cap <= 0 or l >= r:
        return []
    if r - l == 1:
        req = requests[l]
        if req.demand <= cap:
            return [req]
        return []

    mid = (l + r) // 2
    left_s, left_c = _knapsack_1d_row(requests, l, mid, cap)
    right_s, right_c = _knapsack_1d_row(requests, mid, r, cap)

    best_c = cap
    best_s, best_c_comp = _neumaier_combine(
        left_s[cap], left_c[cap], right_s[0], right_c[0]
    )
    for c in range(cap - 1, -1, -1):
        cand_s, cand_c_comp = _neumaier_combine(
            left_s[c], left_c[c], right_s[cap - c], right_c[cap - c]
        )
        if _comp_gt(cand_s, cand_c_comp, best_s, best_c_comp):
            best_s = cand_s
            best_c_comp = cand_c_comp
            best_c = c

    del left_s, left_c, right_s, right_c

    if not _comp_gt(best_s, best_c_comp, 0.0, 0.0):
        return []

    return _hirschberg_select(requests, l, mid, best_c) + _hirschberg_select(
        requests, mid, r, cap - best_c
    )


def _hirschberg_knapsack(
    requests: List[VMRequest],
    l: int,
    r: int,
    cap: int,
) -> Tuple[List[int], int, float]:
    """Hirschberg divide-and-conquer DP reconstruction in O(W) peak space."""
    chosen = _hirschberg_select(requests, l, r, cap)
    return (
        [req.id for req in chosen],
        sum(req.demand for req in chosen),
        math.fsum(req.value for req in chosen),
    )


def solve_knapsack_dp(
    instance: KnapsackInstance,
    space_optimized: bool = False,
) -> AllocationResult:
    """
    Exact 0/1 Knapsack Dynamic Programming Solver.

    Complexity:
      Time:  O(n * W)
      Space: O(n * W) if space_optimized=False, O(W) if space_optimized=True.

    Args:
        instance: KnapsackInstance containing requests and host capacity.
        space_optimized: If True, uses Hirschberg 1D DP state representation in O(W) space.

    Returns:
        AllocationResult with exact selected_ids, total_demand, total_value, and execution time.
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests
    n = len(requests)

    if capacity <= 0 or n == 0:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    total_demand_all = sum(r.demand for r in requests)
    if capacity >= total_demand_all:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[r.id for r in requests],
            total_demand=total_demand_all,
            total_value=math.fsum(r.value for r in requests),
            execution_time_ns=elapsed,
            is_exact=True,
        )

    if not space_optimized:
        # Full 2D DP Table with Neumaier compensation to avoid mixed-scale absorption
        dp_s = [[0.0] * (capacity + 1)]
        dp_c = [[0.0] * (capacity + 1)]
        fsum = math.fsum

        for i in range(1, n + 1):
            req = requests[i - 1]
            w = req.demand
            v = req.value
            prev_s = dp_s[i - 1]
            prev_c = dp_c[i - 1]
            if w > capacity:
                dp_s.append(prev_s[:])
                dp_c.append(prev_c[:])
                continue
            curr_s = prev_s[:]
            curr_c = prev_c[:]
            abs_v = abs(v)
            for c in range(w, capacity + 1):
                ps = prev_s[c - w]
                pc = prev_c[c - w]
                cand_s = ps + v
                if abs(ps) >= abs_v:
                    cand_c = pc + ((ps - cand_s) + v)
                else:
                    cand_c = pc + ((v - cand_s) + ps)
                os = prev_s[c]
                oc = prev_c[c]
                if cand_s == os:
                    take = cand_c > oc
                elif cand_s > os and cand_c >= oc:
                    take = True
                elif cand_s < os and cand_c <= oc:
                    take = False
                else:
                    take = fsum((cand_s, cand_c, -os, -oc)) > 0.0
                if take:
                    curr_s[c] = cand_s
                    curr_c[c] = cand_c
            dp_s.append(curr_s)
            dp_c.append(curr_c)

        # Backtracking to reconstruct optimal subset
        selected_ids = []
        selected_vals: List[float] = []
        total_demand = 0
        curr_c = capacity
        for i in range(n, 0, -1):
            if dp_s[i][curr_c] != dp_s[i - 1][curr_c] or dp_c[i][curr_c] != dp_c[i - 1][curr_c]:
                req = requests[i - 1]
                selected_ids.append(req.id)
                selected_vals.append(req.value)
                total_demand += req.demand
                curr_c -= req.demand
        selected_ids.reverse()

        total_value = math.fsum(selected_vals)

    else:
        # True O(W) space-optimized 1D DP via Hirschberg divide-and-conquer
        selected_ids, total_demand, total_value = _hirschberg_knapsack(
            requests, 0, n, capacity
        )

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=True,
    )


def solve_knapsack_fractional(instance: KnapsackInstance) -> AllocationResult:
    """
    Exact Fractional Knapsack Solver (LP relaxation).

    Greedily selects requests by value density (value / demand) descending.
    Allows taking a fractional slice of the first item that exceeds remaining capacity.

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    # Sort by value density descending with stable sorting (preserves original order on equal density)
    sorted_requests = sorted(
        requests,
        key=lambda r: r.value / r.demand,
        reverse=True,
    )

    remaining_cap = float(capacity)
    total_demand = 0
    selected_ids = []
    fractional_allocations = {}
    selected_terms: List[float] = []

    for req in sorted_requests:
        if remaining_cap <= 0:
            break
        if req.demand <= remaining_cap:
            selected_ids.append(req.id)
            fractional_allocations[req.id] = 1.0
            selected_terms.append(req.value)
            total_demand += req.demand
            remaining_cap -= req.demand
        else:
            fraction = remaining_cap / req.demand
            selected_ids.append(req.id)
            fractional_allocations[req.id] = fraction
            selected_terms.append(fraction * req.value)
            total_demand += int(round(remaining_cap))
            remaining_cap = 0.0
            break

    total_value = math.fsum(selected_terms)

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=min(total_demand, capacity),
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=True,
        fractional_allocations=fractional_allocations,
    )


def solve_knapsack_density_greedy(instance: KnapsackInstance) -> AllocationResult:
    """
    Pure Value-Density Greedy Solver for 0/1 Knapsack.

    Sorts requests by density v_i / w_i descending and greedily includes
    items that fit into the remaining capacity.

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    sorted_requests = sorted(
        requests,
        key=lambda r: (r.value / r.demand, r.value),
        reverse=True,
    )

    remaining_cap = capacity
    selected_ids = []
    selected_vals: List[float] = []
    total_demand = 0

    for req in sorted_requests:
        if req.demand <= remaining_cap:
            selected_ids.append(req.id)
            selected_vals.append(req.value)
            total_demand += req.demand
            remaining_cap -= req.demand

    total_value = math.fsum(selected_vals)

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=False,
    )


def solve_knapsack_modified_greedy(instance: KnapsackInstance) -> AllocationResult:
    """
    Modified Greedy 2-Approximation Solver for 0/1 Knapsack.

    Compares the solution obtained by pure density greedy (V_dens) with
    the single heaviest-value item that fits in the knapsack (v_max):
        V_mod = max(V_dens, v_max)

    Guarantees:
        total_value >= 0.5 * OPT for all instances.

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    # 1. Density greedy candidate
    dens_result = solve_knapsack_density_greedy(instance)

    # 2. Maximum single item candidate fitting in capacity
    feasible_singles = [r for r in requests if r.demand <= capacity]
    best_single: Optional[VMRequest] = None
    if feasible_singles:
        best_single = max(feasible_singles, key=lambda r: r.value)

    if best_single is not None and best_single.value > dens_result.total_value:
        selected_ids = [best_single.id]
        total_demand = best_single.demand
        total_value = best_single.value
    else:
        selected_ids = dens_result.selected_ids
        total_demand = dens_result.total_demand
        total_value = dens_result.total_value

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=False,
    )


def solve_knapsack_value_greedy(instance: KnapsackInstance) -> AllocationResult:
    """
    Greedy heuristic sorting by value descending.

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    sorted_requests = sorted(requests, key=lambda r: r.value, reverse=True)
    remaining_cap = capacity
    selected_ids = []
    selected_vals: List[float] = []
    total_demand = 0

    for req in sorted_requests:
        if req.demand <= remaining_cap:
            selected_ids.append(req.id)
            selected_vals.append(req.value)
            total_demand += req.demand
            remaining_cap -= req.demand

    total_value = math.fsum(selected_vals)

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=False,
    )


def solve_knapsack_weight_greedy(instance: KnapsackInstance) -> AllocationResult:
    """
    Greedy heuristic sorting by demand ascending (maximizes number of admitted VMs).

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    sorted_requests = sorted(requests, key=lambda r: r.demand)
    remaining_cap = capacity
    selected_ids = []
    selected_vals: List[float] = []
    total_demand = 0

    for req in sorted_requests:
        if req.demand <= remaining_cap:
            selected_ids.append(req.id)
            selected_vals.append(req.value)
            total_demand += req.demand
            remaining_cap -= req.demand

    total_value = math.fsum(selected_vals)

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=False,
    )


def _profit_1d_row(
    items: List[Tuple[VMRequest, int]],
    start_idx: int,
    end_idx: int,
    max_p: int,
    inf_w: int,
) -> List[int]:
    """Computes min_weight[p] for scaled profit p in 0..max_p over items[start_idx:end_idx]."""
    min_w = [inf_w] * (max_p + 1)
    min_w[0] = 0
    curr_max_p = 0
    for i in range(start_idx, end_idx):
        req, sp = items[i]
        w = req.demand
        new_max_p = min(max_p, curr_max_p + sp)
        for p in range(new_max_p, sp - 1, -1):
            cand = min_w[p - sp] + w
            if cand < min_w[p]:
                min_w[p] = cand
        curr_max_p = new_max_p
    return min_w


def _hirschberg_profit(
    items: List[Tuple[VMRequest, int]],
    l: int,
    r: int,
    target_p: int,
    capacity: int,
) -> List[VMRequest]:
    """Hirschberg profit-indexed reconstruction in O(P') peak space."""
    if target_p <= 0 or l >= r:
        return []
    if r - l == 1:
        req, sp = items[l]
        if sp == target_p and req.demand <= capacity:
            return [req]
        return []

    mid = (l + r) // 2
    left_p_sum = min(target_p, sum(sp for _, sp in items[l:mid]))
    right_p_sum = min(target_p, sum(sp for _, sp in items[mid:r]))
    inf_w = capacity + 1

    left_w = _profit_1d_row(items, l, mid, left_p_sum, inf_w)
    right_w = _profit_1d_row(items, mid, r, right_p_sum, inf_w)

    best_lp = 0
    best_total_w = inf_w
    lp_start = max(0, target_p - right_p_sum)
    lp_end = min(target_p, left_p_sum)
    for lp in range(lp_start, lp_end + 1):
        rp = target_p - lp
        total_w = left_w[lp] + right_w[rp]
        if total_w < best_total_w:
            best_total_w = total_w
            best_lp = lp

    del left_w, right_w

    left_reqs = _hirschberg_profit(items, l, mid, best_lp, capacity)
    right_reqs = _hirschberg_profit(items, mid, r, target_p - best_lp, capacity)
    return left_reqs + right_reqs


def solve_knapsack_fptas(
    instance: KnapsackInstance,
    epsilon: float = 0.1,
) -> AllocationResult:
    """
    Fully Polynomial-Time Approximation Scheme (FPTAS) for 0/1 Knapsack.

    Guarantees total_value >= (1 - epsilon) * OPT using profit scaling
    K = (epsilon * v_max) / m over feasible items and profit-indexed 1D DP
    with Hirschberg reconstruction in O(P') space.

    Complexity:
      Time:  O(n^3 / epsilon)
      Space: O(n^2 / epsilon)
    """
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError(
            f"epsilon must be a real number (not bool), got {type(epsilon).__name__}"
        )
    eps = float(epsilon)
    if not math.isfinite(eps) or not (0.0 < eps < 1.0):
        raise ValueError(f"epsilon must be finite and in (0, 1), got {epsilon}")

    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    feasible = [r for r in requests if r.demand <= capacity]
    if not feasible:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    total_dem_feas = sum(r.demand for r in feasible)
    if total_dem_feas <= capacity:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[r.id for r in feasible],
            total_demand=total_dem_feas,
            total_value=math.fsum(r.value for r in feasible),
            execution_time_ns=elapsed,
            is_exact=False,
        )

    m = len(feasible)
    v_max = max(r.value for r in feasible)
    ratio = m / eps

    active: List[Tuple[VMRequest, int]] = []
    for r in feasible:
        # Normalize by v_max before scaling by m / eps to prevent subnormal underflow of (eps * v_max) / m
        sp = int(math.floor((r.value / v_max) * ratio))
        if sp > 0:
            active.append((r, sp))

    total_scaled_p = sum(sp for _, sp in active)
    inf_w = capacity + 1
    min_w = _profit_1d_row(active, 0, len(active), total_scaled_p, inf_w)

    target_p = 0
    for p in range(total_scaled_p, 0, -1):
        if min_w[p] <= capacity:
            target_p = p
            break
    del min_w

    selected_reqs = _hirschberg_profit(active, 0, len(active), target_p, capacity)
    selected_ids = [r.id for r in selected_reqs]
    total_demand = sum(r.demand for r in selected_reqs)
    total_value = math.fsum(r.value for r in selected_reqs)

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=False,
    )


def solve_knapsack_branch_and_bound(instance: KnapsackInstance) -> AllocationResult:
    """
    Exact Branch-and-Bound solver for 0/1 Knapsack using LP-relaxation upper bounds.

    Uses deterministic density sorting, Modified Greedy initial lower bound,
    O(log m) prefix-sum LP relaxation upper bounds via bisect_right, and
    iterative DFS without recursion-depth limits. Handles arbitrary large capacities.
    """
    start_time = time.perf_counter_ns()
    capacity = instance.capacity
    requests = instance.requests

    if capacity <= 0 or not requests:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    feasible = [(idx, r) for idx, r in enumerate(requests) if r.demand <= capacity]
    if not feasible:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    total_dem_feas = sum(r.demand for _, r in feasible)
    if total_dem_feas <= capacity:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[r.id for _, r in feasible],
            total_demand=total_dem_feas,
            total_value=math.fsum(r.value for _, r in feasible),
            execution_time_ns=elapsed,
            is_exact=True,
        )

    sorted_items = sorted(
        feasible,
        key=lambda pair: (-pair[1].value / pair[1].demand, -pair[1].value, pair[1].demand, pair[1].id),
    )
    m = len(sorted_items)
    orig_indices = [pair[0] for pair in sorted_items]
    weights = [pair[1].demand for pair in sorted_items]
    values = [pair[1].value for pair in sorted_items]
    densities = [pair[1].value / pair[1].demand for pair in sorted_items]

    # Initial lower bound via Modified Greedy over feasible items (Neumaier compensated)
    g_w = 0
    g_s = 0.0
    g_c = 0.0
    g_mask = 0
    best_single_idx = 0
    for i in range(m):
        if values[i] > values[best_single_idx]:
            best_single_idx = i
        if g_w + weights[i] <= capacity:
            g_w += weights[i]
            g_s, g_c = _neumaier_add(g_s, g_c, values[i])
            g_mask |= 1 << i

    if _comp_gt(values[best_single_idx], 0.0, g_s, g_c):
        best_s = values[best_single_idx]
        best_c = 0.0
        best_mask = 1 << best_single_idx
    else:
        best_s = g_s
        best_c = g_c
        best_mask = g_mask

    # Prefix sums for O(log m) fractional LP upper bound (Neumaier compensated)
    prefix_w = [0] * (m + 1)
    prefix_vs = [0.0] * (m + 1)
    prefix_vc = [0.0] * (m + 1)
    for i in range(m):
        prefix_w[i + 1] = prefix_w[i] + weights[i]
        prefix_vs[i + 1], prefix_vc[i + 1] = _neumaier_add(
            prefix_vs[i], prefix_vc[i], values[i]
        )

    def upper_bound(idx: int, cw: int, cv_s: float, cv_c: float) -> Tuple[float, float]:
        rem = capacity - cw
        if rem <= 0 or idx >= m:
            return cv_s, cv_c
        target_w = prefix_w[idx] + rem
        if target_w >= prefix_w[m]:
            slice_s, slice_c = _neumaier_combine(
                prefix_vs[m], prefix_vc[m], -prefix_vs[idx], -prefix_vc[idx]
            )
            return _neumaier_combine(cv_s, cv_c, slice_s, slice_c)
        k = bisect.bisect_right(prefix_w, target_w, idx, m + 1) - 1
        leftover = target_w - prefix_w[k]
        slice_s, slice_c = _neumaier_combine(
            prefix_vs[k], prefix_vc[k], -prefix_vs[idx], -prefix_vc[idx]
        )
        ub_s, ub_c = _neumaier_combine(cv_s, cv_c, slice_s, slice_c)
        if leftover > 0:
            ub_s, ub_c = _neumaier_add(ub_s, ub_c, leftover * densities[k])
        return ub_s, ub_c

    root_ub_s, root_ub_c = upper_bound(0, 0, 0.0, 0.0)
    if _comp_gt(root_ub_s, root_ub_c, best_s, best_c):
        stack: List[Tuple[int, int, float, float, int]] = [(0, 0, 0.0, 0.0, 0)]
        while stack:
            idx, cw, cv_s, cv_c, mask = stack.pop()
            if _comp_gt(cv_s, cv_c, best_s, best_c):
                best_s = cv_s
                best_c = cv_c
                best_mask = mask
                if not _comp_gt(root_ub_s, root_ub_c, best_s, best_c):
                    break
            if idx >= m:
                continue

            tol = 1e-12 * max(1.0, abs(best_s))
            ub_s, ub_c = upper_bound(idx, cw, cv_s, cv_c)
            if math.fsum((ub_s, ub_c, -best_s, -best_c)) <= -tol:
                continue

            # Push exclude branch first so include (higher density) is popped first
            if idx + 1 < m:
                excl_s, excl_c = upper_bound(idx + 1, cw, cv_s, cv_c)
                if math.fsum((excl_s, excl_c, -best_s, -best_c)) > -tol:
                    stack.append((idx + 1, cw, cv_s, cv_c, mask))

            nw = cw + weights[idx]
            if nw <= capacity:
                nv_s, nv_c = _neumaier_add(cv_s, cv_c, values[idx])
                nmask = mask | (1 << idx)
                if _comp_gt(nv_s, nv_c, best_s, best_c):
                    best_s = nv_s
                    best_c = nv_c
                    best_mask = nmask
                    if not _comp_gt(root_ub_s, root_ub_c, best_s, best_c):
                        break
                if idx + 1 < m:
                    stack.append((idx + 1, nw, nv_s, nv_c, nmask))

    chosen_orig = sorted(orig_indices[i] for i in range(m) if (best_mask & (1 << i)))
    selected_ids = [requests[idx].id for idx in chosen_orig]
    total_demand = sum(requests[idx].demand for idx in chosen_orig)
    total_value = math.fsum(requests[idx].value for idx in chosen_orig)

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=selected_ids,
        total_demand=total_demand,
        total_value=total_value,
        execution_time_ns=elapsed,
        is_exact=True,
    )


def solve_knapsack_brute_force(instance: KnapsackInstance) -> AllocationResult:
    """
    Exhaustive search Brute-Force Oracle for 0/1 Knapsack.
    Evaluates all 2^n subsets to find the global optimum.

    Constraint:
      n <= 20 (raises ValueError if n > 20).

    Complexity:
      Time:  O(n * 2^n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    requests = instance.requests
    n = len(requests)
    capacity = instance.capacity

    if n > 20:
        raise ValueError(
            f"Brute-force oracle only supports instances with n <= 20, got n={n}."
        )

    if capacity <= 0 or n == 0:
        elapsed = time.perf_counter_ns() - start_time
        return AllocationResult(
            selected_ids=[],
            total_demand=0,
            total_value=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    best_value = 0.0
    best_demand = 0
    best_ids: List[int] = []

    # Iterate through all 2^n binary masks
    total_subsets = 1 << n
    for mask in range(total_subsets):
        curr_demand = 0
        subset_vals: List[float] = []
        subset_ids = []
        is_feasible = True

        for i in range(n):
            if mask & (1 << i):
                req = requests[i]
                curr_demand += req.demand
                if curr_demand > capacity:
                    is_feasible = False
                    break
                subset_vals.append(req.value)
                subset_ids.append(req.id)

        if is_feasible:
            curr_value = math.fsum(subset_vals)
            if curr_value > best_value:
                best_value = curr_value
                best_demand = curr_demand
                best_ids = subset_ids
            elif curr_value == best_value and best_value > 0:
                # Deterministic tie-breaker: fewer items or lexicographical ids
                if len(subset_ids) < len(best_ids) or (
                    len(subset_ids) == len(best_ids) and subset_ids < best_ids
                ):
                    best_demand = curr_demand
                    best_ids = subset_ids

    elapsed = time.perf_counter_ns() - start_time
    return AllocationResult(
        selected_ids=best_ids,
        total_demand=best_demand,
        total_value=best_value,
        execution_time_ns=elapsed,
        is_exact=True,
    )
