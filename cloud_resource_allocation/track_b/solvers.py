"""
Track B: Temporal Conflict Scheduling Solvers (Weighted Interval Scheduling).
Implements exact polynomial DP (bisect p(i)), Greedy dispatching heuristics (EFT/EST/SDF/MWF/Density),
Multi-Machine Interval Partitioning, and Brute-Force Oracle.
"""

from __future__ import annotations
import bisect
import heapq
import math
import time
from typing import List, Dict, Tuple
from cloud_resource_allocation.core.models import (
    JobInterval,
    IntervalInstance,
    IntervalResult,
    PartitioningResult,
)


def _neumaier_add(s: float, c: float, v: float) -> Tuple[float, float]:
    """Neumaier compensated float64 addition returning (sum, compensation)."""
    t = s + v
    if abs(s) >= abs(v):
        c += (s - t) + v
    else:
        c += (v - t) + s
    return t, c


def _comp_gt(s1: float, c1: float, s2: float, c2: float) -> bool:
    """Returns True iff (s1 + c1) > (s2 + c2) without float64 absorption."""
    if s1 == s2:
        return c1 > c2
    if s1 > s2 and c1 >= c2:
        return True
    if s1 < s2 and c1 <= c2:
        return False
    return math.fsum((s1, c1, -s2, -c2)) > 0.0


def solve_interval_dp(instance: IntervalInstance) -> IntervalResult:
    """
    Exact Weighted Interval Scheduling Dynamic Programming Solver.

    Sorts intervals by finish time and uses binary search (bisect_right)
    to compute the compatible predecessor index p(j) in O(log n) time.
    Total time complexity is O(n log n), with full backtracking reconstruction.

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    jobs = instance.jobs
    n = len(jobs)

    if n == 0:
        elapsed = time.perf_counter_ns() - start_time
        return IntervalResult(
            selected_ids=[],
            total_weight=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    # 1. Sort jobs by finish time ascending; break ties by start time ascending
    sorted_jobs = sorted(jobs, key=lambda j: (j.finish, j.start))
    finish_times = [j.finish for j in sorted_jobs]

    # 2. Compute predecessor p(j) for each job j in 1..n (1-indexed)
    # p(j) is the 1-indexed position of the latest compatible job before j, or 0 if none
    p = [0] * (n + 1)
    for j in range(1, n + 1):
        job_start = sorted_jobs[j - 1].start
        # Search for latest job with finish <= job_start among sorted_jobs[0 .. j-2]
        # bisect_right returns count of elements <= job_start in finish_times[0 : j - 1]
        idx = bisect.bisect_right(finish_times, job_start, 0, j - 1)
        p[j] = idx

    # 3. Dynamic Programming Recurrence (Neumaier compensated):
    # OPT[j] = max(OPT[j-1], sorted_jobs[j-1].weight + OPT[p[j]])
    dp_s = [0.0] * (n + 1)
    dp_c = [0.0] * (n + 1)
    for j in range(1, n + 1):
        leave_s = dp_s[j - 1]
        leave_c = dp_c[j - 1]
        take_s, take_c = _neumaier_add(
            dp_s[p[j]], dp_c[p[j]], sorted_jobs[j - 1].weight
        )
        if _comp_gt(take_s, take_c, leave_s, leave_c):
            dp_s[j] = take_s
            dp_c[j] = take_c
        else:
            dp_s[j] = leave_s
            dp_c[j] = leave_c

    # 4. Reconstruction of optimal job set
    selected_jobs = []
    curr = n
    while curr > 0:
        take_s, take_c = _neumaier_add(
            dp_s[p[curr]], dp_c[p[curr]], sorted_jobs[curr - 1].weight
        )
        leave_s = dp_s[curr - 1]
        leave_c = dp_c[curr - 1]
        # Prefer taking job if strictly better
        if _comp_gt(take_s, take_c, leave_s, leave_c):
            selected_jobs.append(sorted_jobs[curr - 1])
            curr = p[curr]
        else:
            curr = curr - 1

    selected_jobs.reverse()
    selected_ids = [j.id for j in selected_jobs]
    total_weight = math.fsum(j.weight for j in selected_jobs)

    elapsed = time.perf_counter_ns() - start_time
    return IntervalResult(
        selected_ids=selected_ids,
        total_weight=total_weight,
        execution_time_ns=elapsed,
        is_exact=True,
    )


def _intervals_overlap(a: JobInterval, b: JobInterval) -> bool:
    """Returns True if half-open intervals [s_a, f_a) and [s_b, f_b) overlap."""
    return max(a.start, b.start) < min(a.finish, b.finish)


def solve_interval_greedy(
    instance: IntervalInstance,
    rule: str = "eft",
) -> IntervalResult:
    """
    Greedy Interval Scheduling Dispatcher.

    Supported Rules:
      - 'eft': Earliest Finish Time (provably optimal for unweighted instances)
      - 'est': Earliest Start Time
      - 'sdf': Shortest Duration First (finish - start)
      - 'mwf': Maximum Weight First
      - 'density': Maximum Weight Density First (weight / duration)

    Complexity:
      Time:  O(n log n) sorting + O(n * k) conflict checking (k <= n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    jobs = instance.jobs
    n = len(jobs)

    if n == 0:
        elapsed = time.perf_counter_ns() - start_time
        return IntervalResult(
            selected_ids=[],
            total_weight=0.0,
            execution_time_ns=elapsed,
            is_exact=False,
        )

    norm_rule = rule.lower().strip()
    if norm_rule == "eft":
        sorted_jobs = sorted(jobs, key=lambda j: (j.finish, j.start))
    elif norm_rule == "est":
        sorted_jobs = sorted(jobs, key=lambda j: (j.start, j.finish))
    elif norm_rule == "sdf":
        sorted_jobs = sorted(jobs, key=lambda j: (j.duration, j.finish))
    elif norm_rule == "mwf":
        sorted_jobs = sorted(jobs, key=lambda j: (j.weight, -j.duration), reverse=True)
    elif norm_rule == "density":
        sorted_jobs = sorted(jobs, key=lambda j: (j.density, j.weight), reverse=True)
    else:
        raise ValueError(
            f"Unknown greedy rule '{rule}'. Expected one of: 'eft', 'est', 'sdf', 'mwf', 'density'."
        )

    selected: List[JobInterval] = []

    # For EFT and EST, checking compatibility is O(1) against last_finish
    if norm_rule in ("eft", "est"):
        last_finish = float("-inf")
        for job in sorted_jobs:
            if job.start >= last_finish:
                selected.append(job)
                last_finish = job.finish
    else:
        # O(log k) binary-search conflict check on disjoint sorted starts/finishes
        starts: List[float] = []
        finishes: List[float] = []
        for job in sorted_jobs:
            pos = bisect.bisect_left(starts, job.start)
            if (pos == 0 or finishes[pos - 1] <= job.start) and (
                pos == len(starts) or job.finish <= starts[pos]
            ):
                starts.insert(pos, job.start)
                finishes.insert(pos, job.finish)
                selected.append(job)

    total_weight = math.fsum(j.weight for j in selected)
    selected_ids = [j.id for j in selected]
    elapsed = time.perf_counter_ns() - start_time
    return IntervalResult(
        selected_ids=selected_ids,
        total_weight=total_weight,
        execution_time_ns=elapsed,
        is_exact=False,
    )


def solve_interval_partitioning(instance: IntervalInstance) -> Dict[int, List[int]]:
    """
    Multi-Machine Interval Partitioning Solver.

    Schedules all intervals using the minimum number of machines such that
    no two overlapping intervals share the same machine.
    Achieves the theoretical lower bound: machines = depth d = max concurrent intervals.

    Complexity:
      Time:  O(n log n)
      Space: O(n)

    Returns:
        Dict mapping machine_id (1-indexed) to list of assigned job_ids.
    """
    jobs = instance.jobs
    if not jobs:
        return {}

    # Sort intervals by start time; break ties by finish time
    sorted_jobs = sorted(jobs, key=lambda j: (j.start, j.finish))

    # Min-heap storing tuples: (machine_last_finish, machine_id)
    heap: List[tuple[float, int]] = []
    machine_assignments: Dict[int, List[int]] = {}
    next_machine_id = 1

    for job in sorted_jobs:
        if heap and heap[0][0] <= job.start:
            # Re-use existing machine that is free
            last_fin, m_id = heapq.heappop(heap)
            machine_assignments[m_id].append(job.id)
            heapq.heappush(heap, (job.finish, m_id))
        else:
            # Allocate a new machine
            m_id = next_machine_id
            next_machine_id += 1
            machine_assignments[m_id] = [job.id]
            heapq.heappush(heap, (job.finish, m_id))

    return machine_assignments


def solve_interval_partitioning_detailed(instance: IntervalInstance) -> PartitioningResult:
    """
    Multi-Machine Interval Partitioning Solver returning full PartitioningResult metadata.

    Complexity:
      Time:  O(n log n)
      Space: O(n)
    """
    start_time = time.perf_counter_ns()
    jobs = instance.jobs
    if not jobs:
        elapsed = time.perf_counter_ns() - start_time
        return PartitioningResult(
            machines={},
            num_machines=0,
            max_concurrency=0,
            utilization=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    machines = solve_interval_partitioning(instance)
    num_machines = len(machines)
    max_concurrency = num_machines
    min_start = min(j.start for j in jobs)
    max_finish = max(j.finish for j in jobs)
    makespan = max_finish - min_start
    total_duration = math.fsum(j.duration for j in jobs)
    utilization = (
        min(1.0, total_duration / (num_machines * makespan))
        if makespan > 0 and num_machines > 0
        else 0.0
    )

    elapsed = time.perf_counter_ns() - start_time
    return PartitioningResult(
        machines=machines,
        num_machines=num_machines,
        max_concurrency=max_concurrency,
        utilization=utilization,
        execution_time_ns=elapsed,
        is_exact=True,
    )


def solve_interval_brute_force(instance: IntervalInstance) -> IntervalResult:
    """
    Exhaustive search Brute-Force Oracle for Weighted Interval Scheduling.
    Evaluates all 2^n subsets to find the global optimum.

    Constraint:
      n <= 20 (raises ValueError if n > 20).

    Complexity:
      Time:  O(n * 2^n)
      Space: O(n^2) bitmask table
    """
    start_time = time.perf_counter_ns()
    jobs = instance.jobs
    n = len(jobs)

    if n > 20:
        raise ValueError(
            f"Brute-force oracle only supports instances with n <= 20, got n={n}."
        )

    if n == 0:
        elapsed = time.perf_counter_ns() - start_time
        return IntervalResult(
            selected_ids=[],
            total_weight=0.0,
            execution_time_ns=elapsed,
            is_exact=True,
        )

    conflict_mask = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if _intervals_overlap(jobs[i], jobs[j]):
                conflict_mask[i] |= 1 << j
                conflict_mask[j] |= 1 << i

    job_weights = [j.weight for j in jobs]
    job_ids = [j.id for j in jobs]

    best_weight = 0.0
    best_ids: List[int] = []
    total_subsets = 1 << n

    for mask in range(total_subsets):
        is_valid = True
        subset_weights: List[float] = []
        m = mask
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            if mask & conflict_mask[i]:
                is_valid = False
                break
            subset_weights.append(job_weights[i])
            m ^= lsb

        if is_valid:
            subset_weight = math.fsum(subset_weights)
            if subset_weight > best_weight:
                best_weight = subset_weight
                best_ids = [job_ids[i] for i in range(n) if (mask & (1 << i))]
            elif subset_weight == best_weight and best_weight > 0:
                # Deterministic tie-breaker
                cand_ids = [job_ids[i] for i in range(n) if (mask & (1 << i))]
                if len(cand_ids) < len(best_ids) or (
                    len(cand_ids) == len(best_ids) and cand_ids < best_ids
                ):
                    best_ids = cand_ids

    elapsed = time.perf_counter_ns() - start_time
    return IntervalResult(
        selected_ids=best_ids,
        total_weight=best_weight,
        execution_time_ns=elapsed,
        is_exact=True,
    )
