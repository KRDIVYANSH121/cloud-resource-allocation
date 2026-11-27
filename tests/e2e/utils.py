"""
E2E Test Utilities for Cloud Resource Allocation.
Provides path management, CLI/script invocation wrappers, synthetic test fixtures,
strict invariant verification helpers, live HTTP dashboard server/client helpers,
and pure-Python SVG/PNG/PDF/HTML validators.

Strictly opaque-box: imports only public package APIs and Python standard library.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import struct
import subprocess
import sys
import threading
import unittest
import xml.etree.ElementTree as ET
import zlib
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Ensure project root is available in sys.path
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Safely import core models
try:
    from cloud_resource_allocation.core.models import (
        VMRequest,
        KnapsackInstance,
        AllocationResult,
        JobInterval,
        IntervalInstance,
        IntervalResult,
    )
except ImportError:
    VMRequest = None
    KnapsackInstance = None
    AllocationResult = None
    JobInterval = None
    IntervalInstance = None
    IntervalResult = None


REMOVED_DUPLICATE_FIGURE_STEMS: Tuple[str, ...] = (
    "fig1_scaling_knapsack",
    "fig2_scaling_interval",
    "fig3_curve_fits",
    "fig4_track_a_correlation_gaps",
    "fig5_track_a_capacity_scaling",
    "fig6_track_b_match_rates",
)

CANONICAL_FIGURE_STEMS: Tuple[str, ...] = (
    "fig1_runtime_scaling_bruteforce",
    "fig2_runtime_scaling_dp_greedy",
    "fig3_dp_scaling_vs_W",
    "fig4_optimality_gap_distributions",
    "fig5_capacity_scaling_alpha",
    "fig6_runtime_vs_quality_pareto",
)


def get_python_executable() -> str:
    """
    Returns the path to a functional Python executable.
    Checks sys.executable first, then common Windows installation paths.
    """
    if sys.executable and os.path.exists(sys.executable):
        return sys.executable

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        candidate = os.path.join(
            local_app_data, "Programs", "Python", "Python312", "python.exe"
        )
        if os.path.exists(candidate):
            return candidate

    return "python"


def run_cli(args: List[str], timeout: float = 25.0) -> Tuple[int, str, str]:
    """
    Executes the cloud_resource_allocation CLI module via subprocess.
    Returns (returncode, stdout, stderr).
    """
    py_exe = get_python_executable()
    cmd = [py_exe, "-m", "cloud_resource_allocation.cli"] + args
    env = os.environ.copy()
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_python_module(
    module_name: str, args: List[str], timeout: float = 45.0
) -> Tuple[int, str, str]:
    """Executes `python -m <module_name> ...` in PROJECT_ROOT."""
    py_exe = get_python_executable()
    cmd = [py_exe, "-m", module_name] + args
    env = os.environ.copy()
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_python_script(
    rel_script_path: str, args: List[str], timeout: float = 45.0
) -> Tuple[int, str, str]:
    """Executes a repository Python script in PROJECT_ROOT."""
    py_exe = get_python_executable()
    script_path = os.path.join(PROJECT_ROOT, rel_script_path)
    cmd = [py_exe, script_path] + args
    env = os.environ.copy()
    env["PYTHONPATH"] = PROJECT_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr


# ---------------------------------------------------------
# Test Fixture Factories
# ---------------------------------------------------------


def make_vm(id: int, demand: int, value: float) -> VMRequest:
    """Constructs a VMRequest object."""
    from cloud_resource_allocation.core.models import VMRequest
    return VMRequest(id=id, demand=demand, value=float(value))


def make_knapsack(requests: List[VMRequest], capacity: int) -> KnapsackInstance:
    """Constructs a KnapsackInstance."""
    from cloud_resource_allocation.core.models import KnapsackInstance
    return KnapsackInstance(requests=requests, capacity=capacity)


def make_job(id: int, start: float, finish: float, weight: float) -> JobInterval:
    """Constructs a JobInterval."""
    from cloud_resource_allocation.core.models import JobInterval
    return JobInterval(id=id, start=float(start), finish=float(finish), weight=float(weight))


def make_intervals(jobs: List[JobInterval]) -> IntervalInstance:
    """Constructs an IntervalInstance."""
    from cloud_resource_allocation.core.models import IntervalInstance
    return IntervalInstance(jobs=jobs)


def create_deterministic_knapsack(n: int, capacity: int, seed: int = 42) -> KnapsackInstance:
    """Creates a deterministic synthetic knapsack instance for tests."""
    from cloud_resource_allocation.core.seed_manager import SeedManager
    from cloud_resource_allocation.core.models import VMRequest, KnapsackInstance

    rng = SeedManager.get_rng(seed)
    requests = []
    for i in range(1, n + 1):
        demand = rng.randint(1, max(1, capacity // 2))
        value = round(rng.uniform(10.0, 100.0), 2)
        requests.append(VMRequest(id=i, demand=demand, value=value))
    return KnapsackInstance(requests=requests, capacity=capacity)


def create_deterministic_intervals(
    n: int, max_time: float = 50.0, seed: int = 42
) -> IntervalInstance:
    """Creates a deterministic synthetic interval instance for tests."""
    from cloud_resource_allocation.core.seed_manager import SeedManager
    from cloud_resource_allocation.core.models import JobInterval, IntervalInstance

    rng = SeedManager.get_rng(seed)
    jobs = []
    for i in range(1, n + 1):
        s = round(rng.uniform(0.0, max_time - 5.0), 2)
        duration = round(rng.uniform(1.0, 10.0), 2)
        f = round(s + duration, 2)
        weight = round(rng.uniform(1.0, 50.0), 2)
        jobs.append(JobInterval(id=i, start=s, finish=f, weight=weight))
    return IntervalInstance(jobs=jobs)


# ---------------------------------------------------------
# Generator Wrappers for Standard Distributions
# ---------------------------------------------------------


def generate_uncorrelated(
    n: int,
    capacity: Optional[int] = None,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
    **kwargs: Any,
) -> KnapsackInstance:
    """Generates an uncorrelated knapsack instance."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
    return generate_knapsack_instance(
        n=n,
        distribution="uncorrelated",
        capacity=capacity,
        capacity_ratio=capacity_ratio,
        seed=seed,
        **kwargs,
    )


def generate_weakly_correlated(
    n: int,
    capacity: Optional[int] = None,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
    **kwargs: Any,
) -> KnapsackInstance:
    """Generates a weakly correlated knapsack instance."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
    return generate_knapsack_instance(
        n=n,
        distribution="weakly_correlated",
        capacity=capacity,
        capacity_ratio=capacity_ratio,
        seed=seed,
        **kwargs,
    )


def generate_strongly_correlated(
    n: int,
    capacity: Optional[int] = None,
    offset: int = 10,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
    **kwargs: Any,
) -> KnapsackInstance:
    """Generates a strongly correlated knapsack instance with forwarded offset."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
    return generate_knapsack_instance(
        n=n,
        distribution="strongly_correlated",
        capacity=capacity,
        capacity_ratio=capacity_ratio,
        offset=offset,
        seed=seed,
        **kwargs,
    )


def generate_inverse_strongly_correlated(
    n: int,
    capacity: Optional[int] = None,
    offset: int = 10,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
    **kwargs: Any,
) -> KnapsackInstance:
    """Generates an inverse strongly correlated knapsack instance (w_i = v_i + offset)."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
    return generate_knapsack_instance(
        n=n,
        distribution="inverse_strongly_correlated",
        capacity=capacity,
        capacity_ratio=capacity_ratio,
        offset=offset,
        seed=seed,
        **kwargs,
    )


def generate_subset_sum(
    n: int,
    capacity: Optional[int] = None,
    seed: Optional[int] = None,
    capacity_ratio: float = 0.5,
    **kwargs: Any,
) -> KnapsackInstance:
    """Generates a subset-sum knapsack instance."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
    return generate_knapsack_instance(
        n=n,
        distribution="subset_sum",
        capacity=capacity,
        capacity_ratio=capacity_ratio,
        seed=seed,
        **kwargs,
    )


def generate_uniform_intervals(
    n: int,
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> IntervalInstance:
    """Generates a uniform WIS interval instance."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_b.generators import generate_interval_instance
    return generate_interval_instance(
        n=n,
        distribution="uniform",
        time_horizon=time_horizon,
        max_duration=max_duration,
        seed=seed,
        **kwargs,
    )


def generate_pareto_intervals(
    n: int,
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> IntervalInstance:
    """Generates a Pareto/bursty WIS interval instance."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_b.generators import generate_interval_instance
    return generate_interval_instance(
        n=n,
        distribution="bursty",
        time_horizon=time_horizon,
        max_duration=max_duration,
        seed=seed,
        **kwargs,
    )


def generate_correlated_intervals(
    n: int,
    time_horizon: float = 100.0,
    max_duration: float = 20.0,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> IntervalInstance:
    """Generates a duration-correlated WIS interval instance."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    from cloud_resource_allocation.track_b.generators import generate_interval_instance
    return generate_interval_instance(
        n=n,
        distribution="correlated",
        time_horizon=time_horizon,
        max_duration=max_duration,
        seed=seed,
        **kwargs,
    )


# ---------------------------------------------------------
# Assertion Helpers for Invariant Verification
# ---------------------------------------------------------


def assert_knapsack_feasibility(
    tc: unittest.TestCase,
    instance: KnapsackInstance,
    result: AllocationResult,
) -> None:
    """
    Verifies the fundamental invariants of discrete knapsack allocation:
    1. Total demand does not exceed capacity.
    2. Selected IDs are unique and exist in instance.
    3. Sum of selected demands equals result.total_demand.
    4. Sum of selected values equals result.total_value (within epsilon).
    """
    tc.assertLessEqual(
        result.total_demand,
        instance.capacity,
        f"Knapsack capacity violated: total_demand={result.total_demand} > capacity={instance.capacity}",
    )

    id_to_req = {r.id: r for r in instance.requests}
    tc.assertEqual(
        len(result.selected_ids),
        len(set(result.selected_ids)),
        "Selected VM IDs contain duplicates!",
    )

    actual_demand = 0
    actual_value = 0.0
    for vm_id in result.selected_ids:
        tc.assertIn(vm_id, id_to_req, f"Selected ID {vm_id} not found in instance requests")
        actual_demand += id_to_req[vm_id].demand
        actual_value += id_to_req[vm_id].value

    tc.assertEqual(actual_demand, result.total_demand, "Reported total_demand mismatch")
    tc.assertAlmostEqual(
        actual_value, result.total_value, places=4, msg="Reported total_value mismatch"
    )


def assert_fractional_feasibility(
    tc: unittest.TestCase,
    instance: KnapsackInstance,
    result: AllocationResult,
) -> None:
    """
    Verifies fractional knapsack LP relaxation invariants:
    1. Total fractional demand does not exceed capacity + 1e-6.
    2. Fractional proportions x_i in [0.0, 1.0].
    3. Total value matches linear combination sum(x_i * v_i).
    """
    id_to_req = {r.id: r for r in instance.requests}
    total_frac_demand = 0.0
    total_frac_val = 0.0

    for vm_id, frac in result.fractional_allocations.items():
        tc.assertIn(vm_id, id_to_req, f"Fractional allocation references unknown ID {vm_id}")
        tc.assertGreaterEqual(frac, 0.0 - 1e-9, f"Fractional allocation {frac} < 0")
        tc.assertLessEqual(frac, 1.0 + 1e-9, f"Fractional allocation {frac} > 1")
        total_frac_demand += frac * id_to_req[vm_id].demand
        total_frac_val += frac * id_to_req[vm_id].value

    tc.assertLessEqual(
        total_frac_demand,
        instance.capacity + 1e-5,
        f"Fractional capacity violated: {total_frac_demand} > {instance.capacity}",
    )
    tc.assertAlmostEqual(
        total_frac_val, result.total_value, places=3, msg="Fractional total value mismatch"
    )


def assert_interval_feasibility(
    tc: unittest.TestCase,
    instance: IntervalInstance,
    result: IntervalResult,
) -> None:
    """
    Verifies temporal interval scheduling invariants:
    1. Selected jobs are unique and exist in instance.
    2. Selected intervals are pairwise non-overlapping on [s, f).
    3. Sum of selected weights equals result.total_weight (within epsilon).
    """
    id_to_job = {j.id: j for j in instance.jobs}
    tc.assertEqual(
        len(result.selected_ids),
        len(set(result.selected_ids)),
        "Selected job IDs contain duplicates!",
    )

    selected_jobs = []
    actual_weight = 0.0
    for jid in result.selected_ids:
        tc.assertIn(jid, id_to_job, f"Selected job ID {jid} not found in instance")
        job = id_to_job[jid]
        selected_jobs.append(job)
        actual_weight += job.weight

    tc.assertAlmostEqual(
        actual_weight, result.total_weight, places=4, msg="Reported total_weight mismatch"
    )

    sorted_jobs = sorted(selected_jobs, key=lambda j: (j.start, j.finish))
    for k in range(len(sorted_jobs) - 1):
        j1 = sorted_jobs[k]
        j2 = sorted_jobs[k + 1]
        tc.assertLessEqual(
            j1.finish,
            j2.start + 1e-9,
            f"Overlapping intervals detected: job {j1.id} [{j1.start}, {j1.finish}) "
            f"and job {j2.id} [{j2.start}, {j2.finish})",
        )


def assert_partitioning_validity(
    tc: unittest.TestCase,
    instance: IntervalInstance,
    partitioning: Dict[int, List[int]],
) -> None:
    """
    Verifies multi-machine interval partitioning invariants:
    1. Every job in instance is assigned to exactly one machine.
    2. For each machine, assigned intervals are pairwise disjoint.
    3. Number of machines matches/is >= max interval concurrency (depth d).
    """
    id_to_job = {j.id: j for j in instance.jobs}
    assigned_ids = set()

    for machine_id, job_ids in partitioning.items():
        machine_jobs = []
        for jid in job_ids:
            tc.assertIn(jid, id_to_job, f"Machine {machine_id} contains unknown job ID {jid}")
            tc.assertNotIn(jid, assigned_ids, f"Job {jid} assigned to multiple machines!")
            assigned_ids.add(jid)
            machine_jobs.append(id_to_job[jid])

        sorted_m_jobs = sorted(machine_jobs, key=lambda j: (j.start, j.finish))
        for k in range(len(sorted_m_jobs) - 1):
            j1 = sorted_m_jobs[k]
            j2 = sorted_m_jobs[k + 1]
            tc.assertLessEqual(
                j1.finish,
                j2.start + 1e-9,
                f"Machine {machine_id} has overlapping jobs: {j1.id} [{j1.start}, {j1.finish}) "
                f"and {j2.id} [{j2.start}, {j2.finish})",
            )

    tc.assertEqual(
        assigned_ids,
        set(id_to_job.keys()),
        "Not all jobs were partitioned across machines!",
    )


def assert_partitioning_result_validity(
    tc: unittest.TestCase,
    instance: IntervalInstance,
    result: Any,
) -> None:
    """
    Verifies M1 PartitioningResult invariants:
    - Required fields: machines, num_machines, max_concurrency, utilization,
      execution_time_ns, is_exact.
    - num_machines == len(machines) == max_concurrency == compute_max_interval_concurrency.
    - utilization in [0.0, 1.0] (0.0 if empty, > 0.0 if non-empty).
    - execution_time_ns >= 0 and is_exact is True.
    """
    for attr in (
        "machines",
        "num_machines",
        "max_concurrency",
        "utilization",
        "execution_time_ns",
        "is_exact",
    ):
        tc.assertTrue(hasattr(result, attr), f"PartitioningResult missing attribute '{attr}'")

    expected_depth = compute_max_interval_concurrency(instance.jobs)
    tc.assertEqual(result.num_machines, len(result.machines))
    tc.assertEqual(result.max_concurrency, expected_depth)
    tc.assertEqual(result.num_machines, expected_depth)
    tc.assertIs(result.is_exact, True)
    tc.assertGreaterEqual(result.execution_time_ns, 0)
    tc.assertGreaterEqual(result.utilization, 0.0)
    tc.assertLessEqual(result.utilization, 1.0 + 1e-9)
    if instance.n == 0:
        tc.assertEqual(result.utilization, 0.0)
    else:
        tc.assertGreater(result.utilization, 0.0)

    assert_partitioning_validity(tc, instance, result.machines)


def assert_oracle_passed(tc: unittest.TestCase, result: Any) -> None:
    """
    Enforces M1 structured dict contract for OracleVerifier.verify_track_a / verify_track_b:
    - result must be a dict (never a bare bool)
    - result['passed'] is True
    - result['errors'] == []
    - 'details' in result and isinstance(result['details'], dict)
    """
    tc.assertIsInstance(
        result,
        dict,
        f"OracleVerifier must return a structured dict, got {type(result).__name__}: {result!r}",
    )
    tc.assertIs(
        result.get("passed"),
        True,
        f"OracleVerifier report did not pass: errors={result.get('errors')}",
    )
    tc.assertEqual(
        result.get("errors"),
        [],
        f"OracleVerifier reported errors: {result.get('errors')}",
    )
    tc.assertIn("details", result, "OracleVerifier report missing 'details' key")
    tc.assertIsInstance(result["details"], dict, "'details' must be a dict")


def compute_max_interval_concurrency(jobs: List[JobInterval]) -> int:
    """
    Computes the maximum interval concurrency (clique depth d)
    by sweeping start/finish events.
    For half-open intervals [s, f), finish (-1) is processed before start (+1) at identical timestamps.
    """
    if not jobs:
        return 0

    events: List[Tuple[float, int]] = []
    for j in jobs:
        events.append((j.start, 1))
        events.append((j.finish, -1))

    events.sort(key=lambda ev: (ev[0], ev[1]))

    max_concurrency = 0
    current_concurrency = 0
    for _, delta in events:
        current_concurrency += delta
        if current_concurrency > max_concurrency:
            max_concurrency = current_concurrency

    return max_concurrency


def compute_statistics(values: List[float]) -> Tuple[float, float]:
    """
    Computes sample mean and sample standard deviation for a list of values.
    Returns (mean, std_dev). If len(values) < 2, std_dev is 0.0.
    """
    if not values:
        return 0.0, 0.0
    n = len(values)
    mean_val = sum(values) / n
    if n < 2:
        return mean_val, 0.0
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    std_val = variance ** 0.5
    return mean_val, std_val


# ---------------------------------------------------------
# Live Web Dashboard HTTP Server & Raw Request Helper
# ---------------------------------------------------------


class DashboardTestServer:
    """
    Context manager launching web_dashboard.server.ThreadingHTTPServer
    on ('127.0.0.1', 0) in a background daemon thread.
    """

    def __init__(self, quiet: bool = True) -> None:
        self.quiet = quiet
        self.server: Optional[ThreadingHTTPServer] = None
        self.port: int = 0
        self.thread: Optional[threading.Thread] = None

    def __enter__(self) -> "DashboardTestServer":
        from web_dashboard.server import DashboardHandler

        handler_cls = DashboardHandler
        if self.quiet:
            class _QuietDashboardHandler(DashboardHandler):
                def log_message(self, format: str, *args: Any) -> None:
                    return None
            handler_cls = _QuietDashboardHandler

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5.0)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def http_request(
    port: int,
    method: str,
    path: str,
    body: Optional[Union[Dict[str, Any], str, bytes]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], bytes]:
    """
    Issues a raw HTTP/1.1 request to 127.0.0.1:<port> via http.client.HTTPConnection.
    Preserves raw paths (including %2e%2e traversal encodings) without client normalization.
    Returns (status_code, lowercased_headers_dict, raw_body_bytes).
    """
    req_headers: Dict[str, str] = dict(headers or {})
    payload_bytes: Optional[bytes] = None
    if isinstance(body, dict):
        payload_bytes = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif isinstance(body, str):
        payload_bytes = body.encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif isinstance(body, (bytes, bytearray)):
        payload_bytes = bytes(body)

    if payload_bytes is not None:
        req_headers.setdefault("Content-Length", str(len(payload_bytes)))

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method.upper(), path, body=payload_bytes, headers=req_headers)
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        resp_body = resp.read()
        return resp.status, resp_headers, resp_body
    finally:
        conn.close()


# ---------------------------------------------------------
# Pure-Python SVG / PNG / PDF / HTML Validators
# ---------------------------------------------------------


def sha256_file(path: str) -> str:
    """Computes SHA-256 hex digest of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def validate_svg_bytes(
    svg_bytes: bytes, require_rotated_y_label: bool = True
) -> Dict[str, Any]:
    """
    Validates SVG XML structure, geometric/text primitives, and rotated Y-axis label.
    Raises AssertionError / ET.ParseError on invalid SVG.
    """
    svg_text = svg_bytes.decode("utf-8")
    root = ET.fromstring(svg_text)
    if not root.tag.endswith("svg"):
        raise AssertionError(f"Expected <svg> root tag, got {root.tag}")

    text_elems = [el for el in root.iter() if el.tag.endswith("text")]
    shape_elems = [
        el
        for el in root.iter()
        if any(el.tag.endswith(t) for t in ("line", "rect", "circle", "polygon", "polyline", "path"))
    ]
    if not text_elems:
        raise AssertionError("SVG contains zero <text> elements")
    if not shape_elems:
        raise AssertionError("SVG contains zero vector geometry elements")

    rotated_y = [
        el
        for el in text_elems
        if "rotate(-90" in el.attrib.get("transform", "")
    ]
    if require_rotated_y_label and not rotated_y:
        raise AssertionError("SVG missing rotated Y-axis label (transform='rotate(-90...')")

    return {
        "text_count": len(text_elems),
        "shape_count": len(shape_elems),
        "rotated_y_count": len(rotated_y),
    }


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def validate_png_bytes(
    png_bytes: bytes, check_text_regions: bool = True
) -> Dict[str, Any]:
    """
    Validates PNG signature, IHDR, pHYs (300 DPI = 11811 px/m), IDAT decompression,
    IEND, and optionally non-white pixel presence in title and Y-axis label bands.
    """
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError("Missing PNG magic header")

    pos = 8
    chunks: Dict[bytes, List[bytes]] = {}
    while pos + 8 <= len(png_bytes):
        length, chunk_type = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        pos += 8
        data = png_bytes[pos : pos + length]
        pos += length
        crc_bytes = png_bytes[pos : pos + 4]
        pos += 4
        if len(crc_bytes) != 4:
            raise AssertionError(f"Truncated PNG chunk {chunk_type!r}")
        expected_crc = struct.unpack(">I", crc_bytes)[0]
        actual_crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            raise AssertionError(f"CRC mismatch in PNG chunk {chunk_type!r}")
        chunks.setdefault(chunk_type, []).append(data)
        if chunk_type == b"IEND":
            break

    for required in (b"IHDR", b"pHYs", b"IDAT", b"IEND"):
        if required not in chunks:
            raise AssertionError(f"Missing required PNG chunk {required!r}")

    ihdr = chunks[b"IHDR"][0]
    width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
        ">IIBBBBB", ihdr
    )
    if width <= 300 or height <= 200:
        raise AssertionError(f"PNG dimensions unexpectedly small: {width}x{height}")
    if bit_depth != 8 or color_type not in (2, 6):
        raise AssertionError(
            f"Unexpected PNG pixel format bit_depth={bit_depth}, color_type={color_type}"
        )

    phys = chunks[b"pHYs"][0]
    x_ppm, y_ppm, unit = struct.unpack(">IIB", phys)
    if (x_ppm, y_ppm, unit) != (11811, 11811, 1):
        raise AssertionError(f"Expected 300 DPI pHYs (11811, 11811, 1), got {(x_ppm, y_ppm, unit)}")

    bpp = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(chunks[b"IDAT"]))
    stride = width * bpp
    expected_len = height * (1 + stride)
    if len(raw) != expected_len:
        raise AssertionError(f"Unexpected decompressed PNG size {len(raw)} != {expected_len}")

    # Reconstruct scanlines
    rows: List[bytearray] = []
    prev_row: Optional[bytearray] = None
    for y in range(height):
        row_start = y * (1 + stride)
        ftype = raw[row_start]
        filt_bytes = raw[row_start + 1 : row_start + 1 + stride]
        recon = bytearray(stride)
        for x in range(stride):
            a = recon[x - bpp] if x >= bpp else 0
            b = prev_row[x] if prev_row is not None else 0
            c = prev_row[x - bpp] if (prev_row is not None and x >= bpp) else 0
            val = filt_bytes[x]
            if ftype == 0:
                recon[x] = val
            elif ftype == 1:
                recon[x] = (val + a) & 0xFF
            elif ftype == 2:
                recon[x] = (val + b) & 0xFF
            elif ftype == 3:
                recon[x] = (val + ((a + b) // 2)) & 0xFF
            elif ftype == 4:
                recon[x] = (val + _paeth_predictor(a, b, c)) & 0xFF
            else:
                raise AssertionError(f"Unsupported PNG filter type {ftype}")
        rows.append(recon)
        prev_row = recon

    title_non_white = 0
    y_label_non_white = 0

    y_title_end = min(50, height)
    x_title_start = min(80, width)
    x_title_end = max(x_title_start, width - 80)
    for y in range(min(10, height), y_title_end):
        row = rows[y]
        for x in range(x_title_start, x_title_end):
            off = x * bpp
            if row[off] != 255 or row[off + 1] != 255 or row[off + 2] != 255:
                title_non_white += 1

    x_ylab_end = min(75, width)
    y_ylab_start = min(60, height)
    y_ylab_end = max(y_ylab_start, height - 80)
    for y in range(y_ylab_start, y_ylab_end):
        row = rows[y]
        for x in range(min(5, width), x_ylab_end):
            off = x * bpp
            if row[off] != 255 or row[off + 1] != 255 or row[off + 2] != 255:
                y_label_non_white += 1

    if check_text_regions:
        if title_non_white == 0:
            raise AssertionError("PNG title region has 0 non-white pixels (no rendered title text)")
        if y_label_non_white == 0:
            raise AssertionError(
                "PNG left Y-axis margin has 0 non-white pixels (no rendered Y-axis text)"
            )

    return {
        "width": width,
        "height": height,
        "dpi_ppm": x_ppm,
        "title_non_white": title_non_white,
        "y_label_non_white": y_label_non_white,
    }


def validate_pdf_bytes(
    pdf_bytes: bytes,
    require_extgstate: bool = True,
    require_dashed: bool = True,
) -> Dict[str, Any]:
    """Validates PDF 1.4 header, EOF, Times-Roman font, /ExtGState, and dash operators."""
    if not pdf_bytes.startswith(b"%PDF-1.4"):
        raise AssertionError("PDF missing %PDF-1.4 header")
    if b"%%EOF" not in pdf_bytes:
        raise AssertionError("PDF missing %%EOF trailer")
    if b"/Times-Roman" not in pdf_bytes:
        raise AssertionError("PDF missing /Times-Roman font resource")

    has_extgstate = b"/ExtGState" in pdf_bytes
    has_dashed = bool(re.search(rb"\[[\d\s.]+\]\s*0\s+d\b", pdf_bytes))

    if require_extgstate and not has_extgstate:
        raise AssertionError("PDF missing /ExtGState opacity dictionary")
    if require_dashed and not has_dashed:
        raise AssertionError("PDF missing dashed line operator '[...] 0 d'")

    return {
        "has_extgstate": has_extgstate,
        "has_dashed": has_dashed,
    }


class _DashboardHTMLAnalyzer(HTMLParser):
    """Pure-Python HTML parser extracting IDs, handlers, controls, ARIA attributes, and scripts."""

    VOID_TAGS = {"meta", "link", "input", "img", "br", "hr", "source", "area", "base", "col", "embed", "param", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tag_stack: List[str] = []
        self.unbalanced_errors: List[str] = []
        self.ids: Set[str] = set()
        self.panel_ids: Set[str] = set()
        self.onclick_calls: List[str] = []
        self.inputs: Dict[str, Dict[str, str]] = {}
        self.select_options: Dict[str, List[str]] = {}
        self.aria_roles: List[str] = []
        self.aria_live_ids: List[str] = []
        self.scripts: List[str] = []
        self._in_script = False
        self._current_script: List[str] = []
        self._current_select_id: Optional[str] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}

        if tag_l not in self.VOID_TAGS:
            self.tag_stack.append(tag_l)

        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
            if tag_l == "section" and "panel" in attr_map.get("class", "").split():
                self.panel_ids.add(attr_map["id"])

        if "role" in attr_map and attr_map["role"]:
            self.aria_roles.append(attr_map["role"])
        if "aria-live" in attr_map:
            self.aria_live_ids.append(attr_map.get("id", ""))

        if "onclick" in attr_map and attr_map["onclick"]:
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", attr_map["onclick"])
            if m:
                self.onclick_calls.append(m.group(1))

        if tag_l == "input" and "id" in attr_map:
            self.inputs[attr_map["id"]] = attr_map

        if tag_l == "select" and "id" in attr_map:
            self._current_select_id = attr_map["id"]
            self.select_options.setdefault(self._current_select_id, [])

        if tag_l == "option" and self._current_select_id is not None:
            self.select_options[self._current_select_id].append(attr_map.get("value", ""))

        if tag_l == "script":
            self._in_script = True
            self._current_script = []

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        # Handle self-closing tags like <input ... /> cleanly without pushing onto tag_stack
        tag_l = tag.lower()
        attr_map = {k.lower(): (v if v is not None else "") for k, v in attrs}
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if tag_l == "input" and "id" in attr_map:
            self.inputs[attr_map["id"]] = attr_map

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "script" and self._in_script:
            self.scripts.append("".join(self._current_script))
            self._in_script = False
            self._current_script = []
        if tag_l == "select":
            self._current_select_id = None
        if tag_l in self.VOID_TAGS:
            return
        if not self.tag_stack:
            self.unbalanced_errors.append(f"Unexpected closing </{tag_l}>")
        elif self.tag_stack[-1] == tag_l:
            self.tag_stack.pop()
        else:
            self.unbalanced_errors.append(
                f"Mismatched closing </{tag_l}>, expected </{self.tag_stack[-1]}>"
            )

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._current_script.append(data)


def analyze_dashboard_html(html_text: str) -> Dict[str, Any]:
    """Parses web_dashboard/index.html and returns structural/JS binding metadata."""
    parser = _DashboardHTMLAnalyzer()
    parser.feed(html_text)
    parser.close()

    script_text = "\n".join(parser.scripts)
    defined_functions = set(
        re.findall(r"(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", script_text)
    )
    referenced_ids = set(
        re.findall(r"document\.getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", script_text)
    )

    return {
        "unbalanced_errors": parser.unbalanced_errors + (
            [f"Unclosed tags: {parser.tag_stack}"] if parser.tag_stack else []
        ),
        "ids": parser.ids,
        "panel_ids": parser.panel_ids,
        "onclick_calls": parser.onclick_calls,
        "defined_functions": defined_functions,
        "referenced_ids": referenced_ids,
        "inputs": parser.inputs,
        "select_options": parser.select_options,
        "aria_roles": parser.aria_roles,
        "aria_live_ids": parser.aria_live_ids,
        "script_text": script_text,
    }
