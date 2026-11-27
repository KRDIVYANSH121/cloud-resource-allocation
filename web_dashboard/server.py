"""
Interactive Web Dashboard Server for Cloud Resource Allocation (Project P5).
Zero-dependency HTTP server built on Python's stdlib http.server, exposing live
Track A / Track B solver APIs, oracle verification, and empirical experiment data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mimetypes
import os
import select
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cloud_resource_allocation.core.oracle_verifier import OracleVerifier
from cloud_resource_allocation.core.seed_manager import SeedManager
from cloud_resource_allocation.track_a.generators import generate_knapsack_instance
from cloud_resource_allocation.track_a.solvers import (
    solve_knapsack_branch_and_bound,
    solve_knapsack_brute_force,
    solve_knapsack_density_greedy,
    solve_knapsack_dp,
    solve_knapsack_fptas,
    solve_knapsack_fractional,
    solve_knapsack_modified_greedy,
    solve_knapsack_value_greedy,
    solve_knapsack_weight_greedy,
)
from cloud_resource_allocation.track_b.generators import generate_interval_instance
from cloud_resource_allocation.track_b.solvers import (
    solve_interval_brute_force,
    solve_interval_dp,
    solve_interval_greedy,
    solve_interval_partitioning_detailed,
)

DASHBOARD_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"
DATA_DIR = PROJECT_ROOT / "data"

MAX_BODY_BYTES = 1_048_576  # 1 MB request body cap
MAX_DP_CAPACITY = 50_000    # Prevent OOM on O(nW) 2D DP table
MAX_BRUTE_FORCE_N = 18      # Prevent 2^n brute-force hang
MAX_BNB_N = 35              # Prevent exponential BnB hang on correlated instances
MIN_FPTAS_EPSILON = 0.01    # Match UI #a-eps min="0.01" and prevent O(n^2/eps) OOM
MAX_FPTAS_WORK_FACTOR = 1_000_000  # Bound (n^2 / epsilon) to prevent OOM/hang

TRACK_A_DISTRIBUTIONS = (
    "uncorrelated",
    "weakly_correlated",
    "strongly_correlated",
    "inverse_strongly_correlated",
    "subset_sum",
)
TRACK_A_ALLOWED_DIST_INPUTS = (
    set(TRACK_A_DISTRIBUTIONS)
    | {d.replace("_", "-") for d in TRACK_A_DISTRIBUTIONS}
    | {"weak", "strong", "inverse_strong", "subset"}
)

TRACK_B_DISTRIBUTIONS = ("uniform", "bursty", "correlated")
TRACK_B_ALLOWED_DIST_INPUTS = {"uniform", "bursty", "pareto", "burst", "correlated"}

LEGACY_DUPLICATE_FIGURE_STEMS = frozenset(
    {
        "fig1_scaling_knapsack",
        "fig2_scaling_interval",
        "fig3_curve_fits",
        "fig4_track_a_correlation_gaps",
        "fig5_track_a_capacity_scaling",
        "fig6_track_b_match_rates",
    }
)


class _ValidationError(ValueError):
    """Raised when client input fails validation (maps to HTTP 400)."""


class _PayloadTooLargeError(ValueError):
    """Raised when request body exceeds MAX_BODY_BYTES (maps to HTTP 413)."""


class _DashboardHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server configured for clean shutdown and socket reuse."""

    daemon_threads = True
    allow_reuse_address = True


def _parse_strict_int(
    value: Any,
    name: str,
    *,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    if isinstance(value, bool):
        raise _ValidationError(f"{name} must be an integer, not bool")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise _ValidationError(f"{name} must be a non-empty integer")
        try:
            parsed = int(stripped, 10)
        except ValueError as exc:
            raise _ValidationError(f"{name} must be an integer, got {value!r}") from exc
    else:
        raise _ValidationError(f"{name} must be an integer, got {type(value).__name__}")

    if min_val is not None and parsed < min_val:
        raise _ValidationError(f"{name} must be >= {min_val}, got {parsed}")
    if max_val is not None and parsed > max_val:
        raise _ValidationError(f"{name} must be <= {max_val}, got {parsed}")
    return parsed


def _parse_optional_capacity(cap_val: Any) -> Optional[int]:
    if isinstance(cap_val, bool):
        raise _ValidationError("capacity must be an integer, not bool")
    if cap_val is None:
        return None
    if isinstance(cap_val, str) and cap_val.strip() == "":
        return None
    return _parse_strict_int(cap_val, "capacity", min_val=0, max_val=MAX_DP_CAPACITY)


def _parse_strict_bool(value: Any, name: str, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise _ValidationError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def _parse_strict_float(
    value: Any,
    name: str,
    *,
    min_inclusive: Optional[float] = None,
    min_exclusive: Optional[float] = None,
    max_exclusive: Optional[float] = None,
) -> float:
    if isinstance(value, bool):
        raise _ValidationError(f"{name} must be a real number, not bool")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise _ValidationError(f"{name} must be a real number")
        try:
            parsed = float(stripped)
        except ValueError as exc:
            raise _ValidationError(f"{name} must be a real number, got {value!r}") from exc
    else:
        raise _ValidationError(f"{name} must be a real number, got {type(value).__name__}")

    if not math.isfinite(parsed):
        raise _ValidationError(f"{name} must be finite, got {parsed}")
    if min_inclusive is not None and parsed < min_inclusive:
        raise _ValidationError(f"{name} must be >= {min_inclusive}, got {parsed}")
    if min_exclusive is not None and parsed <= min_exclusive:
        raise _ValidationError(f"{name} must be > {min_exclusive}, got {parsed}")
    if max_exclusive is not None and parsed >= max_exclusive:
        raise _ValidationError(f"{name} must be < {max_exclusive}, got {parsed}")
    return parsed


def _load_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _list_canonical_svgs(figures_dir: Path) -> List[str]:
    if not figures_dir.exists() or not figures_dir.is_dir():
        return []
    candidates = sorted(
        figures_dir.glob("*.svg"),
        key=lambda p: (p.stem in LEGACY_DUPLICATE_FIGURE_STEMS, p.name),
    )
    seen_hashes: set[str] = set()
    names: List[str] = []
    for path in candidates:
        if not path.is_file():
            continue
        if path.stem in LEGACY_DUPLICATE_FIGURE_STEMS:
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        names.append(path.name)
    names.sort()
    return names


def _pick_verify_n(idx: int, max_n: int) -> int:
    if max_n < 3:
        return max_n
    return max(3, (idx % max_n) + 1)


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the dashboard SPA and solver/benchmark JSON APIs."""

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout clean while still showing concise request logs
        print(f"[dashboard] {self.address_string()} - {format % args}")

    def _safe_write(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _drain_unread_nonblocking(self, max_bytes: int = 2 * MAX_BODY_BYTES) -> None:
        """Drain already-buffered request bytes without blocking so TCP FIN replaces RST."""
        drained = 0
        try:
            while drained < max_bytes:
                readable, _, _ = select.select([self.connection], [], [], 0.01)
                if not readable:
                    break
                chunk = self.connection.recv(min(65536, max_bytes - drained))
                if not chunk:
                    break
                drained += len(chunk)
        except OSError:
            pass

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        head_only: bool = False,
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if status == 413:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if not head_only:
                self._safe_write(body)
            self.wfile.flush()
            if status == 413:
                self._drain_unread_nonblocking()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_file(self, file_path: Path, head_only: bool = False) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_error(404, "File not found")
            return
        ctype, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix.lower() == ".svg":
            ctype = "image/svg+xml"
        elif file_path.suffix.lower() == ".html":
            ctype = "text/html; charset=utf-8"
        elif ctype is None:
            ctype = "application/octet-stream"
        data = file_path.read_bytes()
        try:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not head_only:
                self._safe_write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_favicon(self, head_only: bool = False) -> None:
        try:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _resolve_figure_path(self, path: str) -> Optional[Path]:
        raw_rel = path[len("/figures/"):]
        rel = unquote(raw_rel)
        if not rel or "\x00" in rel or rel.startswith(("/", "\\")):
            return None
        figures_root = FIGURES_DIR.resolve()
        try:
            candidate = (figures_root / rel).resolve()
        except (OSError, ValueError):
            return None
        if not candidate.is_relative_to(figures_root) or candidate == figures_root:
            return None
        return candidate

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            return {}
        try:
            length = int(raw_len.strip(), 10)
        except ValueError as exc:
            raise _ValidationError("Invalid Content-Length header") from exc
        if length < 0:
            raise _ValidationError("Negative Content-Length header")
        if length > MAX_BODY_BYTES:
            raise _PayloadTooLargeError(
                f"Request body too large ({length} bytes; max {MAX_BODY_BYTES})"
            )
        if length == 0:
            return {}

        raw_bytes = self.rfile.read(length)
        if len(raw_bytes) > MAX_BODY_BYTES:
            raise _PayloadTooLargeError("Request body exceeds 1 MB limit")
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _ValidationError(f"Invalid UTF-8 request body: {exc}") from exc
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise _ValidationError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise _ValidationError("JSON body must be a JSON object")
        return parsed

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(DASHBOARD_DIR / "index.html", head_only=True)
            return

        if path == "/favicon.ico":
            self._send_favicon(head_only=True)
            return

        if path.startswith("/figures/"):
            safe_path = self._resolve_figure_path(path)
            if safe_path is None:
                self.send_error(403, "Forbidden")
                return
            self._send_file(safe_path, head_only=True)
            return

        self.send_error(404, "Not found")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(DASHBOARD_DIR / "index.html")
            return

        if path == "/favicon.ico":
            self._send_favicon()
            return

        if path.startswith("/figures/"):
            safe_path = self._resolve_figure_path(path)
            if safe_path is None:
                self.send_error(403, "Forbidden")
                return
            self._send_file(safe_path)
            return

        if path == "/api/data":
            summary_path = DATA_DIR / "experiments" / "summary_statistics.json"
            scaling_path = DATA_DIR / "benchmarks" / "scaling_benchmarks.json"

            summary_data = _load_json_safe(summary_path)
            scaling_data = _load_json_safe(scaling_path)
            svgs = _list_canonical_svgs(FIGURES_DIR)

            self._send_json(
                200,
                {
                    "summary": summary_data,
                    "scaling": scaling_data,
                    "figures": svgs,
                },
            )
            return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except _PayloadTooLargeError as exc:
            self._send_json(413, {"error": str(exc)})
            return
        except _ValidationError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
            return

        if path == "/api/track-a":
            self._handle_track_a(body)
        elif path == "/api/track-b":
            self._handle_track_b(body)
        elif path == "/api/verify":
            self._handle_verify(body)
        else:
            self._send_json(404, {"error": f"Unknown API endpoint: {path}"})

    def _handle_track_a(self, body: Dict[str, Any]) -> None:
        try:
            n = _parse_strict_int(body.get("n", 15), "n", min_val=1, max_val=200)
            seed = _parse_strict_int(body.get("seed", 42), "seed")
            capacity = _parse_optional_capacity(body.get("capacity", None))

            dist_raw = body.get("distribution", "strongly_correlated")
            if not isinstance(dist_raw, str):
                raise _ValidationError("distribution must be a string")
            dist_norm = dist_raw.strip().lower().replace("-", "_")
            if dist_norm not in TRACK_A_ALLOWED_DIST_INPUTS and dist_raw.strip().lower() not in TRACK_A_ALLOWED_DIST_INPUTS:
                raise _ValidationError(
                    f"Unknown Track A distribution '{dist_raw}'. Expected one of: {', '.join(TRACK_A_DISTRIBUTIONS)}"
                )

            epsilon = _parse_strict_float(
                body.get("epsilon", 0.1),
                "epsilon",
                min_inclusive=MIN_FPTAS_EPSILON,
                max_exclusive=1.0,
            )
            fptas_work_factor = (n * n) / epsilon
            if fptas_work_factor > MAX_FPTAS_WORK_FACTOR + 1e-9:
                raise _ValidationError(
                    f"FPTAS work factor n^2 / epsilon ({int(round(fptas_work_factor)):,}) exceeds "
                    f"limit ({MAX_FPTAS_WORK_FACTOR:,}); increase epsilon or reduce n"
                )

            SeedManager.set_seed(seed)
            instance = generate_knapsack_instance(
                n=n,
                distribution=dist_norm,
                capacity=capacity,
                seed=seed,
            )
            if instance.capacity > MAX_DP_CAPACITY:
                raise _ValidationError(
                    f"capacity must be <= {MAX_DP_CAPACITY}, got {instance.capacity}"
                )

            solvers = {
                "dp": ("0/1 Knapsack 2D DP (Exact)", solve_knapsack_dp(instance, space_optimized=False)),
                "dp_1d": ("0/1 Knapsack 1D DP (O(W) Space)", solve_knapsack_dp(instance, space_optimized=True)),
            }
            if n <= MAX_BNB_N:
                solvers["branch_and_bound"] = (
                    "Branch & Bound (Exact LP)",
                    solve_knapsack_branch_and_bound(instance),
                )
            solvers.update(
                {
                    "fptas": (f"FPTAS ((1-{epsilon:g}) Approx)", solve_knapsack_fptas(instance, epsilon=epsilon)),
                    "modified_greedy": ("Modified Greedy (2-Approx)", solve_knapsack_modified_greedy(instance)),
                    "density_greedy": ("Density Greedy (v_i / w_i)", solve_knapsack_density_greedy(instance)),
                    "value_greedy": ("Value Greedy (max v_i)", solve_knapsack_value_greedy(instance)),
                    "weight_greedy": ("Weight Greedy (min w_i)", solve_knapsack_weight_greedy(instance)),
                    "fractional": ("Fractional LP Bound", solve_knapsack_fractional(instance)),
                }
            )
            if n <= MAX_BRUTE_FORCE_N:
                solvers["brute_force"] = ("Brute-Force Oracle (2^n)", solve_knapsack_brute_force(instance))

            skipped_solvers: Dict[str, str] = {}
            if n > MAX_BNB_N:
                skipped_solvers["branch_and_bound"] = (
                    f"Skipped for n > {MAX_BNB_N} (exponential worst-case on correlated instances)"
                )
            if n > MAX_BRUTE_FORCE_N:
                skipped_solvers["brute_force"] = (
                    f"Skipped for n > {MAX_BRUTE_FORCE_N} (2^n exhaustive oracle)"
                )

            opt_val = solvers["dp"][1].total_value
            frac_val = solvers["fractional"][1].total_value
            fractional_gap_pct = (
                round(max(0.0, (frac_val - opt_val) / opt_val * 100.0), 3)
                if opt_val > 0
                else 0.0
            )

            results = []
            for key, (label, res) in solvers.items():
                gap_pct = 0.0
                if opt_val > 0 and key != "fractional":
                    gap_pct = max(0.0, (opt_val - res.total_value) / opt_val * 100.0)
                item: Dict[str, Any] = {
                    "key": key,
                    "label": label,
                    "selected_ids": res.selected_ids,
                    "selected_count": len(res.selected_ids),
                    "total_demand": res.total_demand,
                    "total_value": round(res.total_value, 4),
                    "utilization_pct": round(
                        (res.total_demand / instance.capacity * 100.0) if instance.capacity > 0 else 0.0,
                        2,
                    ),
                    "gap_pct": round(gap_pct, 3),
                    "execution_time_ns": res.execution_time_ns,
                    "is_exact": res.is_exact,
                    "fractional_allocations": {
                        str(k): round(v, 4) for k, v in (res.fractional_allocations or {}).items()
                    },
                }
                if key == "fractional":
                    item["fractional_gap_pct"] = fractional_gap_pct
                results.append(item)

            requests_list = [
                {
                    "id": r.id,
                    "demand": r.demand,
                    "value": round(r.value, 2),
                    "density": round(r.density, 3),
                }
                for r in instance.requests
            ]

            self._send_json(
                200,
                {
                    "track": "A",
                    "n": n,
                    "capacity": instance.capacity,
                    "distribution": dist_norm,
                    "seed": seed,
                    "epsilon": epsilon,
                    "fractional_gap_pct": fractional_gap_pct,
                    "skipped_solvers": skipped_solvers,
                    "requests": requests_list,
                    "results": results,
                },
            )
        except _ValidationError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _handle_track_b(self, body: Dict[str, Any]) -> None:
        try:
            n = _parse_strict_int(body.get("n", 15), "n", min_val=1, max_val=100)
            seed = _parse_strict_int(body.get("seed", 42), "seed")
            unweighted = _parse_strict_bool(body.get("unweighted", False), "unweighted", default=False)

            dist_raw = body.get("distribution", "uniform")
            if not isinstance(dist_raw, str):
                raise _ValidationError("distribution must be a string")
            dist_norm = dist_raw.strip().lower().replace("-", "_")
            if dist_norm not in TRACK_B_ALLOWED_DIST_INPUTS:
                raise _ValidationError(
                    f"Unknown Track B distribution '{dist_raw}'. Expected one of: {', '.join(TRACK_B_DISTRIBUTIONS)}"
                )

            SeedManager.set_seed(seed)
            instance = generate_interval_instance(
                n=n,
                distribution=dist_norm,
                seed=seed,
                unweighted=unweighted,
            )

            solvers = {
                "dp": ("Weighted Interval DP (O(n log n))", solve_interval_dp(instance)),
                "eft": ("Greedy: Earliest Finish (EFT)", solve_interval_greedy(instance, rule="eft")),
                "mwf": ("Greedy: Highest Weight (MWF)", solve_interval_greedy(instance, rule="mwf")),
                "sdf": ("Greedy: Shortest Job (SDF)", solve_interval_greedy(instance, rule="sdf")),
                "density": ("Greedy: Weight Density", solve_interval_greedy(instance, rule="density")),
                "est": ("Greedy: Earliest Start (EST)", solve_interval_greedy(instance, rule="est")),
            }
            if n <= 18:
                solvers["brute_force"] = ("Brute-Force Oracle (2^n)", solve_interval_brute_force(instance))

            part = solve_interval_partitioning_detailed(instance)

            opt_weight = solvers["dp"][1].total_weight
            results = []
            for key, (label, res) in solvers.items():
                gap_pct = 0.0
                if opt_weight > 0:
                    gap_pct = max(0.0, (opt_weight - res.total_weight) / opt_weight * 100.0)
                results.append(
                    {
                        "key": key,
                        "label": label,
                        "selected_ids": res.selected_ids,
                        "selected_count": len(res.selected_ids),
                        "total_weight": round(res.total_weight, 4),
                        "gap_pct": round(gap_pct, 3),
                        "matches_opt": abs(res.total_weight - opt_weight) < 1e-6,
                        "execution_time_ns": res.execution_time_ns,
                        "is_exact": res.is_exact,
                    }
                )

            jobs_list = [
                {
                    "id": j.id,
                    "start": j.start,
                    "finish": j.finish,
                    "duration": round(j.duration, 2),
                    "weight": round(j.weight, 2),
                }
                for j in sorted(instance.jobs, key=lambda x: (x.start, x.finish))
            ]

            partitioning_payload = {
                "machines": {str(k): v for k, v in part.machines.items()},
                "num_machines": part.num_machines,
                "max_concurrency": part.max_concurrency,
                "utilization": round(part.utilization, 4),
                "utilization_pct": round(part.utilization * 100.0, 2),
                "execution_time_ns": part.execution_time_ns,
                "execution_time_ms": round(part.execution_time_ns / 1_000_000.0, 4),
                "is_exact": part.is_exact,
            }

            self._send_json(
                200,
                {
                    "track": "B",
                    "n": n,
                    "distribution": dist_norm,
                    "seed": seed,
                    "unweighted": unweighted,
                    "jobs": jobs_list,
                    "results": results,
                    "partitioning": partitioning_payload,
                },
            )
        except _ValidationError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _handle_verify(self, body: Dict[str, Any]) -> None:
        try:
            instances = _parse_strict_int(body.get("instances", 5), "instances", min_val=1, max_val=20)
            max_n = _parse_strict_int(body.get("max_n", 12), "max_n", min_val=1, max_val=18)
            seed = _parse_strict_int(body.get("seed", 42), "seed")

            start_ns = time.perf_counter_ns()
            failures: List[Dict[str, Any]] = []

            track_a_by_dist: Dict[str, Dict[str, int]] = {}
            track_a_total = 0
            track_a_passed_cnt = 0
            track_a_failed_cnt = 0

            for dist in TRACK_A_DISTRIBUTIONS:
                dist_stats = {"total": 0, "passed": 0, "failed": 0}
                for idx in range(instances):
                    inst_seed = SeedManager.derive_seed(seed, idx, f"track_a_{dist}")
                    inst_n = _pick_verify_n(idx, max_n)
                    inst = generate_knapsack_instance(
                        n=inst_n,
                        distribution=dist,
                        capacity_ratio=0.5,
                        seed=inst_seed,
                    )
                    res = OracleVerifier.verify_track_a(inst)
                    dist_stats["total"] += 1
                    track_a_total += 1
                    if res["passed"]:
                        dist_stats["passed"] += 1
                        track_a_passed_cnt += 1
                    else:
                        dist_stats["failed"] += 1
                        track_a_failed_cnt += 1
                        failures.append(
                            {
                                "track": "A",
                                "distribution": dist,
                                "instance_index": idx,
                                "n": inst_n,
                                "seed": inst_seed,
                                "errors": list(res.get("errors", [])),
                            }
                        )
                track_a_by_dist[dist] = dist_stats

            track_b_specs = [(dist, False, dist) for dist in TRACK_B_DISTRIBUTIONS] + [
                ("uniform", True, "unweighted")
            ]
            track_b_by_dist: Dict[str, Dict[str, int]] = {}
            track_b_total = 0
            track_b_passed_cnt = 0
            track_b_failed_cnt = 0

            for dist, is_unweighted, label in track_b_specs:
                dist_stats = {"total": 0, "passed": 0, "failed": 0}
                for idx in range(instances):
                    inst_seed = SeedManager.derive_seed(seed, idx, f"track_b_{label}")
                    inst_n = _pick_verify_n(idx, max_n)
                    inst = generate_interval_instance(
                        n=inst_n,
                        distribution=dist,
                        seed=inst_seed,
                        unweighted=is_unweighted,
                    )
                    res = OracleVerifier.verify_track_b(inst)
                    dist_stats["total"] += 1
                    track_b_total += 1
                    if res["passed"]:
                        dist_stats["passed"] += 1
                        track_b_passed_cnt += 1
                    else:
                        dist_stats["failed"] += 1
                        track_b_failed_cnt += 1
                        failures.append(
                            {
                                "track": "B",
                                "distribution": label,
                                "instance_index": idx,
                                "n": inst_n,
                                "seed": inst_seed,
                                "errors": list(res.get("errors", [])),
                            }
                        )
                track_b_by_dist[label] = dist_stats

            elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 2)
            track_a_ok = track_a_failed_cnt == 0
            track_b_ok = track_b_failed_cnt == 0
            all_ok = track_a_ok and track_b_ok
            total_checks = track_a_total + track_b_total
            passed_checks = track_a_passed_cnt + track_b_passed_cnt
            failed_checks = track_a_failed_cnt + track_b_failed_cnt

            self._send_json(
                200,
                {
                    "passed": all_ok,
                    "all_passed": all_ok,
                    "instances": instances,
                    "instances_per_dist": instances,
                    "max_n": max_n,
                    "seed": seed,
                    "total_checks": total_checks,
                    "passed_checks": passed_checks,
                    "failed_checks": failed_checks,
                    "elapsed_ms": elapsed_ms,
                    "track_a_passed": track_a_ok,
                    "track_b_passed": track_b_ok,
                    "track_a": {
                        "passed": track_a_ok,
                        "total": track_a_total,
                        "passed_count": track_a_passed_cnt,
                        "failed_count": track_a_failed_cnt,
                        "by_distribution": track_a_by_dist,
                    },
                    "track_b": {
                        "passed": track_b_ok,
                        "total": track_b_total,
                        "passed_count": track_b_passed_cnt,
                        "failed_count": track_b_failed_cnt,
                        "by_distribution": track_b_by_dist,
                    },
                    "failures": failures,
                },
            )
        except _ValidationError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def run_server(host: str = "127.0.0.1", port: int = 8050) -> None:
    """Starts the threaded HTTP dashboard server."""
    server = _DashboardHTTPServer((host, port), DashboardHandler)
    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    print(f"Cloud Resource Allocation Dashboard running at http://{host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Web Dashboard Server for Cloud Resource Allocation (Project P5)."
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Host interface to bind (default: 127.0.0.1 or $HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8050")),
        help="Port to listen on (default: 8050 or $PORT)",
    )
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
