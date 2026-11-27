"""
Integration and static SPA verification tests for the Project P5 Web Dashboard
(`web_dashboard/server.py` and `web_dashboard/index.html`).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import web_dashboard.server as server_mod
from web_dashboard.server import (
    LEGACY_DUPLICATE_FIGURE_STEMS,
    MAX_BODY_BYTES,
    DashboardHandler,
)


class _QuietDashboardHandler(DashboardHandler):
    """Suppresses stdout request logging during automated tests."""

    def log_message(self, format: str, *args: Any) -> None:
        return None


class _StaticHTMLChecker(HTMLParser):
    """Validates HTML tag balance, ARIA attributes, controls, and inline scripts."""

    VOID_TAGS = {
        "meta",
        "link",
        "input",
        "img",
        "br",
        "hr",
        "source",
        "area",
        "base",
        "col",
        "embed",
        "param",
        "track",
        "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tag_stack: List[str] = []
        self.unbalanced_errors: List[str] = []
        self.ids: Set[str] = set()
        self.panel_ids: Set[str] = set()
        self.onclick_calls: List[str] = []
        self.inputs: Dict[str, Dict[str, str]] = {}
        self.select_options: Dict[str, List[str]] = {}
        self.aria_roles: Set[str] = set()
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
            self.aria_roles.add(attr_map["role"])
        if "aria-live" in attr_map:
            self.aria_live_ids.append(attr_map.get("id", ""))

        if "onclick" in attr_map and attr_map["onclick"]:
            match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", attr_map["onclick"])
            if match:
                self.onclick_calls.append(match.group(1))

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


class _DashboardServerTestMixin:
    """Shared live ThreadingHTTPServer lifecycle for dashboard endpoint tests."""

    server: ThreadingHTTPServer
    port: int
    thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietDashboardHandler)
        cls.server.daemon_threads = True
        cls.port = int(cls.server.server_address[1])
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)

    def request(
        self,
        method: str,
        path: str,
        body: Optional[Union[Dict[str, Any], str, bytes, List[Any]]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20.0)
        req_headers = dict(headers or {})
        raw_body: Optional[bytes] = None
        if body is not None:
            if isinstance(body, (dict, list)):
                raw_body = json.dumps(body).encode("utf-8")
                req_headers.setdefault("Content-Type", "application/json")
            elif isinstance(body, str):
                raw_body = body.encode("utf-8")
                req_headers.setdefault("Content-Type", "application/json")
            else:
                raw_body = body
        try:
            conn.request(method, path, body=raw_body, headers=req_headers)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            resp_body = resp.read()
            return resp.status, resp_headers, resp_body
        finally:
            conn.close()


class TestDashboardStaticAndProtocol(_DashboardServerTestMixin, unittest.TestCase):
    """Tests static SPA routes, HEAD, favicon, 404s, SVG serving, and traversal guards."""

    def test_get_root_index_head_and_favicon(self) -> None:
        st_root, hdrs_root, body_root = self.request("GET", "/")
        self.assertEqual(st_root, 200)
        self.assertIn("text/html", hdrs_root.get("content-type", ""))
        html_text = body_root.decode("utf-8")
        self.assertIn("<title>", html_text)
        self.assertIn("Cloud Resource Allocation", html_text)

        st_idx, _, body_idx = self.request("GET", "/index.html")
        self.assertEqual(st_idx, 200)
        self.assertEqual(body_idx, body_root)

        st_head, hdrs_head, body_head = self.request("HEAD", "/")
        self.assertEqual(st_head, 200)
        self.assertEqual(body_head, b"")
        self.assertGreater(int(hdrs_head.get("content-length", "0")), 0)

        st_fav, _, _ = self.request("GET", "/favicon.ico")
        self.assertIn(st_fav, (200, 204))

        st_fav_head, _, _ = self.request("HEAD", "/favicon.ico")
        self.assertIn(st_fav_head, (200, 204))

    def test_unknown_routes_return_404(self) -> None:
        st_get, _, _ = self.request("GET", "/does-not-exist")
        self.assertEqual(st_get, 404)

        st_post, _, _ = self.request("POST", "/api/unknown", body={})
        self.assertEqual(st_post, 404)

    def test_figures_valid_svg_missing_and_path_traversal(self) -> None:
        st_data, _, body_data = self.request("GET", "/api/data")
        self.assertEqual(st_data, 200)
        figs = json.loads(body_data.decode("utf-8"))["figures"]
        self.assertGreater(len(figs), 0)

        st_fig, hdrs_fig, body_fig = self.request("GET", f"/figures/{figs[0]}")
        self.assertEqual(st_fig, 200)
        self.assertIn("image/svg+xml", hdrs_fig.get("content-type", ""))
        root = ET.fromstring(body_fig.decode("utf-8"))
        self.assertTrue(root.tag.endswith("svg"))

        st_head_fig, hdrs_head_fig, body_head_fig = self.request("HEAD", f"/figures/{figs[0]}")
        self.assertEqual(st_head_fig, 200)
        self.assertEqual(body_head_fig, b"")
        self.assertGreater(int(hdrs_head_fig.get("content-length", "0")), 0)

        st_miss, _, _ = self.request("GET", "/figures/nonexistent_figure_999.svg")
        self.assertEqual(st_miss, 404)

        for attack in (
            "/figures/../server.py",
            "/figures/%2e%2e%2fweb_dashboard%2fserver.py",
            "/figures/..%2F..%2FREADME.md",
            "/figures/%2e%2e%5cserver.py",
            "/figures/foo%00bar.svg",
        ):
            with self.subTest(attack=attack):
                st_att, _, body_att = self.request("GET", attack)
                self.assertIn(st_att, (403, 404))
                self.assertNotIn(b"DashboardHandler", body_att)


class TestDashboardDataEndpoint(_DashboardServerTestMixin, unittest.TestCase):
    """Tests /api/data schema, deduplication, and missing/corrupt data resilience."""

    def test_api_data_schema_and_deduplicated_figures(self) -> None:
        st, _, body = self.request("GET", "/api/data")
        self.assertEqual(st, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn("summary", payload)
        self.assertIn("scaling", payload)
        self.assertIn("figures", payload)

        figs = payload["figures"]
        self.assertIsInstance(figs, list)
        self.assertGreater(len(figs), 0)
        self.assertEqual(len(figs), len(set(figs)))
        for dup_stem in LEGACY_DUPLICATE_FIGURE_STEMS:
            self.assertNotIn(f"{dup_stem}.svg", figs)

        if payload["summary"]:
            self.assertIn("seeds_count", payload["summary"]["metadata"])
        if payload["scaling"]:
            self.assertIn("benchmarks", payload["scaling"])

        seen_hashes: Set[str] = set()
        for name in figs:
            fst, _, fbody = self.request("GET", f"/figures/{name}")
            self.assertEqual(fst, 200)
            ET.fromstring(fbody.decode("utf-8"))
            digest = hashlib.sha256(fbody).hexdigest()
            self.assertNotIn(digest, seen_hashes, f"Duplicate SVG content for {name}")
            seen_hashes.add(digest)

    def test_api_data_resilient_on_empty_and_corrupt_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            empty_data = tmp_root / "empty_data"
            empty_figs = tmp_root / "empty_figs"
            empty_data.mkdir()
            empty_figs.mkdir()

            with patch.object(server_mod, "DATA_DIR", empty_data), patch.object(
                server_mod, "FIGURES_DIR", empty_figs
            ):
                st, _, body = self.request("GET", "/api/data")
                self.assertEqual(st, 200)
                self.assertEqual(
                    json.loads(body.decode("utf-8")),
                    {"summary": {}, "scaling": {}, "figures": []},
                )

            (empty_data / "experiments").mkdir()
            (empty_data / "experiments" / "summary_statistics.json").write_text(
                "{corrupt json", encoding="utf-8"
            )
            svg_bytes = b"<svg xmlns='http://www.w3.org/2000/svg'><rect width='1' height='1'/></svg>"
            (empty_figs / "fig1_runtime_scaling_bruteforce.svg").write_bytes(svg_bytes)
            (empty_figs / "fig1_scaling_knapsack.svg").write_bytes(svg_bytes)
            (empty_figs / "z_alias_copy.svg").write_bytes(svg_bytes)

            with patch.object(server_mod, "DATA_DIR", empty_data), patch.object(
                server_mod, "FIGURES_DIR", empty_figs
            ):
                st2, _, body2 = self.request("GET", "/api/data")
                self.assertEqual(st2, 200)
                parsed = json.loads(body2.decode("utf-8"))
                self.assertEqual(parsed["summary"], {})
                self.assertEqual(parsed["figures"], ["fig1_runtime_scaling_bruteforce.svg"])
                self.assertNotIn("fig1_scaling_knapsack.svg", parsed["figures"])


class TestDashboardTrackAEndpoint(_DashboardServerTestMixin, unittest.TestCase):
    """Tests POST /api/track-a solvers, capacity=0, distributions, and 400/413 errors."""

    def test_track_a_all_solvers_and_invariants(self) -> None:
        st, _, body = self.request(
            "POST",
            "/api/track-a",
            body={
                "n": 12,
                "capacity": 60,
                "distribution": "strongly_correlated",
                "seed": 42,
            },
        )
        self.assertEqual(st, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["track"], "A")
        self.assertEqual(data["capacity"], 60)
        self.assertEqual(len(data["requests"]), 12)
        self.assertIn("fractional_gap_pct", data)

        by_key = {r["key"]: r for r in data["results"]}
        expected = {
            "dp",
            "dp_1d",
            "branch_and_bound",
            "fptas",
            "modified_greedy",
            "density_greedy",
            "value_greedy",
            "weight_greedy",
            "fractional",
            "brute_force",
        }
        self.assertTrue(expected.issubset(by_key.keys()))

        opt = by_key["dp"]["total_value"]
        self.assertAlmostEqual(by_key["dp_1d"]["total_value"], opt, places=3)
        self.assertAlmostEqual(by_key["branch_and_bound"]["total_value"], opt, places=3)
        self.assertAlmostEqual(by_key["brute_force"]["total_value"], opt, places=3)
        self.assertGreaterEqual(by_key["fractional"]["total_value"] + 1e-6, opt)
        self.assertGreaterEqual(by_key["modified_greedy"]["total_value"] + 1e-6, 0.5 * opt)
        self.assertGreaterEqual(by_key["fptas"]["total_value"] + 1e-6, 0.9 * opt)

    def test_track_a_inverse_strongly_correlated_and_large_n(self) -> None:
        st, _, body = self.request(
            "POST",
            "/api/track-a",
            body={"n": 25, "distribution": "inverse_strongly_correlated", "seed": 7},
        )
        self.assertEqual(st, 200)
        data = json.loads(body.decode("utf-8"))
        by_key = {r["key"]: r for r in data["results"]}
        self.assertNotIn("brute_force", by_key)
        self.assertIn("branch_and_bound", by_key)
        self.assertAlmostEqual(by_key["dp_1d"]["total_value"], by_key["dp"]["total_value"], places=3)

    def test_track_a_bnb_gate_at_n200_correlated_completes_fast(self) -> None:
        for dist in ("inverse_strongly_correlated", "strongly_correlated"):
            with self.subTest(distribution=dist):
                t0 = time.perf_counter()
                st, _, body = self.request(
                    "POST",
                    "/api/track-a",
                    body={"n": 200, "distribution": dist, "seed": 42},
                )
                elapsed = time.perf_counter() - t0
                self.assertEqual(st, 200)
                self.assertLess(elapsed, 15.0, f"{dist} n=200 took too long: {elapsed:.2f}s")
                data = json.loads(body.decode("utf-8"))
                by_key = {r["key"]: r for r in data["results"]}
                self.assertIsNone(by_key.get("branch_and_bound"))
                self.assertIsNone(by_key.get("brute_force"))
                self.assertIn("branch_and_bound", data.get("skipped_solvers", {}))
                self.assertAlmostEqual(by_key["dp_1d"]["total_value"], by_key["dp"]["total_value"], places=3)

        # Boundary: n=35 includes branch_and_bound; n=36 skips branch_and_bound
        st35, _, body35 = self.request(
            "POST",
            "/api/track-a",
            body={"n": 35, "distribution": "inverse_strongly_correlated", "seed": 42},
        )
        self.assertEqual(st35, 200)
        by35 = {r["key"]: r for r in json.loads(body35.decode("utf-8"))["results"]}
        self.assertIn("branch_and_bound", by35)
        self.assertAlmostEqual(by35["branch_and_bound"]["total_value"], by35["dp"]["total_value"], places=3)

        st36, _, body36 = self.request(
            "POST",
            "/api/track-a",
            body={"n": 36, "distribution": "inverse_strongly_correlated", "seed": 42},
        )
        self.assertEqual(st36, 200)
        by36 = {r["key"]: r for r in json.loads(body36.decode("utf-8"))["results"]}
        self.assertIsNone(by36.get("branch_and_bound"))

    def test_track_a_fptas_epsilon_and_work_factor_bounds(self) -> None:
        # Unsafe tiny epsilon and excessive n^2 / epsilon rejected immediately with HTTP 400
        for bad in (
            {"n": 200, "epsilon": 1e-5, "seed": 42},
            {"n": 200, "epsilon": 0.01, "seed": 42},
            {"n": 15, "epsilon": 0.005, "seed": 42},
        ):
            with self.subTest(payload=bad):
                t0 = time.perf_counter()
                st, _, body = self.request("POST", "/api/track-a", body=bad)
                elapsed = time.perf_counter() - t0
                self.assertEqual(st, 400, f"Expected 400 for {bad}, got {st}: {body!r}")
                self.assertLess(elapsed, 1.0)
                err_msg = json.loads(body.decode("utf-8")).get("error", "")
                self.assertIn("epsilon", err_msg.lower())

        # Valid boundary requests succeed with HTTP 200
        for good in (
            {"n": 200, "epsilon": 0.1, "distribution": "uncorrelated", "seed": 42},
            {"n": 100, "epsilon": 0.01, "distribution": "uncorrelated", "seed": 42},
        ):
            with self.subTest(payload=good):
                st, _, body = self.request("POST", "/api/track-a", body=good)
                self.assertEqual(st, 200, f"Expected 200 for {good}, got {st}: {body!r}")
                by_key = {r["key"]: r for r in json.loads(body.decode("utf-8"))["results"]}
                self.assertIn("fptas", by_key)

    def test_track_a_capacity_zero_preserved(self) -> None:
        for cap_input in (0, "0"):
            with self.subTest(cap_input=cap_input):
                st, _, body = self.request(
                    "POST",
                    "/api/track-a",
                    body={"n": 6, "capacity": cap_input, "seed": 42},
                )
                self.assertEqual(st, 200)
                data = json.loads(body.decode("utf-8"))
                self.assertEqual(data["capacity"], 0)
                for res in data["results"]:
                    self.assertEqual(res["total_value"], 0.0)
                    self.assertEqual(res["selected_count"], 0)
                    self.assertEqual(res["utilization_pct"], 0.0)

    def test_track_a_validation_400_and_413(self) -> None:
        bad_payloads = [
            {"n": 0, "capacity": 10},
            {"n": 201, "capacity": 10},
            {"n": True, "capacity": 10},
            {"n": 5, "capacity": -1},
            {"n": 5, "capacity": 50001},
            {"n": 5, "capacity": False},
            {"n": 5, "capacity": 10, "distribution": "unknown_dist"},
            {"n": 5, "capacity": 10, "epsilon": 0},
            {"n": 5, "capacity": 10, "epsilon": 1.0},
            {"n": 5, "capacity": 10, "epsilon": True},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                st, _, body = self.request("POST", "/api/track-a", body=payload)
                self.assertEqual(st, 400, f"Expected 400 for {payload}, got {st}: {body!r}")

        for raw in ("{bad json", "[1, 2, 3]"):
            st_raw, _, _ = self.request("POST", "/api/track-a", body=raw)
            self.assertEqual(st_raw, 400)

        oversized = b'{"n": 5}' + b" " * (MAX_BODY_BYTES + 32)
        st_413, _, _ = self.request(
            "POST",
            "/api/track-a",
            body=oversized,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_413, 413)


class TestDashboardTrackBEndpoint(_DashboardServerTestMixin, unittest.TestCase):
    """Tests POST /api/track-b weighted/unweighted modes, partitioning, and 400 errors."""

    def test_track_b_weighted_and_partitioning(self) -> None:
        st, _, body = self.request(
            "POST",
            "/api/track-b",
            body={"n": 12, "distribution": "bursty", "seed": 42},
        )
        self.assertEqual(st, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["track"], "B")
        self.assertFalse(data["unweighted"])

        by_key = {r["key"]: r for r in data["results"]}
        for key in ("dp", "eft", "mwf", "sdf", "density", "est", "brute_force"):
            self.assertIn(key, by_key)
        self.assertAlmostEqual(by_key["brute_force"]["total_weight"], by_key["dp"]["total_weight"], places=3)

        part = data["partitioning"]
        self.assertGreaterEqual(part["num_machines"], part["max_concurrency"])
        self.assertGreaterEqual(part["num_machines"], 1)
        self.assertGreater(part["utilization"], 0.0)
        self.assertLessEqual(part["utilization"], 1.0)
        assigned = [jid for jids in part["machines"].values() for jid in jids]
        self.assertEqual(sorted(assigned), list(range(1, 13)))

    def test_track_b_unweighted_and_n_over_18(self) -> None:
        st, _, body = self.request(
            "POST",
            "/api/track-b",
            body={"n": 10, "distribution": "uniform", "seed": 42, "unweighted": True},
        )
        self.assertEqual(st, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["unweighted"])
        for job in data["jobs"]:
            self.assertAlmostEqual(job["weight"], 1.0, places=4)
        by_key = {r["key"]: r for r in data["results"]}
        self.assertAlmostEqual(by_key["eft"]["total_weight"], by_key["dp"]["total_weight"], places=4)

        st_big, _, body_big = self.request(
            "POST",
            "/api/track-b",
            body={"n": 25, "distribution": "correlated", "seed": 42},
        )
        self.assertEqual(st_big, 200)
        by_big = {r["key"]: r for r in json.loads(body_big.decode("utf-8"))["results"]}
        self.assertNotIn("brute_force", by_big)

    def test_track_b_validation_400(self) -> None:
        for payload in (
            {"n": 0, "distribution": "uniform"},
            {"n": 101, "distribution": "uniform"},
            {"n": True, "distribution": "uniform"},
            {"n": 10, "distribution": "bad_dist"},
            {"n": 10, "distribution": "uniform", "unweighted": "yes"},
        ):
            with self.subTest(payload=payload):
                st, _, _ = self.request("POST", "/api/track-b", body=payload)
                self.assertEqual(st, 400)


class TestDashboardVerifyEndpoint(_DashboardServerTestMixin, unittest.TestCase):
    """Tests POST /api/verify differential verification and bounds validation."""

    def test_verify_passes_and_reports_breakdown(self) -> None:
        st, _, body = self.request(
            "POST",
            "/api/verify",
            body={"instances": 2, "max_n": 6, "seed": 42},
        )
        self.assertEqual(st, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertTrue(data["passed"])
        self.assertTrue(data["all_passed"])
        self.assertEqual(data["total_checks"], 18)
        self.assertEqual(data["passed_checks"], 18)
        self.assertEqual(data["failed_checks"], 0)
        self.assertGreaterEqual(data["elapsed_ms"], 0.0)
        self.assertEqual(data["failures"], [])
        self.assertTrue(data["track_a"]["passed"])
        self.assertTrue(data["track_b"]["passed"])
        self.assertEqual(len(data["track_a"]["by_distribution"]), 5)
        self.assertEqual(len(data["track_b"]["by_distribution"]), 4)

    def test_verify_small_max_n_and_invalid_bounds_400(self) -> None:
        st_min, _, body_min = self.request(
            "POST",
            "/api/verify",
            body={"instances": 1, "max_n": 1, "seed": 42},
        )
        self.assertEqual(st_min, 200)
        self.assertTrue(json.loads(body_min.decode("utf-8"))["passed"])

        for bad in (
            {"instances": 0, "max_n": 8},
            {"instances": 21, "max_n": 8},
            {"instances": True, "max_n": 8},
            {"instances": 2, "max_n": 0},
            {"instances": 2, "max_n": 19},
            {"instances": 2, "max_n": False},
        ):
            with self.subTest(bad=bad):
                st, _, _ = self.request("POST", "/api/verify", body=bad)
                self.assertEqual(st, 400)


class TestDashboardSPAStatic(unittest.TestCase):
    """Tests static HTML/JS integrity, ARIA accessibility, schema bindings, and JS syntax."""

    def test_spa_html_structure_bindings_and_js_syntax(self) -> None:
        html_path = PROJECT_ROOT / "web_dashboard" / "index.html"
        html_text = html_path.read_text(encoding="utf-8")

        checker = _StaticHTMLChecker()
        checker.feed(html_text)
        checker.close()

        self.assertEqual(checker.unbalanced_errors, [])
        self.assertEqual(checker.tag_stack, [])
        self.assertIsNone(re.search(r"\b(?:TODO|FIXME|TBD)\b", html_text))

        for panel_id in ("track-a", "track-b", "oracle", "figures"):
            self.assertIn(panel_id, checker.panel_ids)

        self.assertIn("tablist", checker.aria_roles)
        self.assertIn("tab", checker.aria_roles)
        self.assertIn("tabpanel", checker.aria_roles)
        self.assertGreater(len(checker.aria_live_ids), 0)

        self.assertEqual(checker.inputs["a-cap"].get("min"), "0")
        self.assertEqual(checker.inputs["v-maxn"].get("max"), "18")

        self.assertEqual(
            set(checker.select_options.get("a-dist", [])),
            {
                "uncorrelated",
                "weakly_correlated",
                "strongly_correlated",
                "inverse_strongly_correlated",
                "subset_sum",
            },
        )

        js = "\n".join(checker.scripts)
        defined_functions = set(
            re.findall(r"(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", js)
        )
        referenced_ids = set(
            re.findall(r"document\.getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", js)
        )

        for fn_name in checker.onclick_calls:
            self.assertIn(fn_name, defined_functions, f"Missing onclick handler function: {fn_name}")
        for elem_id in referenced_ids:
            self.assertIn(elem_id, checker.ids, f"Missing HTML id referenced in JS: {elem_id}")

        self.assertNotIn("alert(", js)
        self.assertIn("escapeHtml", defined_functions)
        self.assertIn("escapeHtml(", js)
        self.assertIn("try", js)
        self.assertIn("catch", js)
        self.assertIn("seeds_count", js)
        self.assertIn("track_a_significance_tests", js)
        self.assertIn("data.scaling", js)
        self.assertIn("unweighted", html_text.lower())
        self.assertIn("partitioning", html_text.lower())

        node_bin = shutil.which("node")
        if node_bin is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                js_file = Path(tmpdir) / "dashboard_inline.js"
                js_file.write_text(js, encoding="utf-8")
                proc = subprocess.run(
                    [node_bin, "--check", str(js_file)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"node --check failed:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
