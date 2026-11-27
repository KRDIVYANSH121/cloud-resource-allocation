"""
Standalone Zero-Dependency E2E Test Runner for Cloud Resource Allocation.
Supports Python unittest discovery and execution with formatted progress and summary reports.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import unittest

# Ensure project root is available in sys.path
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def build_test_suite(
    tier1_only: bool = False,
    tier2_only: bool = False,
    tier3_only: bool = False,
    tier4_only: bool = False,
    tier5_only: bool = False,
) -> unittest.TestSuite:
    """Discovers and builds the unittest test suite based on selected tiers."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    e2e_dir = os.path.dirname(__file__)

    tier_files = []
    if tier1_only:
        tier_files.append("test_tier1_feature_coverage.py")
    if tier2_only:
        tier_files.append("test_tier2_boundary_corner.py")
    if tier3_only:
        tier_files.append("test_tier3_cross_feature.py")
    if tier4_only:
        tier_files.append("test_tier4_real_world.py")
    if tier5_only:
        tier_files.append("test_tier5_adversarial_hardening.py")

    if not tier_files:
        # Default: discover and load all test_tier*.py files present in e2e_dir
        for fname in os.listdir(e2e_dir):
            if fname.startswith("test_tier") and fname.endswith(".py"):
                tier_files.append(fname)

    for fname in sorted(tier_files):
        fpath = os.path.join(e2e_dir, fname)
        if os.path.exists(fpath):
            mod_name = f"tests.e2e.{fname[:-3]}"
            try:
                discovered = loader.loadTestsFromName(mod_name)
                suite.addTests(discovered)
            except Exception as e:
                print(f"[WARNING] Failed to load {mod_name}: {e}", file=sys.stderr)

    return suite


def main() -> int:
    parser = argparse.ArgumentParser(
        description="E2E Test Runner for Cloud Resource Allocation (Project P5)"
    )
    parser.add_argument(
        "--tier1-only",
        action="store_true",
        help="Run only Tier 1 Feature Coverage tests",
    )
    parser.add_argument(
        "--tier2-only",
        action="store_true",
        help="Run only Tier 2 Boundary & Corner Case tests",
    )
    parser.add_argument(
        "--tier3-only",
        action="store_true",
        help="Run only Tier 3 Cross-Feature Interaction tests",
    )
    parser.add_argument(
        "--tier4-only",
        action="store_true",
        help="Run only Tier 4 Real-World Workload tests",
    )
    parser.add_argument(
        "--tier5-only",
        action="store_true",
        help="Run only Tier 5 Adversarial Hardening tests",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=True,
        help="Enable verbose test output (default: True)",
    )
    parser.add_argument(
        "-f", "--failfast",
        action="store_true",
        help="Stop test run on first failure or error",
    )

    args = parser.parse_args()

    suite = build_test_suite(
        tier1_only=args.tier1_only,
        tier2_only=args.tier2_only,
        tier3_only=args.tier3_only,
        tier4_only=args.tier4_only,
        tier5_only=args.tier5_only,
    )

    total_count = suite.countTestCases()
    print("=" * 70)
    print(" CLOUD RESOURCE ALLOCATION — E2E TEST RUNNER")
    print("=" * 70)
    print(f"Discovered {total_count} test cases across requested tiers.")
    print("-" * 70)

    verbosity = 2 if args.verbose else 1
    runner = unittest.TextTestRunner(
        verbosity=verbosity,
        failfast=args.failfast,
    )

    start_time = time.perf_counter()
    result = runner.run(suite)
    duration = time.perf_counter() - start_time

    print("-" * 70)
    print(f"Execution finished in {duration:.3f} seconds.")
    print(
        f"Ran: {result.testsRun} | Passed: {result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)} | "
        f"Failures: {len(result.failures)} | Errors: {len(result.errors)} | Skipped: {len(result.skipped)}"
    )
    print("=" * 70)

    if result.wasSuccessful():
        print("RESULT: ALL E2E TESTS PASSED SUCCESSFULLY! (Exit code 0)")
        return 0
    else:
        print("RESULT: ONE OR MORE TESTS FAILED! (Exit code 1)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
