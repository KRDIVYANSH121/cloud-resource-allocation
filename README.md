# Cloud Resource Allocation: Algorithmic Solvers, Empirical Scaling & Multi-Tier Schedulers (Project P5)

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Tests Status](https://img.shields.io/badge/tests-194%20passed%20(100%25)-brightgreen.svg)]()
[![Oracle Verification](https://img.shields.io/badge/oracle%20verification-n%20%E2%89%A4%2020%20(100%25)-success.svg)]()
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20external%20(stdlib%20only)-blueviolet.svg)]()
[![Paper Format](https://img.shields.io/badge/paper-IEEE%20two--column%20(IEEEtran)-informational.svg)]()

A modular, high-reliability Python algorithmic framework and empirical research suite for **Cloud Resource Allocation**, featuring a **Unified Dual-Track Architecture** spanning spatial host capacity packing and temporal interval scheduling.

---

## Table of Contents
1. [Executive Summary & Problem Background](#executive-summary--problem-background)
2. [Unified Architecture Diagram](#unified-architecture-diagram)
3. [System Requirements & Installation](#system-requirements--installation)
4. [CLI Quickstart & Command Reference](#cli-quickstart--command-reference)
   - [Track A: Knapsack VM Allocation (`track-a`)](#track-a-knapsack-vm-allocation-track-a)
   - [Track B: Weighted Interval Scheduling (`track-b`)](#track-b-weighted-interval-scheduling-track-b)
   - [Automated Oracle Verification (`verify`)](#automated-oracle-verification-verify)
   - [Advanced-Tier Extension Experiments (`experiment`)](#advanced-tier-extension-experiments-experiment)
   - [Empirical Scaling Benchmarks (`benchmark`)](#empirical-scaling-benchmarks-benchmark)
   - [Publication Figure Generator (`plot`)](#publication-figure-generator-plot)
5. [Automated Test Suite Execution Guide](#automated-test-suite-execution-guide)
6. [Benchmark & Experiment Reproduction Guide](#benchmark--experiment-reproduction-guide)
7. [Repository Structure & Paper Assets Overview](#repository-structure--paper-assets-overview)
8. [Theoretical Derivations & Academic Publications](#theoretical-derivations--academic-publications)

---

## Executive Summary & Problem Background

In hyperscale cloud data centers (e.g., Google Cloud, AWS, Microsoft Azure), cluster resource managers such as Google Borg, Kubernetes, and Apache Mesos allocate millions of virtual machines and containerized tasks daily. Scheduling decisions operate across two complementary physical dimensions:

1. **Spatial Server Capacity Packing (Track A)**: Multi-tenant server hosts possess finite bottleneck physical capacities $W$ (e.g., vCPUs, RAM, GPU memory). Incoming Virtual Machine (VM) reservation requests require discrete resource quantities $w_i$ and generate revenue or priority utility $v_i$. The cluster manager must select an admissible subset of requests that maximizes total revenue without exceeding host capacity. This maps to the **0/1 Knapsack Problem** (NP-hard) and its **Fractional Linear Programming (LP) Relaxation**.
2. **Temporal Task Scheduling (Track B)**: Dedicated, non-preemptive accelerators (e.g., TPU pods, quantum simulators, bare-metal GPU clusters) receive batch tasks demanding execution across continuous time windows $[s_i, f_i)$ with priority weights $v_i$. Scheduling non-overlapping jobs to maximize total priority or provisioning the minimum machine pool maps to **Weighted Interval Scheduling (WIS)** and **Multi-Machine Interval Partitioning**.

This codebase provides provably optimal and approximate solvers, a zero-dependency CLI harness, deterministic pseudo-random seed management, automated brute-force verification oracles ($n \le 20$), high-precision nanosecond benchmarking, publication figure generators, and a complete IEEE conference paper draft.

---

## Unified Architecture Diagram

```
===================================================================================================
                          CLOUD RESOURCE ALLOCATION ARCHITECTURE (PROJECT P5)
===================================================================================================

                        +-------------------------------------------------+
                        |        Cloud Workload Ingestion / Client API    |
                        +-------------------------------------------------+
                                                 |
         +---------------------------------------+---------------------------------------+
         |                                                                               |
         v                                                                               v
+----------------------------------+                            +----------------------------------+
|   TRACK A: SPATIAL PACKING       |                            |   TRACK B: TEMPORAL SCHEDULING   |
|   (Knapsack VM Allocation)       |                            |   (Weighted Interval Scheduling) |
+----------------------------------+                            +----------------------------------+
| - VMRequest(id, demand, value)   |                            | - JobInterval(id, start, finish) |
| - KnapsackInstance(requests, W)  |                            | - IntervalInstance(jobs)         |
|                                  |                            |                                  |
| Solvers:                         |                            | Solvers:                         |
|  * 0/1 DP (2D Table)     O(nW)   |                            |  * WIS DP (Bisect p(i)) O(n log n)|
|  * 0/1 DP (1D Space-Opt) O(nW)   |                            |  * Greedy Heuristics:            |
|  * Fractional LP Greedy  O(nlogn)|                            |    - Earliest Finish Time (EFT)  |
|  * Modified Greedy (2x)  O(nlogn)|                            |    - Earliest Start Time (EST)   |
|  * Density Greedy Heuristic      |                            |    - Shortest Duration First(SDF)|
|  * Brute-Force Oracle    O(n 2^n)|                            |    - Maximum Weight First (MWF)  |
|                                  |                            |  * Multi-Machine Partitioning    |
| Generators (Martello-Toth):      |                            |  * Brute-Force Oracle    O(n 2^n)|
|  * Uncorrelated                  |                            |                                  |
|  * Weakly Correlated             |                            | Generators (Workload Traces):    |
|  * Strongly Correlated           |                            |  * Uniform Arrival & Duration    |
|  * Inverse Strongly Correlated   |                            |  * Bursty Pareto (Google Traces) |
|  * Subset Sum                    |                            |  * Duration-Correlated Weights   |
+----------------------------------+                            +----------------------------------+
         |                                                                               |
         +---------------------------------------+---------------------------------------+
                                                 |
                                                 v
+--------------------------------------------------------------------------------------------------+
|                                    CORE INFRASTRUCTURE                                           |
+--------------------------------------------------------------------------------------------------+
|  * SeedManager: Centralized deterministic RNG with reproducible stage-derived seeds              |
|  * OracleVerifier: Automated ground-truth correctness testing against 2^n exhaustive oracles     |
|  * High-Precision Benchmark Runner: Monotonic nanosecond timing, GC suppression, warmup loops    |
|  * Zero-Dependency Argparse CLI: Unified multi-command toolchain (cloud-alloc)                   |
+--------------------------------------------------------------------------------------------------+
         |                                       |                                       |
         v                                       v                                       v
+-------------------+                   +-------------------+                   +-------------------+
| AUTOMATED TESTS   |                   | EMPIRICAL DATA    |                   | ACADEMIC PAPER    |
| (194 Unit/E2E/    |                   | (3,450 records,   |                   | (IEEEtran 2-col,  |
|  Reproducibility) |                   |  curve fits R^2)  |                   |  Report, BibTeX)  |
+-------------------+                   +-------------------+                   +-------------------+
===================================================================================================
```

---

## System Requirements & Installation

### Requirements
- **Python Runtime**: Python 3.10, 3.11, or 3.12 (standard library only for core execution).
- **Operating System**: Windows, macOS, or Linux.
- **Dependencies**: **Zero external dependencies required** for the core solver library, CLI, oracle verifier, benchmarks, and plot generator. Standard library modules (`math`, `random`, `time`, `bisect`, `heapq`, `argparse`, `json`, `csv`, `zlib`, `struct`) power all components.
- **Optional Development Tool**: `pytest` for automated test discovery.

### Installation

Clone the repository and inspect the environment:
```bash
git clone https://github.com/cloud-resource-allocation/cloud-allocation.git
cd cloud_resource_allocation

# Verify Python version
python --version  # Must be >= 3.10
```

Editable installation (optional):
```bash
pip install -e .
```

Verify that the CLI executable is ready:
```bash
python -m cloud_resource_allocation.cli --help
```

---

## CLI Quickstart & Command Reference

The unified CLI harness (`cloud-alloc` or `python -m cloud_resource_allocation.cli`) provides six specialized subcommands.

### Track A: Knapsack VM Allocation (`track-a`)
Solves spatial server packing for VM requests under physical host capacity limits.

```bash
python -m cloud_resource_allocation.cli track-a --algorithm dp --n 10 --capacity 50 --distribution uncorrelated --seed 42
```
**Example Output**:
```
============================================================
  Track A: Spatial Capacity Packing (Knapsack VM Allocation)
============================================================
Algorithm:        dp
Items (n):        10
Host Capacity:    50
Distribution:     uncorrelated
Random Seed:      42
------------------------------------------------------------
Admitted VMs:     4 / 10
Selected IDs:     [2, 4, 9, 10]
Total Demand:     50 / 50 (100.0% utilization)
Total Value:      145.0000
Solver Time:      0.039 ms (39,000 ns)
Exact Solution:   True
============================================================
```

Supported algorithms: `dp`, `dp-1d`, `fractional`, `modified-greedy`, `density-greedy`, `brute-force`.  
Supported distributions: `uncorrelated`, `weakly-correlated`, `strongly-correlated`, `inverse-strongly-correlated`, `subset-sum`.

---

### Track B: Weighted Interval Scheduling (`track-b`)
Solves temporal execution scheduling on dedicated accelerators across continuous execution windows.

```bash
python -m cloud_resource_allocation.cli track-b --algorithm dp --n 10 --distribution uniform --seed 42
```
**Example Output**:
```
============================================================
  Track B: Temporal Conflict Scheduling (Interval Scheduling)
============================================================
Algorithm:        dp
Total Jobs (n):   10
Distribution:     uniform
Random Seed:      42
------------------------------------------------------------
Scheduled Jobs:   8 / 10
Selected IDs:     [5, 2, 6, 1, 8, 7, 3, 9]
Total Weight:     410.0000
Solver Time:      0.012 ms (11,900 ns)
Exact Solution:   True
============================================================
```

Supported algorithms: `dp`, `eft`, `est`, `sdf`, `mwf`, `partitioning`, `brute-force`.  
Supported distributions: `uniform`, `bursty`, `correlated`.

---

### Automated Oracle Verification (`verify`)
Executes ground-truth validation comparing dynamic programming against exhaustive $O(n 2^n)$ brute-force oracles and verifying mathematical invariants.

```bash
python -m cloud_resource_allocation.cli verify --track both --instances 10 --max-n 16 --seed 42
```
**Example Output**:
```
=================================================================
  Automated Brute-Force Oracle & Invariant Verification Suite
=================================================================
Track:           BOTH
Instances:       10 per track/distribution
Max n:           16 (within 2^20 complexity limit)
Base Seed:       42
-----------------------------------------------------------------
  [Track A] PASS: Completed 50 instances across all distributions.
  [Track B] PASS: Completed 40 instances (including unweighted EFT checks).
-----------------------------------------------------------------
Verification Result: 90 / 90 passed.
ALL ORACLE & INVARIANT VERIFICATION CHECKS PASSED SUCCESSFULLY (PASS).
=================================================================
```

---

### Advanced-Tier Extension Experiments (`experiment`)
Executes the multi-seed statistical experiment suite evaluating heuristic optimality gaps, capacity sensitivity $\alpha$, and bursty workload match rates across 10 random seeds.

```bash
# Run full suite (3,450 records across 10 seeds)
python -m cloud_resource_allocation.cli experiment --track both --seeds 10

# Or execute fast verification mode (2 seeds, smaller n)
python -m cloud_resource_allocation.cli experiment --quick
```
Generated data is saved to `data/experiments/` in structured CSV and JSON formats:
- `data/experiments/track_a_correlation_gaps.csv`
- `data/experiments/track_a_capacity_scaling.csv`
- `data/experiments/track_b_greedy_match_rates.csv`
- `data/experiments/summary_statistics.json`

---

### Empirical Scaling Benchmarks (`benchmark`)
Runs the high-precision nanosecond scaling benchmark suite measuring execution times across problem sizes $n \in [4, 10{,}000]$ and capacities $W \in [100, 10{,}000]$:

```bash
python -m cloud_resource_allocation.cli benchmark --suite all --trials 5 --seed 42
```
Outputs curve fit parameters ($R^2$, RMSE, empirical exponents) to `data/benchmarks/scaling_benchmarks.json`.

---

### Publication Figure Generator (`plot`)
Renders all 6 IEEE conference figures in vector PDF, vector SVG, and 300 DPI raster PNG formats:

```bash
python -m cloud_resource_allocation.cli plot --input data/benchmarks/scaling_benchmarks.json --output-dir paper/figures
```
Figures generated:
- `fig1_runtime_scaling_bruteforce.{pdf,png,svg}`: Brute-Force $O(n 2^n)$ scaling ($R^2 = 0.9893$).
- `fig2_runtime_scaling_dp_greedy.{pdf,png,svg}`: 0/1 DP vs. Modified Greedy & WIS DP ($n \le 10{,}000$).
- `fig3_dp_scaling_vs_W.{pdf,png,svg}`: Pseudo-polynomial scaling vs. capacity $W$ ($R^2 = 0.9904$).
- `fig4_optimality_gap_distributions.{pdf,png,svg}`: Martello-Toth correlation distributions.
- `fig5_capacity_scaling_alpha.{pdf,png,svg}`: Optimality gap vs. capacity ratio $\alpha$.
- `fig6_runtime_vs_quality_pareto.{pdf,png,svg}`: Dispatch latency vs. optimality Pareto frontier.

---

## Automated Test Suite Execution Guide

The test suite contains 194 automated test cases covering unit logic, mathematical invariants, oracle ground-truth equivalence, deterministic seed reproducibility, CLI end-to-end flows, and multi-tier boundary conditions.

Execute tests using standard `unittest`:
```bash
python -m unittest discover tests -v
```

Or using `pytest`:
```bash
pytest tests/ -v
```

Expected result:
```
============================ 194 passed in 15.91s =============================
```

### Test Hierarchy
1. `tests/test_track_a_solvers.py`: Verification of 0/1 DP, 1D DP, Fractional LP, Modified Greedy, and Brute-Force Oracle on small instances ($n \le 20$).
2. `tests/test_track_b_solvers.py`: Verification of WIS DP (predecessor bisection), greedy dispatch rules, unweighted EFT optimality, interval partitioning, and brute-force equivalence.
3. `tests/test_reproducibility.py`: Multi-seed determinism checks ensuring identical bitwise outputs given matching random seeds.
4. `tests/test_cli.py`: End-to-end functional testing of all CLI subcommands and JSON output formatting.
5. `tests/test_benchmark_runner.py` & `test_plot_generator.py`: Benchmarking engine and publication figure rendering integrity checks.
6. `tests/e2e/test_tier[1-4]_*.py`: Boundary and corner tests, cross-track interactions, and real-world trace models.

---

## Benchmark & Experiment Reproduction Guide

To reproduce all experimental results, statistical tables, and publication figures from scratch:

```bash
# Step 1: Execute Advanced-Tier Extension Experiments (10 seeds)
python benchmarks/run_extension_experiments.py --seeds 10

# Step 2: Execute High-Precision Runtime Scaling Benchmarks
python benchmarks/run_scaling_benchmarks.py --suite all --trials 5

# Step 3: Render All Publication Figures (PDF, PNG, SVG)
python scripts/generate_plots.py
```

### Key Statistical Highlights from Experiments
- **Knapsack Greedy Degradation under Correlation**: Strong value-demand correlation induces statistically significant degradation in greedy optimality ($p = 0.000902 < 0.001$, paired $t$-test; $p = 0.008045 < 0.01$, Wilcoxon signed-rank test).
- **Asymptotic Bound Verification**: Empirical scaling curves closely match theoretical bounds with $R^2 > 0.988$:
  - Brute Force ($n \le 20$): $R^2 = 0.9893$, empirical growth exponent $k = 1.0804 \approx 1.0$.
  - 0/1 Knapsack DP vs $n$: $R^2 = 0.9988$, linear exponent $0.9059 \approx 1.0$.
  - 0/1 Knapsack DP vs $W$: $R^2 = 0.9904$, linear exponent $1.2495 \approx 1.0$.
  - Modified Greedy vs $n$: $R^2 = 0.9898$, $n \log n$ exponent $1.1391 \approx 1.0$.
  - WIS DP vs $n$: $R^2 = 0.9883$, $n \log n$ exponent $1.1470 \approx 1.0$.

---

## Repository Structure & Paper Assets Overview

```
c:\Users\darkp\OneDrive\Desktop\cloud_resource_allocation/
├── README.md                          # Comprehensive project documentation
├── pyproject.toml                     # Python project packaging metadata
│
├── cloud_resource_allocation/         # Core algorithmic Python package
│   ├── __init__.py
│   ├── cli.py                         # Unified argparse CLI harness
│   ├── core/                          # Shared architectural infrastructure
│   │   ├── __init__.py
│   │   ├── models.py                  # VMRequest, JobInterval, Results dataclasses
│   │   ├── seed_manager.py            # Deterministic pseudo-random seed manager
│   │   ├── oracle_verifier.py         # Automated brute-force verification harness
│   │   └── benchmark_runner.py        # Nanosecond monotonic timing engine
│   ├── track_a/                       # Spatial Knapsack VM Allocation
│   │   ├── __init__.py
│   │   ├── models.py                  # KnapsackInstance dataclass
│   │   ├── solvers.py                 # 0/1 DP (2D/1D), Fractional, Modified Greedy, BF
│   │   └── generators.py              # Martello-Toth & Pisinger workload generators
│   └── track_b/                       # Temporal Weighted Interval Scheduling
│       ├── __init__.py
│       ├── models.py                  # IntervalInstance dataclass
│       ├── solvers.py                 # WIS DP (bisect p(i)), Greedy heuristics, Partitioning
│       └── generators.py              # Synthetic & Pareto bursty workload generators
│
├── benchmarks/                        # Experiment execution scripts
│   ├── run_scaling_benchmarks.py      # Runtime scaling vs. theoretical complexity
│   └── run_extension_experiments.py   # R3 Advanced-Tier experiments (10 seeds)
│
├── scripts/
│   └── generate_plots.py              # 300 DPI vector publication figure generator
│
├── data/                              # Experimental datasets & benchmarks
│   ├── benchmarks/
│   │   └── scaling_benchmarks.json    # Nanosecond measurements & regression curve fits
│   └── experiments/
│       ├── summary_statistics.json    # Aggregated stats, means, std devs, p-values
│       ├── track_a_correlation_gaps.csv
│       ├── track_a_capacity_scaling.csv
│       └── track_b_greedy_match_rates.csv
│
├── docs/
│   └── THEORETICAL_ANALYSIS.md        # Mathematical treatise, proofs & worked steps
│
├── paper/                             # IEEE Conference Paper Assets
│   ├── IEEE_Conference_Paper.tex      # Full 4-6 page IEEE conference paper draft
│   ├── IEEEtran.cls                   # IEEE LaTeX class template
│   ├── references.bib                 # 16 authentic academic BibTeX citations
│   ├── REPORT.md                      # Comprehensive companion Markdown report
│   └── figures/                       # Publication-grade figures (PDF, PNG, SVG)
│       ├── fig1_runtime_scaling_bruteforce.{pdf,png,svg}
│       ├── fig2_runtime_scaling_dp_greedy.{pdf,png,svg}
│       ├── fig3_dp_scaling_vs_W.{pdf,png,svg}
│       ├── fig4_optimality_gap_distributions.{pdf,png,svg}
│       ├── fig5_capacity_scaling_alpha.{pdf,png,svg}
│       └── fig6_runtime_vs_quality_pareto.{pdf,png,svg}
│
└── tests/                             # 194-test automated test suite
    ├── __init__.py
    ├── test_track_a_solvers.py        # Oracle checks (n<=20), edge cases, bounds
    ├── test_track_b_solvers.py        # Oracle checks (n<=20), non-overlap, unweighted EFT
    ├── test_reproducibility.py        # Deterministic seed tests
    ├── test_cli.py                    # CLI end-to-end tests
    ├── test_benchmark_runner.py       # High-precision timer tests
    ├── test_extension_experiments.py  # Statistical experiment engine tests
    ├── test_plot_generator.py         # SVG/PDF/PNG export tests
    └── e2e/                           # Multi-tier corner and real-world tests
```

---

## Theoretical Derivations & Academic Publications

The accompanying research papers and technical reports provide formal mathematical proofs and empirical analyses:

1. **IEEE Conference Paper Draft (`paper/IEEE_Conference_Paper.tex`)**:
   - Formatted in two-column IEEEtran conference style (`\documentclass[conference]{IEEEtran}`).
   - Contains formal equations, theorem statements, proof sketches, empirical tables, figure callouts, and 16 BibTeX citations.
2. **Companion Markdown Report (`paper/REPORT.md`)**:
   - Self-contained, rendered technical report featuring full LaTeX math blocks (`$$ ... $$`), complete data tables, and embedded figure visualizations.
3. **Theoretical Analysis Treatise (`docs/THEORETICAL_ANALYSIS.md`)**:
   - Comprehensive theoretical derivations including fractional exchange arguments, unweighted EFT optimality, pathological greedy counterexamples, 2-approximation bounds, cut-and-paste optimal substructure proofs, and worked asymptotic complexity steps.

---

## License

This project is licensed under the MIT License. Academic and commercial reuse permitted with citation.
