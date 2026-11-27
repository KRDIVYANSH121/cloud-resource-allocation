# Theoretical Correctness and Asymptotic Complexity Analysis
## Cloud Resource Allocation: Spatial Capacity Packing and Temporal Interval Scheduling

**Project**: P5 — Cloud Resource Allocation  
**Module**: Milestone 3 Theoretical Treatise  
**Author**: Algorithmic Theory & Benchmark Specialist  
**Standard**: IEEE Publication / ACM Rigor  

---

## 1. Executive Summary & Problem Formulations

Cloud resource allocation in modern heterogeneous data centers encompasses two fundamental physical dimensions:
1. **Spatial Resource Packing (Track A)**: Allocating bounded server physical resources (vCPU cores, RAM, PCIe accelerators) among competing multi-tenant Virtual Machine (VM) reservation requests.
2. **Temporal Resource Scheduling (Track B)**: Scheduling non-preemptive batch jobs and execution intervals on dedicated cluster compute nodes across continuous time horizons to maximize revenue and priority utility.

This treatise provides mathematically rigorous correctness proofs, counterexample analyses, approximation factor bounds, optimal substructure validations, and step-by-step asymptotic complexity derivations for the foundational algorithms across both tracks.

---

### 1.1 Mathematical Formulation: Track A (0/1 Knapsack VM Allocation)

Let a physical server (or cluster node) have a single-dimensional bottleneck capacity $W \in \mathbb{Z}^+$ (representing available physical memory in GiB or normalized vCPU core units). A workload pool of $n$ incoming VM allocation requests is denoted by:
$$\mathcal{I} = \{1, 2, \dots, n\}$$
Each VM request $i \in \mathcal{I}$ is characterized by a tuple:
$$(w_i, v_i)$$
where:
- $w_i \in \mathbb{Z}^+$ denotes the discrete resource demand ($w_i > 0$).
- $v_i \in \mathbb{R}^+$ denotes the economic utility, revenue, or priority weight ($v_i > 0$).

We define the binary allocation decision variable:
$$x_i \in \{0, 1\} \quad \forall i \in \mathcal{I}$$
where $x_i = 1$ if request $i$ is admitted and hosted on the server, and $x_i = 0$ otherwise.

The **0/1 Knapsack Problem** is formulated as the following binary integer program (BIP):
$$\max_{x} \quad V(x) = \sum_{i=1}^n v_i x_i$$
$$\text{subject to} \quad \sum_{i=1}^n w_i x_i \le W$$
$$x_i \in \{0, 1\} \quad \forall i \in \{1, \dots, n\}$$

#### Fractional Linear Programming Relaxation (LP Relaxation)
When VM resources can be dynamically sliced or preemptively leased in continuous fractions $x_i \in [0, 1]$, the problem relaxes to:
$$\max_{x} \quad V_{\text{frac}}(x) = \sum_{i=1}^n v_i x_i$$
$$\text{subject to} \quad \sum_{i=1}^n w_i x_i \le W, \quad 0 \le x_i \le 1 \quad \forall i \in \{1, \dots, n\}$$
The optimal objective of this linear program, denoted $V_{\text{OPT}}^{\text{frac}}$, provides a strict theoretical upper bound on the integer optimum $V_{\text{OPT}}$:
$$V_{\text{OPT}} \le V_{\text{OPT}}^{\text{frac}}$$

---

### 1.2 Mathematical Formulation: Track B (Weighted Interval Scheduling)

Let a dedicated compute resource (such as a high-performance GPU instance, tensor processing unit, or quantum simulator) be requested by a set of $n$ non-preemptive job tasks:
$$\mathcal{J} = \{1, 2, \dots, n\}$$
Each task $i \in \mathcal{J}$ is specified by an execution window and utility weight:
$$(s_i, f_i, v_i)$$
where:
- $s_i \in \mathbb{R}$ is the job release/start time.
- $f_i \in \mathbb{R}$ is the job completion/finish time ($s_i < f_i$).
- $v_i \in \mathbb{R}^+$ is the job priority weight or value ($v_i > 0$).

Two jobs $i, j \in \mathcal{J}$ ($i \neq j$) are defined to be **compatible** (non-conflicting) if and only if their half-open execution intervals $[s_i, f_i)$ and $[s_j, f_j)$ are disjoint:
$$[s_i, f_i) \cap [s_j, f_j) = \emptyset \iff f_i \le s_j \quad \text{or} \quad f_j \le s_i$$

A subset of jobs $\mathcal{S} \subseteq \mathcal{J}$ is mutually compatible if every distinct pair in $\mathcal{S}$ is compatible. The **Weighted Interval Scheduling (WIS)** problem seeks an optimal subset $\mathcal{S}^* \subseteq \mathcal{J}$ maximizing aggregate weight:
$$\max_{\mathcal{S} \subseteq \mathcal{J}} \quad W(\mathcal{S}) = \sum_{i \in \mathcal{S}} v_i \quad \text{subject to} \quad [s_i, f_i) \cap [s_j, f_j) = \emptyset \quad \forall i, j \in \mathcal{S}, i \neq j$$

---

## 2. Greedy Correctness and Exchange Arguments

### 2.1 Exchange Argument Proof: Fractional Knapsack Greedy-Choice Property

In the fractional relaxation, we define the **value density** (unit revenue) of item $i$ as:
$$d_i = \frac{v_i}{w_i}$$
Without loss of generality, index the items in non-increasing order of value density:
$$d_1 \ge d_2 \ge \dots \ge d_n > 0$$

#### Greedy Selection Rule
The greedy algorithm inspects items in sorted index order $1, 2, \dots, n$. It greedily sets $x_i = 1$ as long as the cumulative demand does not exceed $W$. When encountering the critical item (or break item) $b$ such that $\sum_{j=1}^{b-1} w_j \le W < \sum_{j=1}^b w_j$, it allocates the exact remaining fractional capacity:
$$x_b = \frac{W - \sum_{j=1}^{b-1} w_j}{w_b} \in [0, 1)$$
and sets $x_k = 0$ for all $k > b$.

Let $X^G = (x_1^G, x_2^G, \dots, x_n^G)$ denote this greedy allocation vector.

#### Theorem 1 (Optimality of Fractional Greedy)
*The greedy allocation vector $X^G$ is an optimal solution to the continuous fractional knapsack problem.*

#### Proof (Step-by-Step Exchange Argument)
1. **Hypothesis**: Suppose for contradiction that $X^G$ is not optimal. Let $X^* = (x_1^*, x_2^*, \dots, x_n^*)$ be an optimal feasible allocation that maximizes total value $V(X^*) = \sum_{i=1}^n v_i x_i^*$. Among all optimal solutions, choose $X^*$ such that the index of the first item where $X^*$ disagrees with $X^G$ is maximized.
2. **Identification of Discrepancy**: If $X^* = X^G$, the proof is complete. Otherwise, let $k \in \{1, \dots, n\}$ be the smallest index such that $x_k^* \neq x_k^G$.
   - By definition of greedy ordering:
     - For all $j < k$, $x_j^* = x_j^G = 1$.
     - At index $k$, greedy took as much as capacity allowed. Therefore, it must be that:
       $$x_k^G > x_k^*$$
3. **Existence of Compensating Item**:
   Both solutions are feasible: $\sum_{i=1}^n w_i x_i^* \le W$ and $\sum_{i=1}^n w_i x_i^G = W$ (assuming $\sum_{i=1}^n w_i \ge W$; if total demand $\le W$, all $x_i=1$ and trivial).
   Because $x_k^G > x_k^*$ and for all $j < k$, $x_j^G = x_j^* = 1$, the remaining capacity available for items with indices $> k$ in $X^*$ is strictly greater than in $X^G$:
   $$\sum_{j > k} w_j x_j^* = W - \sum_{j < k} w_j x_j^* - w_k x_k^* = W - \sum_{j < k} w_j x_j^G - w_k x_k^* > W - \sum_{j < k} w_j x_j^G - w_k x_k^G \ge 0$$
   Therefore, there must exist at least one index $j > k$ such that:
   $$x_j^* > 0$$
4. **Finite Exchange Construction**:
   We construct a perturbed allocation $X'$ by shifting an infinitesimal resource mass $\Delta w > 0$ from item $j$ to item $k$:
   $$\Delta w = \min\left(w_k(x_k^G - x_k^*), \, w_j x_j^*\right) > 0$$
   Define the modified allocation vector $X' = (x_1', \dots, x_n')$ as:
   $$x_k' = x_k^* + \frac{\Delta w}{w_k}, \qquad x_j' = x_j^* - \frac{\Delta w}{w_j}, \qquad x_i' = x_i^* \quad \forall i \notin \{k, j\}$$
5. **Feasibility Invariance**:
   $$\sum_{i=1}^n w_i x_i' = \sum_{i=1}^n w_i x_i^* + w_k \left(\frac{\Delta w}{w_k}\right) - w_j \left(\frac{\Delta w}{w_j}\right) = \sum_{i=1}^n w_i x_i^* \le W$$
   By choice of $\Delta w$, $0 \le x_k' \le x_k^G \le 1$ and $0 \le x_j' \le x_j^* \le 1$. Thus, $X'$ is strictly feasible.
6. **Objective Value Delta**:
   The change in aggregate utility is:
   $$\Delta V = V(X') - V(X^*) = v_k \left(\frac{\Delta w}{w_k}\right) - v_j \left(\frac{\Delta w}{w_j}\right) = \Delta w \left(\frac{v_k}{w_k} - \frac{v_j}{w_j}\right) = \Delta w (d_k - d_j)$$
   Because items are sorted by non-increasing density and $k < j$, we have:
   $$d_k \ge d_j \implies d_k - d_j \ge 0 \implies \Delta V \ge 0$$
   Consequently, $V(X') \ge V(X^*)$.
   Since $X^*$ was optimal, $V(X')$ cannot strictly exceed $V(X^*)$, so $\Delta V = 0$ and $V(X') = V(X^*)$, meaning $X'$ is also optimal.
7. **Convergence**:
   In $X'$, either $x_k' = x_k^G$ or $x_j' = 0$. In either case, the total variation distance $\sum_{i=1}^n |x_i - x_i^G|$ is strictly decreased. Repeating this exchange at most $n$ times transforms $X^*$ into $X^G$ without reducing total value:
   $$V(X^G) = V(X^*) = V_{\text{OPT}}^{\text{frac}}$$
   Hence, $X^G$ is optimal. $\blacksquare$

---

### 2.2 Unweighted Interval Scheduling: Optimality of Earliest Finish Time (EFT)

For the unweighted case where $v_i = 1$ for all jobs, selecting jobs in order of **Earliest Finish Time (EFT)** is provably optimal.

#### Theorem 2 (Optimality of EFT)
*Let $\mathcal{S}_{EFT} = \{i_1, i_2, \dots, i_k\}$ be the greedy schedule produced by sorting jobs by finish time $f_i$ ascending and iteratively accepting the next compatible job. Then $|\mathcal{S}_{EFT}| = |\mathcal{S}^*|$ for any optimal compatible set $\mathcal{S}^*$.*

#### Proof (Mathematical Induction & Exchange)
Let $\mathcal{O} = \{j_1, j_2, \dots, j_m\}$ be an optimal compatible set of jobs sorted by finish time, with $m \ge k$.
We prove by induction on $r \in \{1, \dots, k\}$ that $f(i_r) \le f(j_r)$:
- **Base Step ($r=1$)**: The greedy algorithm selects $i_1$ having the globally minimal finish time among all jobs in $\mathcal{J}$. Therefore, $f(i_1) \le f(j_1)$.
- **Inductive Step**: Assume $f(i_{r-1}) \le f(j_{r-1})$. Since $\mathcal{O}$ is compatible, job $j_r$ begins after $j_{r-1}$ finishes:
  $$s(j_r) \ge f(j_{r-1}) \ge f(i_{r-1})$$
  Thus, job $j_r$ is compatible with the first $r-1$ jobs of $\mathcal{S}_{EFT}$. Since the greedy algorithm selects the available compatible job with earliest finish time, it chooses $i_r$ such that $f(i_r) \le f(j_r)$.
- **Cardinality Equivalence**: If $m > k$, job $j_{k+1}$ is compatible with $j_k$, so $s(j_{k+1}) \ge f(j_k) \ge f(i_k)$. Job $j_{k+1}$ was available and compatible after $i_k$, so the greedy algorithm could not have stopped at step $k$. Contradiction! Thus $m = k$, proving $|\mathcal{S}_{EFT}| = |\mathcal{S}^*|$. $\blacksquare$

---

## 3. Failure of Greedy Heuristics on Discrete 0/1 Problems

While greedy heuristics achieve optimality on fractional knapsack and unweighted interval scheduling, they fail catastrophically on discrete 0/1 combinatorial problems.

### 3.1 Pathological Counterexample Family for Pure Density Greedy

#### Parameterized Family $\mathcal{F}(W, \epsilon)$
Let the physical server have capacity $W \in \mathbb{Z}^+$ where $W \gg 1$. Consider an instance consisting of $n = 2$ VM requests:
- **Request 1 (Small High-Density VM)**:
  $$w_1 = 1, \quad v_1 = 1 + \epsilon \quad (\text{for } 0 < \epsilon \le 1)$$
  Value density:
  $$d_1 = \frac{1 + \epsilon}{1} = 1 + \epsilon > 1$$
- **Request 2 (Large Bulk VM)**:
  $$w_2 = W, \quad v_2 = W$$
  Value density:
  $$d_2 = \frac{W}{W} = 1.0$$

#### Greedy Execution vs. Optimal Allocation
1. **Density Sorting**: $d_1 = 1 + \epsilon > 1.0 = d_2$.
2. Pure density greedy selects Request 1 first, consuming capacity $w_1 = 1$.
3. Residual capacity remaining:
   $$W_{\text{rem}} = W - 1$$
4. Request 2 demands $w_2 = W$. Because $w_2 > W_{\text{rem}}$, Request 2 is rejected.
5. The pure greedy value achieved is:
   $$V_{\text{dens}} = v_1 = 1 + \epsilon$$
6. The optimal integer solution selects Request 2, with weight $w_2 = W \le W$:
   $$V_{\text{OPT}} = v_2 = W$$

#### Asymptotic Ratio Collapse
The approximation ratio achieved by pure density greedy is:
$$\rho(W) = \frac{V_{\text{dens}}}{V_{\text{OPT}}} = \frac{1 + \epsilon}{W}$$
Taking the asymptotic limit as host capacity $W \to \infty$:
$$\lim_{W \to \infty} \rho(W) = \lim_{W \to \infty} \frac{1 + \epsilon}{W} = 0$$

*Conclusion*: Pure value-density greedy has an **unbounded worst-case approximation ratio** on discrete 0/1 Knapsack instances ($\rho \to 0$).

---

### 3.2 Moderate-Scale Counterexample Family with Blocked Bulk Allocation

Consider another canonical parameter family $\mathcal{K}(k)$ with capacity $W = 2k$ for integer $k \ge 2$, with $n = 3$ requests:
- Request 1: $w_1 = k+1, \ v_1 = k+2 \implies d_1 = \frac{k+2}{k+1} = 1 + \frac{1}{k+1}$
- Request 2: $w_2 = k, \ v_2 = k \implies d_2 = 1.0$
- Request 3: $w_3 = k, \ v_3 = k \implies d_3 = 1.0$

Greedy selection sorts $[1, 2, 3]$. It packs Request 1 ($w_1 = k+1$), leaving $W - (k+1) = k-1$ space. Neither Request 2 nor Request 3 fits ($k > k-1$).
- $V_{\text{greedy}} = k + 2$.
- Optimal allocation selects Requests 2 and 3: total weight $k + k = 2k = W$, total value $V_{\text{OPT}} = 2k$.
- Approximation ratio:
  $$\rho(k) = \frac{k+2}{2k} \xrightarrow{k \to \infty} \frac{1}{2}$$

---

### 3.3 Counterexample for Greedy Heuristics on Weighted Interval Scheduling

On weighted interval scheduling, heuristic dispatching rules (EFT, EST, SDF, MWF) can all be forced into arbitrary suboptimality.
For example, under Earliest Finish Time (EFT):
- Job 1: $[0, 3)$, weight $v_1 = 10$, $f_1 = 3$.
- Job 2: $[2, 5)$, weight $v_2 = 100$, $f_2 = 5$.
- Job 3: $[4, 7)$, weight $v_3 = 10$, $f_3 = 7$.

EFT selects Job 1 ($f_1 = 3$), which conflicts with Job 2. EFT then selects Job 3 ($f_3 = 7$).
- $W(\mathcal{S}_{\text{EFT}}) = v_1 + v_3 = 10 + 10 = 20$.
- Optimal solution selects Job 2 alone: $W(\mathcal{S}^*) = v_2 = 100$.
- Ratio: $20 / 100 = 0.20$. By setting $v_2 = M \gg 1$, the ratio $\frac{20}{M} \to 0$.

---

## 4. The Modified Greedy Algorithm and Provable 2-Approximation

To overcome the $0$-ratio collapse of pure density greedy, the **Modified Greedy** (also known as the $\frac{1}{2}$-approximation heuristic) combines density packing with the single heaviest individual request.

### 4.1 Algorithmic Definition
1. Execute pure density greedy by sorting items such that $\frac{v_1}{w_1} \ge \frac{v_2}{w_2} \ge \dots \ge \frac{v_n}{w_n}$. Let $\mathcal{S}_{\text{dens}}$ be the greedily admitted subset, yielding value $V_{\text{dens}} = \sum_{i \in \mathcal{S}_{\text{dens}}} v_i$.
2. Identify the single feasible request with maximum individual value:
   $$v_{\max} = \max \{v_i \mid i \in \{1, \dots, n\} \text{ and } w_i \le W\}$$
3. Return the maximum of the two candidate allocations:
   $$V_{\text{mod}} = \max\left(V_{\text{dens}}, \, v_{\max}\right)$$

---

### 4.2 Formal 2-Approximation Proof

#### Theorem 3 (Guaranteed 1/2-Approximation Factor)
*For any discrete 0/1 knapsack instance where at least one item satisfies $w_i \le W$, the Modified Greedy algorithm achieves:*
$$V_{\text{mod}} \ge \frac{1}{2} V_{\text{OPT}}$$
*Equivalently, the approximation ratio $\alpha = \frac{V_{\text{OPT}}}{V_{\text{mod}}} \le 2$.*

#### Proof (Bounding via Fractional LP Relaxation)
1. **Fractional Break Item**:
   Recall from Theorem 1 that the fractional knapsack optimum $V_{\text{OPT}}^{\text{frac}}$ is achieved by greedily packing items in decreasing density order $1, 2, \dots, n$.
   Let items $1, 2, \dots, k-1$ be the items completely packed before the remaining capacity is insufficient for item $k$.
   Here, item $k$ is the critical break item:
   $$\sum_{j=1}^{k-1} w_j \le W < \sum_{j=1}^k w_j$$
2. **Fractional Optimal Value Decomposition**:
   The fractional optimal objective value is given by:
   $$V_{\text{OPT}}^{\text{frac}} = \sum_{j=1}^{k-1} v_j + \left(\frac{W - \sum_{j=1}^{k-1} w_j}{w_k}\right) v_k$$
   Let fraction $\bar{x}_k = \frac{W - \sum_{j=1}^{k-1} w_j}{w_k} \in [0, 1)$. Then:
   $$V_{\text{OPT}}^{\text{frac}} = \sum_{j=1}^{k-1} v_j + \bar{x}_k v_k$$
3. **Upper Bounding $V_{\text{OPT}}^{\text{frac}}$**:
   Since $\bar{x}_k < 1$ and $v_k > 0$, we have the strict upper bound:
   $$V_{\text{OPT}}^{\text{frac}} < \sum_{j=1}^{k-1} v_j + v_k$$
4. **Relating to Modified Greedy Candidates**:
   - The first $k-1$ items all fit within capacity $W$ and were accepted by density greedy. Because pure density greedy continues scanning remaining items $\{k+1, \dots, n\}$ and may pack additional smaller items, the total value $V_{\text{dens}}$ obtained by density greedy satisfies:
     $$V_{\text{dens}} \ge \sum_{j=1}^{k-1} v_j$$
   - The break item $k$ has weight $w_k \le W$ (if $w_k > W$, it could never be part of any feasible solution, which can be pre-filtered). By definition of $v_{\max}$:
     $$v_{\max} \ge v_k$$
5. **Summing the Two Candidates**:
   Adding $V_{\text{dens}}$ and $v_{\max}$:
   $$V_{\text{dens}} + v_{\max} \ge \sum_{j=1}^{k-1} v_j + v_k > V_{\text{OPT}}^{\text{frac}}$$
6. **Connecting to Integer Optimum $V_{\text{OPT}}$**:
   Since the integer optimum cannot exceed the fractional optimum:
   $$V_{\text{OPT}} \le V_{\text{OPT}}^{\text{frac}} < V_{\text{dens}} + v_{\max}$$
7. **Final Approximation Factor**:
   Since $V_{\text{mod}} = \max(V_{\text{dens}}, v_{\max})$, both terms are bounded by $V_{\text{mod}}$:
   $$V_{\text{dens}} \le V_{\text{mod}} \quad \text{and} \quad v_{\max} \le V_{\text{mod}}$$
   Summing the two yields:
   $$V_{\text{dens}} + v_{\max} \le 2 V_{\text{mod}}$$
   Combining the inequalities:
   $$V_{\text{OPT}} \le V_{\text{dens}} + v_{\max} \le 2 V_{\text{mod}} \implies V_{\text{mod}} \ge \frac{1}{2} V_{\text{OPT}}$$
   This establishes that Modified Greedy is a guaranteed **polynomial-time 2-approximation** algorithm. $\blacksquare$

---

## 5. Optimal Substructure Proofs

Both the 0/1 Knapsack problem and Weighted Interval Scheduling exhibit **Optimal Substructure**: an optimal global solution contains within it optimal solutions to subproblems.

### 5.1 Cut-and-Paste Proof: 0/1 Knapsack

#### Theorem 4 (Optimal Substructure of 0/1 Knapsack)
*Let $\mathcal{S}^* \subseteq \{1, \dots, n\}$ be an optimal subset of items for capacity $W$.*
- *If item $n \notin \mathcal{S}^*$, then $\mathcal{S}^*$ is an optimal subset of $\{1, \dots, n-1\}$ for capacity $W$.*
- *If item $n \in \mathcal{S}^*$, then $\mathcal{S}^* \setminus \{n\}$ is an optimal subset of $\{1, \dots, n-1\}$ for capacity $W - w_n$.*

#### Proof (Contradiction via Cut-and-Paste)
1. **Case 1 ($n \notin \mathcal{S}^*$)**:
   - $\mathcal{S}^*$ contains only items from $\{1, \dots, n-1\}$, with $\sum_{i \in \mathcal{S}^*} w_i \le W$.
   - Suppose for contradiction that $\mathcal{S}^*$ is not optimal for the subproblem on $\{1, \dots, n-1\}$ with capacity $W$.
   - Then there exists a feasible subset $\mathcal{S}' \subseteq \{1, \dots, n-1\}$ such that:
     $$\sum_{i \in \mathcal{S}'} w_i \le W \quad \text{and} \quad \sum_{i \in \mathcal{S}'} v_i > \sum_{i \in \mathcal{S}^*} v_i$$
   - Because $\mathcal{S}' \subseteq \{1, \dots, n-1\} \subset \{1, \dots, n\}$, $\mathcal{S}'$ is also a feasible solution for the original full problem on $n$ items with capacity $W$.
   - But $V(\mathcal{S}') > V(\mathcal{S}^*)$, which contradicts the initial premise that $\mathcal{S}^*$ was optimal for the full problem.
2. **Case 2 ($n \in \mathcal{S}^*$)**:
   - Let $\mathcal{S}_{n-1}^* = \mathcal{S}^* \setminus \{n\}$. The total weight of $\mathcal{S}_{n-1}^*$ satisfies:
     $$\sum_{i \in \mathcal{S}_{n-1}^*} w_i = \left(\sum_{i \in \mathcal{S}^*} w_i\right) - w_n \le W - w_n$$
   - Thus, $\mathcal{S}_{n-1}^*$ is a feasible subset of $\{1, \dots, n-1\}$ for reduced capacity $W - w_n$, with value:
     $$V(\mathcal{S}_{n-1}^*) = V(\mathcal{S}^*) - v_n$$
   - Suppose for contradiction that $\mathcal{S}_{n-1}^*$ is not optimal for this subproblem. Then there exists a feasible subset $\mathcal{S}'' \subseteq \{1, \dots, n-1\}$ such that:
     $$\sum_{i \in \mathcal{S}''} w_i \le W - w_n \quad \text{and} \quad V(\mathcal{S}'') > V(\mathcal{S}_{n-1}^*)$$
   - Construct a candidate solution for the original problem by pasting item $n$ back:
     $$\mathcal{S}_{\text{cand}} = \mathcal{S}'' \cup \{n\}$$
   - Check feasibility:
     $$\sum_{i \in \mathcal{S}_{\text{cand}}} w_i = \sum_{i \in \mathcal{S}''} w_i + w_n \le (W - w_n) + w_n = W$$
   - Compute total value:
     $$V(\mathcal{S}_{\text{cand}}) = V(\mathcal{S}'') + v_n > V(\mathcal{S}_{n-1}^*) + v_n = \left(V(\mathcal{S}^*) - v_n\right) + v_n = V(\mathcal{S}^*)$$
   - This produces a feasible solution $\mathcal{S}_{\text{cand}}$ with value strictly greater than $V(\mathcal{S}^*)$, contradicting the optimality of $\mathcal{S}^*$.
Both cases result in contradiction, completing the proof. $\blacksquare$

---

### 5.2 Cut-and-Paste Proof: Weighted Interval Scheduling

Sort jobs in non-decreasing order of finish time: $f_1 \le f_2 \le \dots \le f_n$.
For each job $j \in \{1, \dots, n\}$, define the **compatible predecessor index**:
$$p(j) = \max \{i < j \mid f_i \le s_j\} \quad (\text{with } p(j) = 0 \text{ if no such job exists})$$

#### Theorem 5 (Optimal Substructure of Weighted Interval Scheduling)
*Let $\mathcal{O}_j$ be an optimal compatible subset of jobs from the prefix $\{1, \dots, j\}$.*
- *If job $j \notin \mathcal{O}_j$, then $\mathcal{O}_j$ is an optimal compatible subset of $\{1, \dots, j-1\}$.*
- *If job $j \in \mathcal{O}_j$, then $\mathcal{O}_j \setminus \{j\}$ is an optimal compatible subset of $\{1, \dots, p(j)\}$.*

#### Proof (Cut-and-Paste)
1. **Case 1 ($j \notin \mathcal{O}_j$)**:
   If job $j$ is not selected, $\mathcal{O}_j \subseteq \{1, \dots, j-1\}$. If there were a compatible subset $\mathcal{O}' \subseteq \{1, \dots, j-1\}$ with weight $W(\mathcal{O}') > W(\mathcal{O}_j)$, then $\mathcal{O}'$ would also be compatible in $\{1, \dots, j\}$ with higher weight, contradicting the optimality of $\mathcal{O}_j$.
2. **Case 2 ($j \in \mathcal{O}_j$)**:
   Since job $j$ is in $\mathcal{O}_j$, all other jobs in $\mathcal{O}_j$ must finish before $s_j$. Because jobs are indexed by finish times, any job $i$ with $f_i \le s_j$ has index $i \le p(j)$.
   Therefore, $\mathcal{O}_j \setminus \{j\} \subseteq \{1, \dots, p(j)\}$.
   Suppose for contradiction that $\mathcal{O}_j \setminus \{j\}$ is not optimal for $\{1, \dots, p(j)\}$. Then there exists a mutually compatible subset $\mathcal{O}'' \subseteq \{1, \dots, p(j)\}$ with:
   $$W(\mathcal{O}'') > W(\mathcal{O}_j \setminus \{j\})$$
   Because all jobs in $\mathcal{O}''$ finish at or before $f_{p(j)} \le s_j$, job $j$ is mutually compatible with all jobs in $\mathcal{O}''$.
   Construct the combined set $\mathcal{O}_{\text{cand}} = \mathcal{O}'' \cup \{j\}$. Then:
   $$W(\mathcal{O}_{\text{cand}}) = W(\mathcal{O}'') + v_j > W(\mathcal{O}_j \setminus \{j\}) + v_j = W(\mathcal{O}_j)$$
   This contradicts the optimality of $\mathcal{O}_j$. Thus, optimal substructure holds. $\blacksquare$

---

## 6. Bellman Dynamic Programming Recurrences

### 6.1 0/1 Knapsack: 2D Table Formulation
Let $DP[i][c]$ denote the maximum total utility achievable from a subset of the first $i$ items $\{1, \dots, i\}$ under available capacity $c \in \{0, 1, \dots, W\}$.

- **Base Cases**:
  $$DP[0][c] = 0 \quad \forall c \in \{0, 1, \dots, W\}$$
  $$DP[i][0] = 0 \quad \forall i \in \{0, 1, \dots, n\}$$
- **Recurrence Relation**:
  $$DP[i][c] = \begin{cases}
  DP[i-1][c] & \text{if } w_i > c \\
  \max\left(DP[i-1][c], \, DP[i-1][c - w_i] + v_i\right) & \text{if } w_i \le c
  \end{cases}$$
- **Optimal Objective Value**: $V_{\text{OPT}} = DP[n][W]$.
- **Backtracking Reconstruction**:
  Starting at state $(i, c) = (n, W)$, iterate backward $i = n, n-1, \dots, 1$:
  - If $DP[i][c] \neq DP[i-1][c]$, item $i$ was included. Append item $i$ to the solution set, and decrement $c \leftarrow c - w_i$.
  - Otherwise, item $i$ was excluded; $c$ remains unchanged.

### 6.2 0/1 Knapsack: Space-Optimized 1D Backward Array Recurrence
Because computing row $i$ depends strictly on row $i-1$, memory can be reduced from $O(nW)$ to $O(W)$ by updating a single 1D array $DP[c]$:

- **Initialization**: $DP[c] = 0$ for all $c \in \{0, 1, \dots, W\}$.
- **Backward Inner Loop Recurrence**:
  For each item $i = 1, 2, \dots, n$:
  $$\text{For } c = W \text{ down to } w_i:$$
  $$DP[c] = \max\left(DP[c], \, DP[c - w_i] + v_i\right)$$

*Critical Implementation Invariant*: The capacity loop **must iterate backward** ($W \to w_i$). Iterating forward ($w_i \to W$) would allow the newly computed $DP[c - w_i] + v_i$ to overwrite $DP[c - w_i]$ in the current iteration $i$, allowing item $i$ to be selected multiple times (which solves the Unbounded Knapsack Problem rather than the 0/1 Knapsack Problem).

---

### 6.3 Weighted Interval Scheduling: Binary Search Predecessor Recurrence
Let $OPT[j]$ be the maximum weight achievable from a compatible subset of sorted jobs $\{1, \dots, j\}$.

- **Predecessor Computation via Binary Search**:
  With finish times sorted $f_1 \le f_2 \le \dots \le f_n$, for each job $j \in \{1, \dots, n\}$, binary search (`bisect_right` on finish times) locates:
  $$p(j) = \max \{i < j \mid f_i \le s_j\} \quad \text{in } O(\log n) \text{ time}$$
- **Base Case**: $OPT[0] = 0$.
- **Recurrence**:
  $$OPT[j] = \max\left(OPT[j-1], \, v_j + OPT[p(j)]\right) \quad \forall j \in \{1, \dots, n\}$$
- **Reconstruction**:
  Backtrack from $j = n$:
  - If $v_j + OPT[p(j)] > OPT[j-1]$, admit job $j$ and jump to $j \leftarrow p(j)$.
  - Else, skip job $j$ and decrement $j \leftarrow j - 1$.

---

## 7. Worked Step-by-Step Asymptotic Complexity Derivations

| Algorithm | Problem Track | Time Complexity | Auxiliary Space | Asymptotic Classification |
|---|---|---|---|---|
| **Brute Force (Exhaustive)** | Track A (Knapsack) | $\Theta(n 2^n)$ | $\Theta(n)$ | Strictly Exponential |
| **Brute Force (Oracle)** | Track B (WIS) | $\Theta(n 2^n)$ | $\Theta(n)$ | Strictly Exponential |
| **0/1 Knapsack DP (2D)** | Track A (Knapsack) | $\Theta(n W)$ | $\Theta(n W)$ | Pseudo-Polynomial |
| **0/1 Knapsack DP (1D)** | Track A (Knapsack) | $\Theta(n W)$ | $\Theta(W)$ | Pseudo-Polynomial |
| **Modified Greedy** | Track A (Knapsack) | $\Theta(n \log n)$ | $\Theta(n)$ | Strictly Polynomial |
| **Fractional Greedy** | Track A (Knapsack) | $\Theta(n \log n)$ | $\Theta(n)$ | Strictly Polynomial |
| **WIS DP (Bisect $p(i)$)** | Track B (WIS) | $\Theta(n \log n)$ | $\Theta(n)$ | Strictly Polynomial |
| **Interval Partitioning** | Track B (WIS) | $\Theta(n \log n)$ | $\Theta(n)$ | Strictly Polynomial |

---

### 7.1 Worked Step: Brute Force Exhaustive Search
1. **Search Space Size**:
   Any subset of $n$ elements can be represented as an indicator bitmask $x \in \{0, 1\}^n$. The state space cardinality is:
   $$|\mathcal{P}(\mathcal{I})| = \sum_{k=0}^n \binom{n}{k} = 2^n$$
2. **Per-State Verification Work**:
   - For Knapsack: To evaluate candidate mask $x$, computing $\sum_{i=1}^n w_i x_i$ and $\sum_{i=1}^n v_i x_i$ requires $n$ additions and bit checks.
   - For WIS: Checking compatibility of a $k$-element subset requires verifying $f_{i_r} \le s_{i_{r+1}}$ across $k-1 \le n$ adjacent intervals.
3. **Total Operation Count**:
   $$T(n) = \sum_{m=0}^{2^n - 1} c_0 \cdot n = c_0 \cdot n 2^n = \Theta(n 2^n)$$
4. **Recursion Stack / Memory**:
   Evaluating states depth-first or iteratively over bit integers requires only maintaining the current candidate set and optimal best set, requiring $O(n)$ space.
5. **Practical Tractability Boundary**:
   - At $n = 20$: $2^{20} = 1,048,576$ states $\implies \approx 0.15$ seconds in Python.
   - At $n = 30$: $2^{30} \approx 1.07 \times 10^9$ states $\implies \approx 150$ seconds.
   - At $n = 60$: $2^{60} \approx 1.15 \times 10^{18}$ states $\implies \approx 36$ years on modern multi-core servers.

---

### 7.2 Worked Step: 0/1 Knapsack DP and Pseudo-Polynomial Bit Complexity
1. **Table Dimension**:
   The table has $(n+1)$ rows and $(W+1)$ columns, containing exactly $(n+1)(W+1)$ cells.
2. **Inner Cell Transitions**:
   Filling each cell $DP[i][c]$ performs:
   - 1 comparison ($w_i \le c$)
   - 1 array lookup ($DP[i-1][c]$)
   - 1 subtraction ($c - w_i$)
   - 1 addition ($DP[i-1][c - w_i] + v_i$)
   - 1 maximum operation ($\max(\dots)$)
   Each operation is an $O(1)$ primitive CPU instruction.
3. **Total Work**:
   $$T(n, W) = \sum_{i=1}^n \sum_{c=0}^W O(1) = n(W+1) \cdot O(1) = \Theta(nW)$$
4. **Why Pseudo-Polynomial? The Input Representation Size**:
   - In computational complexity theory, an algorithm is *polynomial* if its running time is bounded by a polynomial in the **input bit length** $L_{\text{input}}$.
   - An instance of 0/1 Knapsack is encoded in binary. The number $n$ takes $O(n \log R)$ bits, but the capacity integer $W$ is encoded in binary using:
     $$L = \lceil \log_2 (W + 1) \rceil \text{ bits} \iff W \approx 2^L$$
   - Expressing running time in terms of the input length $L$:
     $$T(n, L) = \Theta(n \cdot 2^L)$$
   - Because $T(n, L)$ is **exponential in the bit length of $W$**, the algorithm is **pseudo-polynomial**. If $W$ is polynomially bounded in $n$ ($W \le n^k$), the algorithm runs in truly polynomial time. If $W \sim 2^n$, the algorithm is fully exponential.

---

### 7.3 Worked Step: Modified Greedy ($O(n \log n)$)
1. **Value Density Calculation**:
   Compute $d_i = \frac{v_i}{w_i}$ for each of the $n$ requests:
   $$T_1(n) = n \cdot O(1) = O(n)$$
2. **Comparison Sort**:
   Sort $n$ item references in non-increasing order of density using Timsort:
   $$T_2(n) \le n \log_2 n = \Theta(n \log n)$$
3. **Greedy Scan Pass**:
   Iterate sequentially through sorted items, checking whether $w_i \le W_{\text{rem}}$, updating running sums:
   $$T_3(n) = n \cdot O(1) = O(n)$$
4. **Maximum Element Extraction**:
   Scan all items to find $v_{\max} = \max_{w_i \le W} v_i$:
   $$T_4(n) = n \cdot O(1) = O(n)$$
5. **Total Runtime**:
   $$T(n) = T_1 + T_2 + T_3 + T_4 = O(n) + \Theta(n \log n) + O(n) + O(n) = \Theta(n \log n)$$
6. **Auxiliary Space**: $O(n)$ to store sorted indices.

---

### 7.4 Worked Step: Weighted Interval Scheduling DP ($O(n \log n)$)
1. **Sorting by Finish Times**:
   Sorting $n$ job intervals by finish time $f_i$ requires:
   $$T_{\text{sort}}(n) = \Theta(n \log n)$$
2. **Predecessor Array Construction via Binary Search**:
   Extract array of sorted finish times $F = [f_1, \dots, f_n]$.
   For each job $j \in \{1, \dots, n\}$, call `bisect_right(F, job[j].start, 0, j-1)`.
   Each binary search on a slice of size $\le j$ requires at most $\lceil \log_2 j \rceil \le \lceil \log_2 n \rceil$ comparisons.
   $$T_{\text{bisect}}(n) = \sum_{j=1}^n \lceil \log_2 j \rceil = \log_2(n!) = \Theta(n \log n)$$
3. **Dynamic Programming Array Pass**:
   Compute $OPT[j] = \max(OPT[j-1], v_j + OPT[p(j)])$ for $j = 1 \dots n$.
   Each step takes $O(1)$ operations:
   $$T_{\text{dp}}(n) = n \cdot O(1) = \Theta(n)$$
4. **Reconstruction Pass**:
   Backtracking touches at most $n$ states, doing $O(1)$ work per state:
   $$T_{\text{recon}}(n) \le O(n)$$
5. **Total Asymptotic Complexity**:
   $$T(n) = T_{\text{sort}} + T_{\text{bisect}} + T_{\text{dp}} + T_{\text{recon}} = \Theta(n \log n) + \Theta(n \log n) + \Theta(n) + O(n) = \Theta(n \log n)$$
6. **Space Complexity**:
   Storing sorted jobs, finish time array, $p(j)$ array, and DP array each require $n+1$ entries:
   $$\text{Space}(n) = 4n \cdot O(1) = \Theta(n)$$

---

## 8. Summary Comparison Matrix

| Problem | Algorithm | Optimal? | Approximation Factor | Time Complexity | Space Complexity | Practical Scaling Limit |
|---|---|---|---|---|---|---|
| **0/1 Knapsack** | Brute Force | Yes | $1.0$ (Exact) | $\Theta(n 2^n)$ | $O(n)$ | $n \le 22$ |
| **0/1 Knapsack** | 2D DP | Yes | $1.0$ (Exact) | $\Theta(nW)$ | $O(nW)$ | $n \cdot W \le 5 \times 10^7$ |
| **0/1 Knapsack** | 1D DP | Yes | $1.0$ (Exact) | $\Theta(nW)$ | $O(W)$ | $W \le 10^7$ |
| **0/1 Knapsack** | Modified Greedy | No | $\ge 0.5$ (2-approx) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^7$ |
| **0/1 Knapsack** | Density Greedy | No | $\to 0$ (Unbounded) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^7$ |
| **Fractional Knapsack** | Density Greedy | Yes | $1.0$ (Exact LP) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^7$ |
| **Weighted Interval** | Brute Force | Yes | $1.0$ (Exact) | $\Theta(n 2^n)$ | $O(n)$ | $n \le 22$ |
| **Weighted Interval** | DP + Bisect | Yes | $1.0$ (Exact) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^6$ |
| **Unweighted Interval** | Greedy (EFT) | Yes | $1.0$ (Exact) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^7$ |
| **Weighted Interval** | Greedy Heuristics | No | $\to 0$ (Unbounded) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^7$ |
| **Interval Partition** | Min-Heap | Yes | $1.0$ (Optimal Machines) | $\Theta(n \log n)$ | $O(n)$ | $n \ge 10^6$ |

---

## 9. References
1. S. Martello and P. Toth, *Knapsack Problems: Algorithms and Computer Implementations*. Chichester: John Wiley & Sons, 1990.
2. D. Pisinger, "Where are the hard knapsack problems?" *Computers & Operations Research*, vol. 32, no. 9, pp. 2271–2284, 2005.
3. T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, *Introduction to Algorithms*, 4th ed. Cambridge, MA: MIT Press, 2022.
4. J. Kleinberg and É. Tardos, *Algorithm Design*. Boston: Pearson / Addison-Wesley, 2006.
5. V. V. Vazirani, *Approximation Algorithms*. Berlin: Springer-Verlag, 2001.
