"""
Pure-Python Statistical Utilities for Cloud Resource Allocation.
Provides numerically stable descriptive statistics, incomplete beta / Student's t
distributions, paired Student's t-test, and exact/asymptotic Wilcoxon signed-rank test
using only the Python standard library.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence


__all__ = [
    "calculate_mean",
    "calculate_sample_std",
    "betacf",
    "regularized_incomplete_beta",
    "t_distribution_two_tailed_p",
    "paired_student_t_test",
    "paired_t_test",
    "wilcoxon_signed_rank_test",
]


def calculate_mean(values: Sequence[float]) -> float:
    """Computes arithmetic mean of a sequence of numbers using math.fsum."""
    if not values:
        return 0.0
    return float(math.fsum(float(v) for v in values) / len(values))


def calculate_sample_std(values: Sequence[float]) -> float:
    """Computes sample standard deviation with Bessel's correction (N - 1 degrees of freedom)."""
    n = len(values)
    if n <= 1:
        return 0.0
    m = calculate_mean(values)
    variance = math.fsum((float(x) - m) ** 2 for x in values) / (n - 1)
    return float(math.sqrt(max(0.0, variance)))


def betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-12) -> float:
    """Continued fraction for the regularized incomplete beta function (Lentz's method)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        del_val = d * c
        h *= del_val
        if abs(del_val - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Computes regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    bt = math.exp(-lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b


def t_distribution_two_tailed_p(t_stat: float, df: int) -> float:
    """Computes exact two-tailed p-value for Student's t distribution with df degrees of freedom."""
    t_float = float(t_stat)
    if math.isnan(t_float):
        raise ValueError("t_stat cannot be NaN")
    if df <= 0:
        return 1.0
    if math.isinf(t_float):
        return 0.0
    t_val = abs(t_float)
    if t_val == 0.0:
        return 1.0
    x = df / (df + t_val * t_val)
    p = regularized_incomplete_beta(0.5 * df, 0.5, x)
    return max(0.0, min(1.0, float(p)))


def paired_student_t_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> Dict[str, Any]:
    """
    Computes Student's paired two-tailed t-test between two paired numeric series.
    Returns t-statistic, degrees of freedom, p-value, and significance indicators.
    """
    n = min(len(sample_a), len(sample_b))
    if n <= 1:
        return {
            "n": n,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "t_stat": 0.0,
            "df": 0,
            "p_value": 1.0,
            "significant_p05": False,
            "significant_p01": False,
        }

    diffs = [float(a) - float(b) for a, b in zip(sample_a[:n], sample_b[:n])]
    mean_diff = calculate_mean(diffs)
    std_diff = calculate_sample_std(diffs)
    df = n - 1

    if all(abs(d) <= 1e-12 for d in diffs):
        t_stat = 0.0
        p_val = 1.0
    elif std_diff <= 1e-12 * max(1.0, abs(mean_diff)):
        # Constant non-zero difference across all pairs: finite JSON-safe large t-statistic
        t_stat = math.copysign(1e12, mean_diff)
        p_val = 0.0
    else:
        se = std_diff / math.sqrt(n)
        t_stat = mean_diff / se
        p_val = t_distribution_two_tailed_p(t_stat, df)

    return {
        "n": n,
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "t_stat": round(t_stat, 4),
        "df": df,
        "p_value": round(p_val, 6),
        "significant_p05": bool(p_val < 0.05),
        "significant_p01": bool(p_val < 0.01),
    }


paired_t_test = paired_student_t_test


def wilcoxon_signed_rank_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> Dict[str, Any]:
    """
    Computes two-tailed Wilcoxon signed-rank test for paired samples.
    Uses exact 2^n_r sign-assignment distribution via integer doubled-rank subset-sum DP
    when n_effective < 15, and tie-corrected normal approximation with continuity
    correction when n_effective >= 15.
    """
    n = min(len(sample_a), len(sample_b))
    diffs = [float(a) - float(b) for a, b in zip(sample_a[:n], sample_b[:n])]
    non_zero = [(abs(d), 1 if d > 0.0 else -1) for d in diffs if abs(d) > 1e-12]
    nr = len(non_zero)

    if nr == 0:
        return {
            "n_effective": 0,
            "w_stat": 0.0,
            "p_value": 1.0,
            "significant_p05": False,
        }

    non_zero.sort(key=lambda x: x[0])

    ranks = [0.0] * nr
    i = 0
    tie_groups = []
    while i < nr:
        j = i
        while j < nr and abs(non_zero[j][0] - non_zero[i][0]) <= 1e-12:
            j += 1
        tie_count = j - i
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        if tie_count > 1:
            tie_groups.append(tie_count)
        i = j

    w_plus = math.fsum(ranks[k] for k in range(nr) if non_zero[k][1] > 0)
    w_minus = math.fsum(ranks[k] for k in range(nr) if non_zero[k][1] < 0)
    w_stat = min(w_plus, w_minus)

    if nr < 15:
        doubled = [int(round(2.0 * r)) for r in ranks]
        total_2 = sum(doubled)
        obs_2 = int(round(2.0 * w_stat))
        dp = [0] * (total_2 + 1)
        dp[0] = 1
        curr_max = 0
        for r2 in doubled:
            for s in range(curr_max, -1, -1):
                cnt = dp[s]
                if cnt:
                    dp[s + r2] += cnt
            curr_max += r2
        extreme = sum(cnt for s, cnt in enumerate(dp) if min(s, total_2 - s) <= obs_2)
        p_val = min(1.0, extreme / float(1 << nr))
    else:
        mean_w = nr * (nr + 1) / 4.0
        var_w = nr * (nr + 1) * (2 * nr + 1) / 24.0
        for t_count in tie_groups:
            var_w -= (t_count ** 3 - t_count) / 48.0

        if var_w <= 0.0:
            p_val = 1.0
        else:
            sigma_w = math.sqrt(var_w)
            z = max(0.0, abs(w_stat - mean_w) - 0.5) / sigma_w
            p_val = max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0))))

    return {
        "n_effective": nr,
        "w_stat": round(float(w_stat), 2),
        "p_value": round(float(p_val), 6),
        "significant_p05": bool(p_val < 0.05),
    }
