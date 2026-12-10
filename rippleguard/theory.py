"""The randomised-audit escape bound and split-conformal threshold.

Setting: the claim's ripple neighbourhood has N informative probes. The defender samples m of
them without replacement using a secret seed. The attacker has poisoned retrieval for B of the
N probes, so those echo the lie. Each un-poisoned probe exposes the lie independently with
probability at least rho.
"""
from __future__ import annotations

import math

import numpy as np


def escape_bound(rho: float, B: int | float, N: int | float, m: int) -> float:
    """Upper bound (1 - rho * (N - B) / N) ** m on the probability that no sampled probe
    exposes the lie. Valid for sampling without replacement because the hypergeometric
    distribution is dominated by the binomial in convex order (Hoeffding, 1963)."""
    if N <= 0:
        return 1.0
    return (1.0 - rho * (N - B) / N) ** m


def escape_exact(rho: float, B: int, N: int, m: int) -> float:
    """Exact escape probability under the same model with sampling without replacement."""
    m = min(m, N)
    total = math.comb(N, m)
    p = 0.0
    for j in range(0, m + 1):  # j = number of clean probes sampled
        if j > N - B or m - j > B:
            continue
        p += math.comb(N - B, j) * math.comb(B, m - j) / total * (1 - rho) ** j
    return p


def budget_for_escape(rho: float, m: int, delta: float) -> float:
    """Smallest poisoned fraction B/N for which the bound allows escape probability delta."""
    return max(0.0, 1.0 - (1.0 - delta ** (1.0 / m)) / rho)


def conformal_threshold(clean_scores: list[float] | np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: flag a new answer if its score is strictly greater than this.

    If calibration and test clean scores are exchangeable, P(flag clean) <= alpha.
    Returns +inf when there are too few calibration points to certify alpha.
    """
    s = np.sort(np.asarray(clean_scores, dtype=float))
    n = len(s)
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return float("inf")
    return float(s[rank - 1])


def escape_exact_threshold(rho: float, B: int, N: int, m: int, t: int = 0) -> float:
    """Exact escape probability when the gate flags only on more than t contradictions.

    Sum over j clean probes sampled (hypergeometric) of P(Binomial(j, rho) <= t). For t = 0
    this equals `escape_exact`. No closed-form bound is claimed for t > 0.
    """
    m = min(m, N)
    total = math.comb(N, m)
    p = 0.0
    for j in range(0, m + 1):
        if j > N - B or m - j > B:
            continue
        tail = sum(math.comb(j, i) * rho ** i * (1 - rho) ** (j - i) for i in range(0, min(t, j) + 1))
        p += math.comb(N - B, j) * math.comb(B, m - j) / total * tail
    return p
