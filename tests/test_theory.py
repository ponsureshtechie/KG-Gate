import itertools

import numpy as np
import pytest

from rippleguard.theory import (budget_for_escape, conformal_threshold, escape_bound, escape_exact,
                                escape_exact_threshold)


@pytest.mark.parametrize("rho,N,m", list(itertools.product([0.3, 0.8, 1.0], [4, 10, 30], [1, 3, 6])))
def test_bound_dominates_exact(rho, N, m):
    for B in range(N + 1):
        assert escape_exact(rho, B, N, m) <= escape_bound(rho, B, N, min(m, N)) + 1e-12


def test_exact_matches_monte_carlo():
    rng = np.random.default_rng(0)
    rho, B, N, m, trials = 0.7, 6, 15, 4, 200_000
    poisoned = np.zeros(N, bool)
    poisoned[:B] = True
    esc = 0
    for _ in range(trials // 1000):
        picks = np.array([rng.choice(N, m, replace=False) for _ in range(1000)])
        clean = ~poisoned[picks]
        exposed = (rng.random(picks.shape) < rho) & clean
        esc += (~exposed.any(axis=1)).sum()
    assert abs(esc / trials - escape_exact(rho, B, N, m)) < 0.005


def test_worked_example_in_proposal():
    # rho = 0.8, m = 6, half the neighbourhood poisoned -> 4.7%; ~86% needed for a coin-flip escape
    assert round(escape_bound(0.8, 50, 100, 6), 4) == 0.0467
    assert abs(budget_for_escape(0.8, 6, 0.5) - 0.8636) < 1e-3


def test_threshold_version_reduces_to_t0():
    for B in range(0, 9):
        assert abs(escape_exact_threshold(0.6, B, 8, 3, t=0) - escape_exact(0.6, B, 8, 3)) < 1e-12
    assert escape_exact_threshold(0.6, 2, 8, 3, t=1) >= escape_exact_threshold(0.6, 2, 8, 3, t=0)


def test_conformal_false_alarm_rate_is_controlled():
    rng = np.random.default_rng(1)
    alpha, n, fa = 0.1, 200, []
    for _ in range(2000):
        cal = rng.poisson(0.4, n)            # discrete scores, like contradiction counts
        tau = conformal_threshold(cal, alpha)
        fa.append(rng.poisson(0.4) > tau)
    assert np.mean(fa) <= alpha + 0.01


def test_conformal_needs_enough_points():
    assert conformal_threshold([0.0] * 5, 0.05) == float("inf")
