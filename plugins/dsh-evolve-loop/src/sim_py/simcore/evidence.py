"""Anytime-valid evidence for "this change moved the metric as predicted".

A betting e-process in the style of Waudby-Smith & Ramdas (2024, "Estimating means of
bounded random variables by betting", the aGRAPA bet): for observations x_t in [0, 1] and
the null H0: E[x] <= m, wealth K_t = prod (1 + lambda_t (x_t - m)) with a predictable bet
lambda_t computed from x_1..x_{t-1}. Under H0 the wealth is a nonnegative supermartingale,
so P(sup_t K_t >= 1/alpha) <= alpha: the orchestrator may look after every chunk and stop
whenever it likes without inflating the error rate. None of the vendored repositories
implements this, so it is written here.

The null mean m is the before-window rate, itself an estimate; the e-value is therefore
evidence relative to that reference, not against an exact population null.
"""

from __future__ import annotations

import math
from typing import Iterable


def betting_e_value(xs: Iterable[float], m: float, *, c: float = 0.5) -> float:
    """Wealth of the aGRAPA bettor against H0: E[x] <= m, for xs in [0, 1]."""
    m = min(max(float(m), 1e-6), 1 - 1e-6)
    cap = c / m
    wealth = 1.0
    total, total_sq, n = 0.0, 0.0, 0
    for x in xs:
        x = min(max(float(x), 0.0), 1.0)
        mean = (0.5 + total) / (n + 1)
        var = (0.25 + total_sq - 2 * mean * total + n * mean * mean) / (n + 1)
        diff = mean - m
        lam = diff / (var + diff * diff) if var + diff * diff > 0 else 0.0
        lam = min(max(lam, 0.0), cap)
        wealth *= 1 + lam * (x - m)
        total += x
        total_sq += x * x
        n += 1
    return wealth


def directional_e_value(xs: list[float], m: float, direction: str, *, lo: float = 0.0, hi: float = 1.0) -> float:
    """E-value that the mean moved `direction` ('up' or 'down') from m, for xs in [lo, hi]."""
    span = hi - lo if hi > lo else 1.0
    scaled = [(x - lo) / span for x in xs]
    m = (m - lo) / span
    if direction == "down":
        scaled = [1 - x for x in scaled]
        m = 1 - m
    return betting_e_value(scaled, m)


def combine(e_values: Iterable[float]) -> float:
    """Product of e-values from disjoint, sequentially collected windows (an e-value of the
    global null that none of them moved its metric)."""
    out = 1.0
    for e in e_values:
        if e is not None and math.isfinite(e):
            out *= max(e, 0.0)
    return out


def strength(e: float) -> str:
    if e >= 100:
        return "decisive"
    if e >= 20:
        return "strong"
    if e >= 5:
        return "moderate"
    if e > 1:
        return "weak"
    return "none"
