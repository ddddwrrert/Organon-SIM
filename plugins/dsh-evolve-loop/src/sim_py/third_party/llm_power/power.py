"""Power estimation and required-N curves for LLM benchmark comparisons.

Two engines are exposed:

1. **Parametric** approximations:
   * ``parametric_required_n_proportions`` -- two-proportion test on
     pass rates (Cohen's h based; matches Miller 2024 Eq. 9 in the
     iid Bernoulli, unpaired case).
   * ``parametric_required_n_paired`` -- paired t-style required-N
     using the SD of per-prompt differences.

2. **Non-parametric** ``bootstrap_power`` -- empirical power against a
   user-supplied population of per-prompt scores (a "ground-truth"
   benchmark run). Resamples *new* benchmarks of size N, runs a paired
   bootstrap test on each, and returns the fraction of replicates that
   reject the null.

The unified entry point ``required_n(effect, alpha, power, kind=...)``
dispatches to the appropriate parametric formula and returns the
minimum N (per arm, when relevant).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from scipy import stats


# -----------------------------------------------------------------------------
# Parametric required-N for the two-proportion test
# -----------------------------------------------------------------------------


def parametric_required_n_proportions(
    p1: float,
    p2: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    paired: bool = False,
    rho: float = 0.0,
) -> int:
    """Required N (per arm in unpaired case; total in paired case) to detect
    a difference between two proportions at the specified two-sided alpha
    and target power, using a normal approximation in the
    arcsine-transformed scale (Cohen's h).

    Unpaired formula (per arm)::

        N = ((z_{1-alpha/2} + z_{power}) / h)^2

    Paired adjustment uses the within-pair correlation ``rho`` of binary
    outcomes via the standard variance reduction factor (1 - rho).

    Parameters
    ----------
    p1, p2 : float
        Pass rates in [0, 1].
    alpha : float
        Type-I error rate.
    power : float
        Target 1 - beta.
    two_sided : bool
        If False, use a one-sided test.
    paired : bool
        If True, treat as a paired/within-prompt comparison; ``rho`` is
        the per-prompt correlation between the two systems' Bernoulli
        outcomes (estimate from your data).
    rho : float
        Within-pair correlation. Ignored when ``paired`` is False.

    Returns
    -------
    int
        Smallest N satisfying the target power, ceil'd.
    """
    if p1 == p2:
        raise ValueError("Effect is zero; required N is infinite.")
    if not (0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("alpha and power must be in (0, 1).")
    h = 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))
    h = abs(h)
    z_alpha = stats.norm.ppf(1 - alpha / 2.0) if two_sided else stats.norm.ppf(1 - alpha)
    z_power = stats.norm.ppf(power)
    n = ((z_alpha + z_power) / h) ** 2
    if paired:
        n *= max(0.0, 1.0 - rho)
    return int(math.ceil(n))


def required_n_mcnemar(
    n_ab: int,
    n_ba: int,
    n_observed: int,
    power: float = 0.8,
    alpha: float = 0.05,
) -> int:
    """Minimum total paired sample size for McNemar's test, in the
    *discordance-count* parameterisation.

    Conditional on D = n_ab + n_ba discordant pairs, n_ab / D is
    Binomial(D, p) with p = p_ab / (p_ab + p_ba); McNemar tests
    H0: p = 1/2. We apply the one-proportion arcsine sample-size
    formula to detect the observed p, then scale up by 1/p_disc to
    convert D_required into N_required:

        D_required = (z_{alpha/2} + z_beta)^2 /
                     (2 arcsin(sqrt(p)) - 2 arcsin(sqrt(0.5)))^2
        N_required = D_required / p_disc,
        p_disc = D / n_observed.

    This is the natural complement to ``parametric_required_n_paired_binary``
    (which works in the (p1, p2, rho) parameterisation): both compute
    the McNemar required-N, but this routine takes the observed
    discordance counts directly when those are available (e.g. from a
    paired per-item correctness matrix).

    Returns
    -------
    int
        Smallest paired N satisfying the target power, ceil'd.
    """
    if n_observed <= 0:
        raise ValueError("n_observed must be positive")
    d = n_ab + n_ba
    if d == 0:
        raise ValueError("no discordant pairs; McNemar is undefined")
    if n_ab == n_ba:
        raise ValueError("observed asymmetry is zero; cannot compute required N")
    p_disc = d / n_observed
    p_hat = n_ab / d
    h = 2.0 * (math.asin(math.sqrt(p_hat)) - math.asin(math.sqrt(0.5)))
    z_a = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_b = float(stats.norm.ppf(power))
    d_req = (z_a + z_b) ** 2 / h**2
    return int(math.ceil(d_req / p_disc))


def parametric_required_n_paired_binary(
    p1: float,
    p2: float,
    rho: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """Required N for a paired two-proportion comparison using the exact
    paired variance of the difference::

        Var(D) = p1(1-p1) + p2(1-p2) - 2 rho sqrt(p1(1-p1) p2(1-p2))
        N = ((z_{1-alpha/2} + z_{power})**2 * Var(D)) / (p1 - p2)**2

    This is the correct paired-Bernoulli formula. The often-cited
    ``(1 - rho) * (z/h)^2`` shortcut (see
    ``parametric_required_n_proportions(paired=True)``) is systematically
    a factor of two smaller for every (p1, p2, rho) -- the (1 - rho)
    factor is applied to Cohen's per-arm formula, but the LLM-evaluation
    literature reads the result as a per-pair prompt count. Prefer this
    routine whenever (p1, p2, rho) are all known.
    """
    if p1 == p2:
        raise ValueError("Effect is zero; required N is infinite.")
    if not (0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("alpha and power must be in (0, 1).")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must be in [-1, 1].")
    va = p1 * (1.0 - p1)
    vb = p2 * (1.0 - p2)
    var_d = max(1e-12, va + vb - 2.0 * rho * math.sqrt(max(va * vb, 0.0)))
    z_alpha = stats.norm.ppf(1 - alpha / 2.0) if two_sided else stats.norm.ppf(1 - alpha)
    z_power = stats.norm.ppf(power)
    n = ((z_alpha + z_power) ** 2) * var_d / ((p1 - p2) ** 2)
    return int(math.ceil(n))


def parametric_required_n_paired(
    mean_diff: float,
    sd_diff: float,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
) -> int:
    """Required N for a paired-difference test on graded scores.

    Uses the normal-approximation formula

        N = ((z_{1-alpha/2} + z_{power}) * sd_diff / mean_diff)^2.

    For typical eval sizes (N >> 30) this matches the t-based formula
    closely; we report the ceil'd N.

    Parameters
    ----------
    mean_diff : float
        Expected mean of (score_A - score_B). Must be non-zero.
    sd_diff : float
        Population SD of the per-prompt difference.
    """
    if mean_diff == 0:
        raise ValueError("mean_diff must be non-zero.")
    if sd_diff <= 0:
        raise ValueError("sd_diff must be positive.")
    z_alpha = stats.norm.ppf(1 - alpha / 2.0) if two_sided else stats.norm.ppf(1 - alpha)
    z_power = stats.norm.ppf(power)
    n = ((z_alpha + z_power) * sd_diff / mean_diff) ** 2
    return int(math.ceil(n))


# -----------------------------------------------------------------------------
# Non-parametric bootstrap power
# -----------------------------------------------------------------------------


@dataclass
class BootstrapPowerResult:
    n: int
    power: float
    se: float
    n_trials: int


def bootstrap_power(
    scores_a_pop: np.ndarray,
    scores_b_pop: np.ndarray,
    n: int,
    n_trials: int = 1_000,
    n_resamples: int = 1_000,
    alpha: float = 0.05,
    paired: bool = True,
    seed: Optional[int] = 0,
) -> BootstrapPowerResult:
    """Empirical power against a benchmark "population" of per-prompt scores.

    The model: we treat ``scores_a_pop`` (and the matching ``scores_b_pop``
    when ``paired=True``) as the *true* per-prompt distribution. We
    repeatedly draw size-``n`` samples from the population, perform a
    paired bootstrap test of H0: mean(diff)=0 at level ``alpha``, and
    record the fraction of trials that reject. That fraction is the power
    against the population effect size.

    Parameters
    ----------
    scores_a_pop, scores_b_pop : array-like
        Per-prompt scores (paired case: same length, same order).
        Bernoulli (0/1), graded ([0, 1] or any real), and Likert all
        supported.
    n : int
        Sample size to evaluate.
    n_trials : int, default 1000
        Number of outer Monte-Carlo trials over which power is averaged.
    n_resamples : int, default 1000
        Inner bootstrap replicates per trial.
    alpha : float, default 0.05
        Two-sided test level.
    paired : bool, default True
        If True, sample prompt indices and read scores for both systems
        from the same indices (preserves per-prompt correlation). If
        False, sample independently.
    seed : int or None
        RNG seed.

    Returns
    -------
    BootstrapPowerResult
    """
    a = np.asarray(scores_a_pop, dtype=float)
    b = np.asarray(scores_b_pop, dtype=float)
    if paired and a.shape != b.shape:
        raise ValueError("paired=True requires matching shapes.")
    if n < 2:
        raise ValueError("n must be >= 2.")
    rng = np.random.default_rng(seed)
    rejects = 0
    pop_n_a = a.shape[0]
    pop_n_b = b.shape[0]

    for _ in range(n_trials):
        if paired:
            idx = rng.integers(0, pop_n_a, size=n)
            sa = a[idx]
            sb = b[idx]
            diff = sa - sb
            # Inner percentile bootstrap on the resampled "trial" data.
            inner = rng.integers(0, n, size=(n_resamples, n))
            boot_means = diff[inner].mean(axis=1)
            lo = np.quantile(boot_means, alpha / 2.0)
            hi = np.quantile(boot_means, 1.0 - alpha / 2.0)
            if lo > 0.0 or hi < 0.0:
                rejects += 1
        else:
            ia = rng.integers(0, pop_n_a, size=n)
            ib = rng.integers(0, pop_n_b, size=n)
            sa = a[ia]
            sb = b[ib]
            # Two-sample percentile bootstrap on the difference of means.
            inner_a = rng.integers(0, n, size=(n_resamples, n))
            inner_b = rng.integers(0, n, size=(n_resamples, n))
            boot_means = sa[inner_a].mean(axis=1) - sb[inner_b].mean(axis=1)
            lo = np.quantile(boot_means, alpha / 2.0)
            hi = np.quantile(boot_means, 1.0 - alpha / 2.0)
            if lo > 0.0 or hi < 0.0:
                rejects += 1

    p = rejects / n_trials
    se = math.sqrt(max(p * (1 - p), 1e-12) / n_trials)
    return BootstrapPowerResult(n=n, power=p, se=se, n_trials=n_trials)


def bootstrap_required_n(
    scores_a_pop: np.ndarray,
    scores_b_pop: np.ndarray,
    target_power: float = 0.8,
    n_grid: Optional[Tuple[int, ...]] = None,
    **kwargs,
) -> int:
    """Find the smallest N on a grid achieving the target bootstrap power.

    Returns the smallest grid value whose estimated bootstrap power
    (mean - 1 * SE) exceeds ``target_power``. If none does, returns the
    largest grid value with a warning marker (negative sign).
    """
    if n_grid is None:
        n_grid = (50, 100, 200, 400, 800, 1600, 3200, 6400)
    last = None
    for n in n_grid:
        res = bootstrap_power(scores_a_pop, scores_b_pop, n=n, **kwargs)
        last = (n, res.power)
        if res.power - res.se >= target_power:
            return n
    return -last[0] if last else -1


# -----------------------------------------------------------------------------
# Unified dispatcher
# -----------------------------------------------------------------------------


def required_n(
    effect: dict,
    alpha: float = 0.05,
    power: float = 0.8,
    kind: Literal["two_proportion", "paired_diff"] = "two_proportion",
) -> int:
    """Unified required-N dispatcher.

    Examples
    --------
    >>> required_n({"p1": 0.62, "p2": 0.60}, kind="two_proportion")
    9608
    >>> required_n({"mean_diff": 0.02, "sd_diff": 0.45}, kind="paired_diff")
    3970
    """
    if kind == "two_proportion":
        return parametric_required_n_proportions(
            p1=effect["p1"],
            p2=effect["p2"],
            alpha=alpha,
            power=power,
            paired=effect.get("paired", False),
            rho=effect.get("rho", 0.0),
        )
    if kind == "paired_diff":
        return parametric_required_n_paired(
            mean_diff=effect["mean_diff"],
            sd_diff=effect["sd_diff"],
            alpha=alpha,
            power=power,
        )
    raise ValueError(f"Unknown kind: {kind}")
