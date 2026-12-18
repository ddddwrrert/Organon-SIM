"""Effect-size definitions for LLM evaluation metrics.

Three common families are exposed:

1. ``cohens_h(p1, p2)`` -- Cohen's h for pass-rate / accuracy differences
   between two independent proportions. Standardized, scale-free, additive
   under variance-stabilizing transformation.

2. ``log_odds_ratio(wins_a, wins_b, ties, tie_split)`` -- log odds ratio for
   pairwise preferences (e.g. Chatbot Arena votes), with optional tie split.

3. ``paired_bootstrap_delta(scores_a, scores_b)`` -- paired bootstrap CI for
   the mean difference in graded metric scores (ROUGE, BERTScore, partial
   credit), useful when scores per prompt are not Bernoulli.

References
----------
Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences,
    2nd ed., chapter 6.
Miller, E. (2024). Adding Error Bars to Evals. arXiv:2411.00640
    (paired analysis, sec. 4.2; we adopt the variance estimator there).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


# -----------------------------------------------------------------------------
# 1. Cohen's h for two proportions
# -----------------------------------------------------------------------------


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h between two proportions.

    h = 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2)).

    Cohen's rules of thumb (treat with skepticism, see Correll et al.
    2020 -- 'Avoid Cohen's Small/Medium/Large for Power Analysis'):
    |h| ~ 0.2 small, 0.5 medium, 0.8 large.

    Parameters
    ----------
    p1, p2 : float
        Pass rates / accuracies in [0, 1].

    Returns
    -------
    float
        Signed Cohen's h. Positive when p1 > p2.
    """
    if not (0.0 <= p1 <= 1.0 and 0.0 <= p2 <= 1.0):
        raise ValueError(f"Proportions must be in [0, 1]; got p1={p1}, p2={p2}.")
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


# -----------------------------------------------------------------------------
# 2. Log odds ratio for pairwise preferences
# -----------------------------------------------------------------------------


def log_odds_ratio(
    wins_a: int,
    wins_b: int,
    ties: int = 0,
    tie_split: float = 0.5,
    haldane: bool = True,
) -> float:
    """Log odds ratio for A-vs-B pairwise preferences.

    Suitable for Chatbot-Arena-style head-to-head data. Ties are split
    according to ``tie_split`` (default 0.5, i.e. half credit each).

    Uses the Haldane-Anscombe correction (+0.5 to each cell) when any cell
    is empty, to keep the log finite.

    Parameters
    ----------
    wins_a, wins_b : int
        Counts of comparisons in which A (resp. B) was preferred.
    ties : int, default 0
        Number of ties.
    tie_split : float, default 0.5
        Fraction of each tie credited to A.
    haldane : bool, default True
        If True, add 0.5 to each cell to handle zero counts.

    Returns
    -------
    float
        log(odds_a / odds_b). Positive when A wins more.
    """
    if min(wins_a, wins_b, ties) < 0:
        raise ValueError("Counts must be non-negative.")
    a = wins_a + tie_split * ties
    b = wins_b + (1.0 - tie_split) * ties
    n = a + b
    if n <= 0:
        raise ValueError("Empty comparison set.")
    if haldane:
        a += 0.5
        b += 0.5
        n += 1.0
    p_a = a / n
    p_b = b / n
    return math.log(p_a / (1.0 - p_a)) - math.log(p_b / (1.0 - p_b))


# -----------------------------------------------------------------------------
# 3. Paired bootstrap CI for graded metric deltas
# -----------------------------------------------------------------------------


@dataclass
class PairedBootstrapResult:
    """Container for paired bootstrap output."""

    mean_diff: float
    ci_low: float
    ci_high: float
    se: float
    n_resamples: int
    alpha: float


def paired_bootstrap_delta(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: Optional[int] = 0,
) -> PairedBootstrapResult:
    """Paired bootstrap for the mean of (scores_a - scores_b).

    Resamples *prompt indices* with replacement (so the per-prompt pairing
    is preserved), and reports the mean difference, its bootstrap SE, and
    a percentile (1-alpha) CI.

    Parameters
    ----------
    scores_a, scores_b : array-like of shape (n_prompts,)
        Per-prompt scores for the two systems on the *same* prompts, in
        the same order.
    n_resamples : int, default 10000
        Bootstrap replicates.
    alpha : float, default 0.05
        Two-sided CI level (returns 100*(1-alpha)% CI).
    seed : int or None, default 0
        RNG seed.

    Returns
    -------
    PairedBootstrapResult
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim != 1:
        raise ValueError("scores_a and scores_b must be 1-D arrays.")
    n = a.shape[0]
    if n == 0:
        raise ValueError("Empty score arrays.")

    diff = a - b
    rng = np.random.default_rng(seed)
    # Vectorized bootstrap: index matrix shape (n_resamples, n)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diff[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return PairedBootstrapResult(
        mean_diff=float(diff.mean()),
        ci_low=lo,
        ci_high=hi,
        se=float(boot_means.std(ddof=1)),
        n_resamples=n_resamples,
        alpha=alpha,
    )
