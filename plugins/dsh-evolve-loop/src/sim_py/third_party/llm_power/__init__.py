"""llm_power: power analysis and required-N curves for LLM benchmark comparisons.

Public API:
    cohens_h(p1, p2)
    log_odds_ratio(wins_a, wins_b, ties=0, tie_split=0.5)
    paired_bootstrap_delta(scores_a, scores_b, n_resamples=10000, seed=0)
    bootstrap_power(scores_a_pop, scores_b_pop, n, n_resamples=2000, n_trials=1000,
                    alpha=0.05, paired=True, seed=0)
    parametric_required_n_proportions(p1, p2, alpha=0.05, power=0.8, paired=False)
    parametric_required_n_paired(mean_diff, sd_diff, alpha=0.05, power=0.8)
    required_n(effect, alpha=0.05, power=0.8, kind="two_proportion", **kwargs)
"""

from .effect_sizes import (
    cohens_h,
    log_odds_ratio,
    paired_bootstrap_delta,
)
from .power import (
    bootstrap_power,
    parametric_required_n_proportions,
    parametric_required_n_paired,
    parametric_required_n_paired_binary,
    required_n,
    required_n_mcnemar,
)

__all__ = [
    "cohens_h",
    "log_odds_ratio",
    "paired_bootstrap_delta",
    "bootstrap_power",
    "parametric_required_n_proportions",
    "parametric_required_n_paired",
    "parametric_required_n_paired_binary",
    "required_n",
    "required_n_mcnemar",
]

__version__ = "0.1.0"
