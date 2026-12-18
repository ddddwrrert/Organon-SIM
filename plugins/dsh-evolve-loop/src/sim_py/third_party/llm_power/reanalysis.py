"""Drivers for re-analyzing per-prompt scores from public benchmarks.

This module is intentionally thin: it loads CSVs from ``data/`` (or
remote sources when configured), normalizes them to a per-prompt score
matrix, and runs the power-analysis machinery from
:mod:`llm_power.power` on the requested model pair.

Each loader returns a ``BenchmarkScores`` dataclass with:
    - ``prompts``: list of prompt IDs
    - ``models``: list of model names
    - ``scores``: ndarray (n_prompts, n_models), entries in the metric's
      native scale (typically 0/1 for pass-rate benchmarks).

Public per-prompt CSVs that we know about:

* **MMLU** (Hendrycks et al. 2021): per-question correctness for many
  open-weights models is dumped by EleutherAI/lm-evaluation-harness and
  by the Open LLM Leaderboard's "details" repo on the HF Hub
  (``open-llm-leaderboard/details_<model>``).
* **GPQA / GPQA-Diamond** (Rein et al. 2024): same harness; details
  repos contain per-question scores under the
  ``leaderboard_gpqa_diamond`` task.
* **MATH-500** (Hendrycks MATH subset; Lightman et al. 2024): per-prompt
  correctness is dumped by lm-eval harness for HF Hub models.
* **HumanEval** (Chen et al. 2021): per-task pass@1 from the BigCode
  evaluation harness.

We do **not** ship the raw CSVs in this repo (size + license).  See
``data/README.md`` for download recipes. When real CSVs are absent, the
``synthetic_*`` loaders below produce statistically realistic surrogates
with documented effect sizes for code testing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .effect_sizes import cohens_h, paired_bootstrap_delta
from .power import (
    bootstrap_power,
    parametric_required_n_paired,
    parametric_required_n_proportions,
)


# -----------------------------------------------------------------------------
# Data containers
# -----------------------------------------------------------------------------


@dataclass
class BenchmarkScores:
    name: str
    prompts: Sequence[str]
    models: Sequence[str]
    scores: np.ndarray  # shape (n_prompts, n_models), float

    def pair(self, model_a: str, model_b: str):
        ia = self.models.index(model_a)
        ib = self.models.index(model_b)
        return self.scores[:, ia], self.scores[:, ib]


# -----------------------------------------------------------------------------
# Loaders for cached CSVs
# -----------------------------------------------------------------------------


def load_csv(
    path: str,
    name: Optional[str] = None,
    prompt_col: str = "prompt_id",
) -> BenchmarkScores:
    """Load a per-prompt score matrix from a CSV.

    Expected columns: one column named ``prompt_col`` holding a unique
    prompt identifier, and one column per model holding numeric scores
    (0/1 for pass-rate benchmarks; floats for graded ones).
    """
    df = pd.read_csv(path)
    if prompt_col not in df.columns:
        raise ValueError(f"CSV missing required column '{prompt_col}'")
    model_cols = [c for c in df.columns if c != prompt_col]
    if len(model_cols) < 2:
        raise ValueError("Need at least two model columns.")
    return BenchmarkScores(
        name=name or os.path.splitext(os.path.basename(path))[0],
        prompts=df[prompt_col].astype(str).tolist(),
        models=list(model_cols),
        scores=df[model_cols].to_numpy(dtype=float),
    )


# -----------------------------------------------------------------------------
# Synthetic surrogate generators (used when real CSVs aren't available)
# -----------------------------------------------------------------------------


def synthetic_pair_bernoulli(
    n_prompts: int,
    p_a: float,
    p_b: float,
    rho: float = 0.4,
    seed: int = 0,
) -> BenchmarkScores:
    """Generate a synthetic *paired* Bernoulli benchmark with target
    marginals (p_a, p_b) and a target tetrachoric-like within-prompt
    correlation rho.

    Implementation: latent Gaussian copula, threshold to Bernoulli.
    The realized correlation will be close to (but not exactly) rho
    because of the nonlinear thresholding; that's acceptable for
    illustration.
    """
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal(size=(n_prompts, 2)) @ L.T
    from scipy.stats import norm
    # Choose thresholds to hit the target marginals.
    t_a = norm.ppf(1.0 - p_a)
    t_b = norm.ppf(1.0 - p_b)
    a = (z[:, 0] > t_a).astype(float)
    b = (z[:, 1] > t_b).astype(float)
    return BenchmarkScores(
        name=f"synthetic_bernoulli_{n_prompts}_{p_a}_{p_b}_{rho}",
        prompts=[f"p{i}" for i in range(n_prompts)],
        models=["A", "B"],
        scores=np.stack([a, b], axis=1),
    )


# -----------------------------------------------------------------------------
# Re-analysis: produce required-N tables
# -----------------------------------------------------------------------------


def required_n_table(
    bench: BenchmarkScores,
    model_a: str,
    model_b: str,
    target_deltas: Sequence[float] = (0.01, 0.02, 0.05),
    alpha: float = 0.05,
    power: float = 0.8,
) -> pd.DataFrame:
    """For a given benchmark and pair (A, B), tabulate the required N
    needed to *detect* an absolute pass-rate gap of each value in
    ``target_deltas`` at the requested (alpha, power), under both
    parametric (Cohen's h) and bootstrap engines.

    Returns
    -------
    pd.DataFrame
        Columns: target_delta, p_a_observed, p_b_implied,
                 required_n_unpaired, required_n_paired_rho,
                 actual_n.
    """
    a, b = bench.pair(model_a, model_b)
    n_actual = a.shape[0]
    p_a_hat = float(np.mean(a))
    rho = float(np.corrcoef(a, b)[0, 1]) if n_actual > 2 else 0.0
    rho = 0.0 if not np.isfinite(rho) else max(min(rho, 0.999), -0.999)

    rows = []
    for d in target_deltas:
        p_b_implied = max(0.0, min(1.0, p_a_hat - d))
        if p_a_hat == p_b_implied:
            req_unpaired = float("inf")
            req_paired = float("inf")
        else:
            req_unpaired = parametric_required_n_proportions(
                p1=p_a_hat, p2=p_b_implied, alpha=alpha, power=power
            )
            req_paired = parametric_required_n_proportions(
                p1=p_a_hat, p2=p_b_implied, alpha=alpha, power=power,
                paired=True, rho=rho,
            )
        rows.append({
            "target_delta": d,
            "p_a_observed": p_a_hat,
            "p_b_implied": p_b_implied,
            "rho_paired": rho,
            "required_n_unpaired": req_unpaired,
            "required_n_paired": req_paired,
            "actual_n": n_actual,
            "ratio_required_to_actual": req_unpaired / n_actual if np.isfinite(req_unpaired) else float("inf"),
        })
    return pd.DataFrame(rows)


def summarize(bench: BenchmarkScores) -> pd.DataFrame:
    """Pairwise observed pass-rate gap, Cohen's h, paired bootstrap CI for
    every ordered (A, B) pair in the benchmark."""
    rows = []
    for i, ma in enumerate(bench.models):
        for j, mb in enumerate(bench.models):
            if i == j:
                continue
            a = bench.scores[:, i]
            b = bench.scores[:, j]
            h = cohens_h(float(a.mean()), float(b.mean()))
            res = paired_bootstrap_delta(a, b, n_resamples=2000, seed=0)
            rows.append({
                "model_a": ma,
                "model_b": mb,
                "p_a": float(a.mean()),
                "p_b": float(b.mean()),
                "delta": float(a.mean() - b.mean()),
                "cohens_h": h,
                "boot_ci_low": res.ci_low,
                "boot_ci_high": res.ci_high,
                "n_prompts": a.shape[0],
            })
    return pd.DataFrame(rows)
