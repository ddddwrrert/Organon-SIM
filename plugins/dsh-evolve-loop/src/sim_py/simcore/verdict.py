"""Turn the before/after windows of one change into a verdict.

Statistics reuse llm_power (required N, the resolution q = n / N*) and scipy's Fisher exact
test; the change verdict reuses RSIHub's _change_verdict through change_evaluation; the
verdict vocabulary is harness2's (helped, hurt, no observed effect, confounded) plus
`inconclusive` (the window cannot resolve the predicted effect yet) and `not_activated`.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from llm_power import parametric_required_n_paired, parametric_required_n_proportions
from rsihub.attribution import change_evaluation

from .evidence import directional_e_value
from .metrics import METRICS

ALPHA = 0.05
POWER = 0.8
MIN_N = 3


def _clip(p: float) -> float:
    return min(max(p, 0.02), 0.98)


def _bootstrap_p(before: np.ndarray, after: np.ndarray, direction: str, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    b = rng.choice(before, size=(n, before.size), replace=True).mean(axis=1)
    a = rng.choice(after, size=(n, after.size), replace=True).mean(axis=1)
    delta = a - b
    lo, hi = np.quantile(delta, [ALPHA / 2, 1 - ALPHA / 2])
    p_up = float((delta <= 0).mean())
    p_down = float((delta >= 0).mean())
    return (p_up, p_down) if direction == "up" else (p_down, p_up), (float(lo), float(hi))


def compare(metric: str, before: list[float], after: list[float], direction: str = "up",
            min_effect: float | None = None) -> dict:
    """Did `metric` move `direction` by at least the predicted amount?

    result: confirmed (significant in the predicted direction), contradicted (significant
    against it), inconclusive (the after window is smaller than the N* needed to detect
    min_effect), not_confirmed (enough data, no significant move), insufficient (< 3 rows
    on either side).
    """
    kind, default_effect, _ = METRICS[metric]
    effect = float(min_effect) if min_effect not in (None, 0) else default_effect
    nb, na = len(before), len(after)
    out = {"metric": metric, "direction": direction, "min_effect": effect, "n_before": nb, "n_after": na}
    if nb == 0 or na == 0:
        return {**out, "result": "insufficient"}
    mb, ma = float(np.mean(before)), float(np.mean(after))
    out.update(before=round(mb, 4), after=round(ma, 4), delta=round(ma - mb, 4))
    if kind == "binary":
        p0 = _clip(mb)
        p1 = _clip(p0 + effect if direction == "up" else p0 - effect)
        required = parametric_required_n_proportions(p0, p1, alpha=ALPHA, power=POWER, two_sided=False) if p0 != p1 else math.inf
        ka, kb = int(round(sum(after))), int(round(sum(before)))
        table = [[ka, na - ka], [kb, nb - kb]]
        greater = stats.fisher_exact(table, alternative="greater").pvalue
        less = stats.fisher_exact(table, alternative="less").pvalue
        p, p_opp = (greater, less) if direction == "up" else (less, greater)
        e = directional_e_value(list(after), mb, direction)
    else:
        b, a = np.asarray(before, float), np.asarray(after, float)
        pooled = float(np.sqrt((b.var(ddof=1) if nb > 1 else 0.0) / 2 + (a.var(ddof=1) if na > 1 else 0.0) / 2))
        sd = max(pooled, 1e-3)
        required = parametric_required_n_paired(effect, sd * math.sqrt(2), alpha=ALPHA, power=POWER, two_sided=False)
        (p, p_opp), ci = _bootstrap_p(b, a, direction)
        out["ci"] = [round(ci[0], 4), round(ci[1], 4)]
        e = directional_e_value(list(a), mb, direction, lo=-1.0, hi=1.0)
    q = na / required if required and math.isfinite(required) else 0.0
    out.update(p=round(float(p), 4), p_opposite=round(float(p_opp), 4), required_n=required if math.isfinite(required) else None,
               q=round(q, 3), e_value=round(float(e), 4))
    if nb < MIN_N or na < MIN_N:
        result = "insufficient"
    elif p < ALPHA:
        result = "confirmed"
    elif p_opp < ALPHA:
        result = "contradicted"
    elif q < 1:
        result = "inconclusive"
    else:
        result = "not_confirmed"
    return {**out, "result": result}


def attempt_verdict(predictions: list[dict], risks: list[dict], *, activated: bool, confounded: bool) -> dict:
    """The harness2 verdict of one change plus RSIHub's change verdict.

    predictions / risks are compare() results; a risk is "realized" when its metric moved
    significantly in the harmful direction.
    """
    if not activated:
        return {"verdict": "not_activated", "change_verdict": None, "detail": None}
    before = {f"pred:{p['metric']}": "fail" for p in predictions}
    after = {f"pred:{p['metric']}": "pass" if p["result"] == "confirmed" else "fail" for p in predictions}
    for r in risks:
        before[f"risk:{r['metric']}"] = "pass"
        after[f"risk:{r['metric']}"] = "fail" if r["result"] == "confirmed" else "pass"
    detail = change_evaluation(before, after, [{
        "id": "change",
        "predicted_fixes": [f"pred:{p['metric']}" for p in predictions],
        "risk_tasks": [f"risk:{r['metric']}" for r in risks],
    }])
    change = detail["change_evaluations"][0]["verdict"] if detail["change_evaluations"] else None
    results = [p["result"] for p in predictions]
    realized = [r for r in risks if r["result"] == "confirmed"]
    if confounded:
        verdict = "confounded"
    elif any(res == "contradicted" for res in results) or (realized and "confirmed" not in results):
        verdict = "hurt"
    elif "confirmed" in results:
        verdict = "helped"
    elif results and all(res == "not_confirmed" for res in results):
        verdict = "no observed effect"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "change_verdict": change, "detail": detail}
