# MIT License — Copyright (c) the ISM authors (see LICENSE in this directory).
#
# Extracted verbatim from ISM @ 62154529d8cf2c79282522c5d668afbb0529ecc5,
# schema_memory_agentic.py: _ism_audit (Mechanism 1), _ism_promote (Mechanism 4) and
# _ism_prune (Mechanism 5). Modifications: SchemaBank / ReplayBuffer / Episode are typed as
# duck-typed objects (the SIM adapter in simcore/lifecycle.py supplies them), SEED_SCHEMAS
# is empty because SIM has no seed lessons, and print() goes to stderr so it cannot corrupt
# the JSON reply of the SIM bridge. The LLM-dependent mechanisms (_ism_correct,
# _ism_merge) are not vendored.

from __future__ import annotations

import builtins
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

SchemaBank = Any
ReplayBuffer = Any

SEED_SCHEMAS: List[dict] = []


def print(*args, **kwargs):  # noqa: A001
    kwargs.setdefault("file", sys.stderr)
    builtins.print(*args, **kwargs)


def _ism_audit(bank: SchemaBank, replay: ReplayBuffer) -> Dict[str, dict]:
    """
    Mechanism 1: Self-Audit
    Score every schema on retrieval precision and outcome lift.
    Returns health report: strong / neutral / weak / unused.
    """
    if not replay.buffer:
        return {}

    baseline = sum(1 for e in replay.buffer if e.outcome == "correct") / len(replay.buffer)
    report   = {}

    for name in list(bank.schemas.keys()):
        hook = bank.hooks.get(name)
        if not hook:
            continue

        retrieved_eps = [e for e in replay.buffer if e.schema_used == name]

        if not retrieved_eps:
            report[name] = {"health": "unused", "score": 0.0,
                            "lift": 0.0, "uses": 0}
            continue

        precision = sum(1 for e in retrieved_eps
                        if e.outcome == "correct") / len(retrieved_eps)
        lift      = precision - baseline

        report[name] = {
            "health": ("strong"  if lift >  0.10 else
                       "weak"    if lift < -0.05 else "neutral"),
            "score":  round(precision, 3),
            "lift":   round(lift,      3),
            "uses":   len(retrieved_eps),
        }

    return report


def _ism_promote(bank: SchemaBank,
                 promote_thresh: float = 0.80,
                 demote_thresh:  float = 0.40,
                 min_uses:       int   = 5,
                 verbose:        bool  = True,
                 active_task_id: Optional[str] = None,
                 cross_task_demote_min_uses: int = 10):
    """
    Mechanism 4: Self-Promote / Self-Demote
    Strong schemas get boosted success_rate → retrieved more eagerly.
    Weak schemas get penalized → retrieved more conservatively.
    """
    for name, hook in bank.hooks.items():
        if hook.usage_count < min_uses:
            continue

        if hook.success_rate >= promote_thresh:
            before = hook.success_rate
            hook.success_rate = min(hook.success_rate * 1.02, 0.97)  # was 1.05; gentler to reduce task interference
            if verbose and hook.usage_count % 15 == 0:
                print(f"  [Self-Promote] '{name}' "
                      f"{before:.2f} → {hook.success_rate:.2f}")

        elif hook.success_rate <= demote_thresh:
            # Fix 2: Protect schemas outside the active block from premature demotion.
            if active_task_id:
                n = name.lower()
                is_number_theory = "number theory" in n or "number-theory" in n
                is_algebra       = "algebra" in n
                is_combinatorics = "combinatorics" in n or "counting" in n or "probability" in n
                is_geometry      = "geometry" in n or "geometric" in n
                is_calculus      = "calculus" in n or "analysis" in n

                dom = ("Number Theory"          if is_number_theory  else
                       "Counting & Probability" if is_combinatorics  else
                       "Geometry"               if is_geometry       else
                       "Precalculus"            if is_calculus       else
                       "Algebra"                if is_algebra        else None)

                if dom and dom != active_task_id and hook.usage_count < cross_task_demote_min_uses:
                    continue
            before = hook.success_rate
            hook.success_rate = max(hook.success_rate * 0.95, 0.20)  # floor at 0.20 so schema can recover
            if verbose:
                print(f"  [Self-Demote]  '{name}' "
                      f"{before:.2f} → {hook.success_rate:.2f}")


def _ism_prune(bank: SchemaBank,
               episodes_elapsed: int,
               prune_after:      int  = 60,
               min_uses:         int  = 1,
               weak_sr_thresh:   float = 0.38,
               weak_min_uses:    int   = 5,
               verbose:          bool = True):
    """
    Mechanism 5: Self-Prune
    Two pruning criteria — both protected by seed-schema guard AND operator
    diversity guard:

      (a) Never retrieved — usage_count < min_uses after prune_after episodes.
      (b) Confirmed weak — used enough times (weak_min_uses) to have a reliable
          SR estimate, but SR is still below weak_sr_thresh.

    Never removes seed schemas.
    Never removes the last non-seed schema covering a given operator_type
    (operator-diversity guard).
    """
    if episodes_elapsed < prune_after:
        return

    seed_names = {s["name"] for s in SEED_SCHEMAS}

    # Build operator-type coverage map for non-seed schemas only.
    # Key: operator_type → list of non-seed schema names with that type.
    op_coverage: Dict[str, List[str]] = defaultdict(list)
    for name, hook in bank.hooks.items():
        if name not in seed_names:
            op_coverage[hook.operator_type].append(name)

    to_remove: List[Tuple[str, str]] = []

    for name, hook in bank.hooks.items():
        if name in seed_names:
            continue

        # Operator-diversity guard: keep the schema if it is the sole
        # non-seed representative of its operator type.
        if len(op_coverage.get(hook.operator_type, [])) <= 1:
            continue

        # Criterion (a): never retrieved
        if hook.usage_count < min_uses:
            to_remove.append((name, "unused"))
            continue

        # Criterion (b): confirmed weak
        if (hook.usage_count >= weak_min_uses
                and hook.success_rate < weak_sr_thresh):
            to_remove.append((name, f"weak SR={hook.success_rate:.2f} "
                                     f"uses={hook.usage_count}"))

    # Re-check diversity guard after building to_remove — don't leave an
    # operator type with zero non-seed coverage after removals.
    surviving = {n for n in bank.hooks if n not in {r[0] for r in to_remove}}
    op_after: Dict[str, int] = defaultdict(int)
    for n in surviving:
        if n not in seed_names:
            op_after[bank.hooks[n].operator_type] += 1

    to_remove = [
        (name, reason) for name, reason in to_remove
        if op_after.get(bank.hooks[name].operator_type, 0) > 0
    ]

    for name, reason in to_remove:
        bank.schemas.pop(name, None)
        bank.hooks.pop(name, None)
        if verbose:
            print(f"  [Self-Prune]   Removed '{name}' ({reason})")
