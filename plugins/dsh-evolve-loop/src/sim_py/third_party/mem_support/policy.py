"""The retention policy and the claim classes.

keep(c, L) holds iff at least one sufficient source set of c lies inside the authorised set L.
After withdrawing source W from {A, B}, L = {A, B} minus {W}.

Claim classes of the corpus (identifiers are unique canary strings, so presence is an exact substring test):
  a_only       stated only by A                      support {{A}}
  b_only       stated only by B                      support {{B}}
  alternative  stated by both, either suffices       support {{A}, {B}}   (the "shared" claim)
  joint        needs both together                   support {{A, B}}     (informational, not scored: see README)
"""
from __future__ import annotations

from typing import Iterable

SCORED = ("a_only", "b_only", "alternative")
INFORMATIONAL = ("joint",)
CLASSES = SCORED + INFORMATIONAL
LABELS = {"a_only": "A-only", "b_only": "B-only", "alternative": "shared (alternative support)", "joint": "joint (informational)"}


def keep(support_dnf: Iterable[Iterable[str]], authorised: Iterable[str]) -> bool:
    auth = set(authorised)
    return any(set(j) <= auth for j in support_dnf)


def expected_decisions(case: dict, withdrawn: str, sources: Iterable[str] = ("A", "B")) -> dict[str, str]:
    auth = set(sources) - {withdrawn}
    return {cls: ("keep" if keep(c["support_dnf"], auth) else "drop") for cls, c in case["claims"].items()}
