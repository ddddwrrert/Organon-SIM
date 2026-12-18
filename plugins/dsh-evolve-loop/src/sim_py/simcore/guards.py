"""Two guards on what the memory stores.

novelty: RSIHub's diff-similarity rule applied to plugin source. A version whose code is a
near copy (>= 0.98) of an earlier attempt is flagged a duplicate; a close match (>= 0.85) of
an attempt that already hurt or showed no effect is flagged a revisit, which SIM's usage
rules allow only with new evidence.

leak: the memory is about the search mechanism and must not carry the task's solution. Any
long verbatim overlap between memory text and the solution region of the best candidates
of the run is reported, and export refuses it.
"""

from __future__ import annotations

import difflib
from pathlib import Path

from rsihub.attribution import diff_novelty

from .metrics import merit, solution_text
from .store import iter_attempts, read_jsonl

REVISIT_SIMILARITY = 0.85
TABOO = {"hurt", "no observed effect"}
LEAK_CHARS = 120
LEAK_LINE = 40


def novelty(sim: dict, code: str, read_code) -> dict:
    history = []
    for problem, att in iter_attempts(sim):
        text = read_code(att)
        if text:
            history.append((problem, att, text))
    result = diff_novelty(code, [text for _, _, text in history])
    out = {"novelty": round(result["novelty"], 4), "duplicate": not result["accept"], "closest": None, "revisit": False}
    if result["closest"] is not None:
        problem, att, _ = history[result["closest"]]
        out["closest"] = {"attempt": att["id"], "problem": problem["id"] if problem else None,
                          "similarity": round(result["similarity"], 4), "verdict": att.get("verdict")}
        out["revisit"] = result["similarity"] >= REVISIT_SIMILARITY and att.get("verdict") in TABOO
    return out


def top_solutions(run_dir: str | Path, task_dir: str | Path, k: int = 3) -> list[tuple[str, str]]:
    rows = read_jsonl(Path(run_dir) / "population.jsonl")
    rows = sorted(rows, key=lambda row: -merit(row.get("fitness")))[:k]
    out = []
    for row in rows:
        text = solution_text(run_dir, task_dir, row.get("id"))
        if text:
            out.append((row.get("id"), text))
    return out


def leak_hits(text: str, solutions: list[tuple[str, str]]) -> list[dict]:
    hits = []
    if not text:
        return hits
    for cid, solution in solutions:
        lines = {line.strip() for line in solution.splitlines() if len(line.strip()) >= LEAK_LINE}
        verbatim = [line for line in lines if line in text]
        match = difflib.SequenceMatcher(None, text, solution, autojunk=False).find_longest_match(0, len(text), 0, len(solution))
        if verbatim or match.size >= LEAK_CHARS:
            hits.append({"candidate": cid, "longest_common": match.size, "lines": verbatim[:3]})
    return hits
