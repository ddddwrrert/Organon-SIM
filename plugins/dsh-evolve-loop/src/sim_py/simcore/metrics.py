"""Per-candidate search metrics, and the before/after windows of one change.

Each recorded non-baseline candidate becomes one observation. The official fitness is read
from population.jsonl as recorded; nothing here re-evaluates or rescores a candidate.
"""

from __future__ import annotations

import difflib
import json
import math
from pathlib import Path

from .store import read_chunks, read_jsonl

# name -> (kind, default minimum effect, description)
METRICS: dict[str, tuple[str, float, str]] = {
    "improve_rate": ("binary", 0.15, "share of new candidates whose fitness beats their parent's"),
    "fail_rate": ("binary", 0.15, "share of new candidates whose evaluation failed (fitness 0)"),
    "new_best_rate": ("binary", 0.10, "share of new candidates that set a new best of the run"),
    "duplicate_rate": ("binary", 0.15, "share of new candidates whose solution region is a near copy "
                                       "(>= 0.98 similar) of their parent's"),
    "rel_gain": ("scalar", 0.05, "(child - parent) / |parent| in merit, clipped to [-1, 1]"),
    "best_increment": ("scalar", 0.02, "relative rise of the running best caused by the candidate (>= 0)"),
}

DUPLICATE_SIMILARITY = 0.98
MARKERS = ("#EVOLVE_START", "#EVOLVE_END")


def merit(fitness) -> float:
    """As population.js merit(): bigger is better; 0 is a failed evaluation; a minimize
    task's negative scores count as 1/|fitness|."""
    try:
        f = float(fitness)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(f):
        return 0.0
    return f if f > 0 else (-1.0 / f if f < 0 else 0.0)


def evolve_region(text: str) -> str:
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == MARKERS[0]), None)
    end = next((i for i, line in enumerate(lines) if line.strip() == MARKERS[1]), None)
    if start is None or end is None or end <= start:
        return text
    return "\n".join(lines[start + 1:end])


def program_name(task_dir: str | Path) -> str | None:
    try:
        return json.loads((Path(task_dir) / "task.json").read_text(encoding="utf-8")).get("program")
    except (OSError, json.JSONDecodeError):
        return None


def solution_text(run_dir: str | Path, task_dir: str | Path, cid: str) -> str | None:
    program = program_name(task_dir)
    if not program:
        return None
    path = Path(run_dir) / "candidates" / cid / program
    try:
        return evolve_region(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def chunk_of(chunks: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for index, chunk in enumerate(chunks):
        for cid in chunk.get("new_ids", []):
            out.setdefault(cid, index)
    return out


def candidate_rows(run_dir: str | Path, task_dir: str | Path) -> list[dict]:
    """One observation per recorded non-baseline candidate, in record order."""
    rows = read_jsonl(Path(run_dir) / "population.jsonl")
    chunks = read_chunks(run_dir)
    where = chunk_of(chunks)
    by_id = {row.get("id"): row for row in rows}
    best = None
    out = []
    texts: dict[str, str | None] = {}

    def text(cid):
        if cid not in texts:
            texts[cid] = solution_text(run_dir, task_dir, cid)
        return texts[cid]

    for row in rows:
        cid = row.get("id")
        m = merit(row.get("fitness"))
        if row.get("parent") is None:
            best = m if best is None else max(best, m)
            continue
        parent = by_id.get(row.get("parent"))
        pm = merit(parent.get("fitness")) if parent else 0.0
        prev_best = best if best is not None else pm
        child_text, parent_text = text(cid), text(row.get("parent"))
        duplicate = None
        if child_text is not None and parent_text is not None:
            duplicate = int(difflib.SequenceMatcher(None, child_text, parent_text).ratio() >= DUPLICATE_SIMILARITY)
        denom = abs(pm) if pm else 1.0
        out.append({
            "id": cid,
            "parent": row.get("parent"),
            "chunk": where.get(cid),
            "merit": m,
            "improve_rate": int(m > pm),
            "fail_rate": int(m == 0.0),
            "new_best_rate": int(m > prev_best),
            "duplicate_rate": duplicate,
            "rel_gain": max(-1.0, min(1.0, (m - pm) / denom)),
            "best_increment": max(0.0, (m - prev_best) / (abs(prev_best) if prev_best else 1.0)),
        })
        best = max(prev_best, m)
    return out


def chunk_summary(rows: list[dict], chunk: int) -> dict:
    mine = [row for row in rows if row["chunk"] == chunk]
    if not mine:
        return {"chunk": chunk, "n": 0}
    summary = {"chunk": chunk, "n": len(mine)}
    for name in METRICS:
        values = [row[name] for row in mine if row[name] is not None]
        summary[name] = round(sum(values) / len(values), 4) if values else None
    summary["parent_diversity"] = round(len({row["parent"] for row in mine}) / len(mine), 4)
    summary["best_merit"] = max(row["merit"] for row in mine)
    return summary


def values(rows: list[dict], metric: str, chunks: set[int]) -> list[float]:
    return [row[metric] for row in rows if row["chunk"] in chunks and row[metric] is not None]


def change_rounds(sim: dict, exclude: str | None = None) -> list[int]:
    """Every round at which some attempt of this run switched the search configuration."""
    out = set()
    for problem in sim["problems"]:
        for att in problem["attempts"]:
            if att.get("inherited") or att["id"] == exclude:
                continue
            for key in ("activated_round", "ended_round"):
                if isinstance(att.get(key), int):
                    out.add(att[key])
    for att in sim.get("unassigned", []):
        if att["id"] != exclude:
            for key in ("activated_round", "ended_round"):
                if isinstance(att.get(key), int):
                    out.add(att[key])
    return sorted(out)


def windows(sim: dict, attempt: dict, chunks: list[dict]) -> dict:
    """The chunks before and after one change, cut at every other configuration change.

    The after window runs from the activation round to the attempt's own end or the next
    change of any other attempt, whichever comes first, and only counts chunks in which the
    attempt's package was actually running. The before window is the chunks since the
    previous change, so both windows share every other provider.
    """
    start = attempt.get("activated_round")
    if not isinstance(start, int):
        return {"before": set(), "after": set(), "closed": False, "activated": False, "flags": ["never activated"]}
    others = change_rounds(sim, exclude=attempt["id"])
    flags = []
    same = [r for r in others if r == start]
    if same:
        flags.append("another change took effect in the same round")
    stops = [r for r in others if r > start]
    end = attempt.get("ended_round")
    stop = min([r for r in [end] + stops if isinstance(r, int)], default=None)
    upto = stop if stop is not None else len(chunks)
    closed = stop is not None
    span = range(start, min(upto, len(chunks)))
    after = set()
    for index in span:
        running = chunks[index].get("plugins")
        if running is None or any(p.get("package_id") == attempt.get("package_id") for p in running):
            after.add(index)
    activated = not span or bool(after)
    if not activated:
        flags.append("package not running in any chunk after activation")
    prev = max([r for r in others if r < start], default=0)
    before = set(range(prev, start))
    return {"before": before, "after": after, "closed": closed, "activated": activated, "flags": flags,
            "shared_round": bool(same)}
