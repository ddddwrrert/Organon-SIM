"""The SIM file of one run and its append-only event log.

Layout under the run directory (`<task>/run/`):

    sim/sim.json       the memory: problems -> attempts, lessons (the schema of SIM App. D.3,
                       extended with predictions, observations and lesson lifecycle)
    sim/events.jsonl   every write as it happened; never rewritten
    sim/chunks.jsonl   one row per evolve_run call, written by the JS side
    sim/plugins/       the host code of every plugin version defined in this run

Recorded attempts are history: later observations add fields, nothing is deleted, and a
revoked or pruned lesson keeps its row with a status.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 1
SIM_DIR = "sim"
SIM_FILE = "sim.json"
EVENTS_FILE = "events.jsonl"
CHUNKS_FILE = "chunks.jsonl"
PLUGINS_DIR = "plugins"

SIMILAR_PROBLEM = 0.6


def sim_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / SIM_DIR


def empty(run_id: str = "") -> dict:
    return {
        "version": SCHEMA_VERSION,
        "run_id": run_id,
        "next_id": 1,
        "next_attempt": 1,
        "next_lesson": 1,
        "carried_from": [],
        "aliases": {},
        "inherited": {"mode": "cold", "sources": []},
        "problems": [],
        "unassigned": [],
        "lessons": [],
        "ledger": {},
        "exports": [],
    }


def load(run_dir: str | Path) -> dict:
    path = sim_dir(run_dir) / SIM_FILE
    if not path.is_file():
        return empty()
    sim = json.loads(path.read_text(encoding="utf-8"))
    base = empty()
    for key, value in base.items():
        sim.setdefault(key, value)
    return sim


def save(run_dir: str | Path, sim: dict) -> Path:
    d = sim_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".sim.", suffix=".tmp", dir=d)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(sim, handle, indent=2, ensure_ascii=False)
    os.replace(tmp, d / SIM_FILE)
    return d / SIM_FILE


def log_event(run_dir: str | Path, kind: str, payload: dict) -> None:
    d = sim_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    row = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **payload}
    with open(d / EVENTS_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def read_chunks(run_dir: str | Path) -> list[dict]:
    return read_jsonl(sim_dir(run_dir) / CHUNKS_FILE)


def current_round(run_dir: str | Path) -> int:
    """A round is one evolve_run call; a change made now first affects chunk `current_round`."""
    return len(read_chunks(run_dir))


# ---------------------------------------------------------------- problems


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def similarity(a: str, b: str) -> float:
    """Lexical similarity of two problem or lesson texts: the larger of the character-level
    SequenceMatcher ratio and the word Jaccard overlap."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    ratio = difflib.SequenceMatcher(None, na, nb).ratio()
    wa, wb = set(na.split()), set(nb.split())
    jaccard = len(wa & wb) / len(wa | wb) if wa | wb else 0.0
    return max(ratio, jaccard)


def resolve_alias(sim: dict, pid: str) -> str:
    seen = set()
    while pid in sim["aliases"] and pid not in seen:
        seen.add(pid)
        pid = sim["aliases"][pid]
    return pid


def get_problem(sim: dict, ref: str | None) -> dict | None:
    if not ref:
        return None
    pid = resolve_alias(sim, ref.strip())
    for problem in sim["problems"]:
        if problem["id"] == pid:
            return problem
    key = normalize(ref)
    for problem in sim["problems"]:
        if normalize(problem["name"]) == key:
            return problem
    return None


def similar_problems(sim: dict, name: str, exclude: str | None = None) -> list[dict]:
    out = []
    for problem in sim["problems"]:
        if problem["id"] == exclude or problem.get("status") == "revoked":
            continue
        score = similarity(name, problem["name"])
        if score >= SIMILAR_PROBLEM:
            out.append({"id": problem["id"], "name": problem["name"], "similarity": round(score, 3)})
    return sorted(out, key=lambda row: -row["similarity"])


def open_problem(sim: dict, name: str, *, module: str = "", round_: int = 0, evidence: str = "",
                 origin: str = "") -> tuple[dict, bool, list[dict]]:
    """Find the problem with this exact root-cause text or open a new one.

    SIM leaves the match to the proposer: only identical root-cause text is merged
    automatically; near matches come back as `similar` so the orchestrator can decide to
    reuse one of them instead.
    """
    existing = get_problem(sim, name)
    if existing is not None:
        return existing, False, []
    similar = similar_problems(sim, name)
    pid = f"P{sim['next_id']}"
    sim["next_id"] += 1
    problem = {
        "id": pid,
        "name": name.strip(),
        "module": module,
        "evidence": evidence.strip(),
        "opened_round": round_,
        "opened_run": origin or sim.get("run_id", ""),
        "origin": "this",
        "status": "open",
        "e_value": 1.0,
        "attempts": [],
    }
    sim["problems"].append(problem)
    return problem, True, similar


def merge_problems(sim: dict, keep: str, drop: str) -> dict:
    a, b = get_problem(sim, keep), get_problem(sim, drop)
    if a is None or b is None or a is b:
        raise ValueError(f"cannot merge {drop!r} into {keep!r}")
    a["attempts"].extend(b["attempts"])
    a["attempts"].sort(key=lambda att: (att.get("round", 0), att["id"]))
    a["e_value"] = float(a.get("e_value", 1.0)) * float(b.get("e_value", 1.0))
    sim["problems"].remove(b)
    sim["aliases"][b["id"]] = a["id"]
    return a


# ---------------------------------------------------------------- attempts


def iter_attempts(sim: dict) -> Iterator[tuple[dict, dict]]:
    for problem in sim["problems"]:
        for attempt in problem["attempts"]:
            yield problem, attempt
    for attempt in sim.get("unassigned", []):
        yield None, attempt


def find_attempt(sim: dict, aid: str) -> tuple[dict | None, dict | None]:
    for problem, attempt in iter_attempts(sim):
        if attempt["id"] == aid:
            return problem, attempt
    return None, None


def attempts_of_plugin(sim: dict, plugin_id: str) -> list[dict]:
    return [att for _, att in iter_attempts(sim) if att.get("plugin_id") == plugin_id and not att.get("inherited")]


def new_attempt(sim: dict, problem: dict | None, fields: dict) -> dict:
    aid = f"A{sim['next_attempt']}"
    sim["next_attempt"] += 1
    attempt = {
        "id": aid,
        "sample": aid,
        "accepted": False,
        "backfilled": False,
        "status": "proposed",
        **fields,
    }
    if problem is None:
        sim.setdefault("unassigned", []).append(attempt)
    else:
        problem["attempts"].append(attempt)
    return attempt


# ---------------------------------------------------------------- lessons


def get_lesson(sim: dict, lid: str) -> dict | None:
    for lesson in sim["lessons"]:
        if lesson["id"] == lid:
            return lesson
    return None


def new_lesson(sim: dict, fields: dict) -> dict:
    lid = f"L{sim['next_lesson']}"
    sim["next_lesson"] += 1
    lesson = {
        "id": lid,
        "status": "candidate",
        "usage_count": 0,
        "success_count": 0,
        "weight": None,
        "health": "unused",
        "lift": 0.0,
        **fields,
    }
    sim["lessons"].append(lesson)
    return lesson
