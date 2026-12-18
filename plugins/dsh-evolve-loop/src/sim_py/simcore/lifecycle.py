"""Lesson and problem lifecycle, built on the vendored mechanisms:

* ISM (Self-Audit, Self-Promote, Self-Prune) over lessons: a lesson is a schema, a finished
  attempt that cited it is an episode, and "correct" means the attempt's verdict was helped.
* RecMem's recurrence gate: a lesson becomes `promoted` only once similar lessons recur in
  enough distinct runs; until then it stays a single-run `candidate`.
* ModularRSI's router Ledger: per problem, attempts without progress put the problem on
  cooldown for a few rounds, after which it gets a fresh attempt window.
* mem-support's keep(): a lesson survives the withdrawal of a source run only when one of its
  sufficient supporting run sets lies inside what is still authorised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

from ism.lifecycle import _ism_audit, _ism_promote, _ism_prune
from mem_support.policy import keep
from modularrsi.router_ledger import Ledger, RouterConfig, tried_out
from recmem.gating import gate

from .store import iter_attempts, similarity

CONFIDENCE_PRIOR = {"high": 0.7, "medium": 0.5, "low": 0.3}
PROMOTE_RUNS = 2
LEDGER = RouterConfig(stuck_n=3, cooldown_m=2)
FINAL_VERDICTS = {"helped", "hurt", "no observed effect", "confounded", "not_activated"}


@dataclass
class _Hook:
    usage_count: int
    success_rate: float
    operator_type: str


@dataclass
class _Bank:
    schemas: dict = field(default_factory=dict)
    hooks: dict = field(default_factory=dict)


def _confidence(text: str | None) -> str:
    word = (text or "").strip().split(" ")[0].lower().strip(",.;:")
    return word if word in CONFIDENCE_PRIOR else "medium"


def _live(lesson: dict) -> bool:
    return lesson.get("status") not in ("pruned", "revoked")


def lesson_lifecycle(sim: dict) -> list[str]:
    """Run ISM audit -> promote -> prune over the lessons of this memory. Returns notes."""
    notes = []
    lessons = [lesson for lesson in sim["lessons"] if _live(lesson)]
    if not lessons:
        return notes
    finished = [att for _, att in iter_attempts(sim)
                if not att.get("inherited") and att.get("verdict") in FINAL_VERDICTS and att.get("final")]
    episodes = []
    for att in finished:
        used = att.get("lessons_used") or [None]
        for lid in used:
            episodes.append(SimpleNamespace(outcome="correct" if att["verdict"] == "helped" else "wrong", schema_used=lid))
    bank = _Bank()
    for lesson in lessons:
        uses = [e for e in episodes if e.schema_used == lesson["id"]]
        wins = sum(1 for e in uses if e.outcome == "correct")
        lesson["usage_count"] = len(uses) + int(lesson.get("inherited_uses", 0))
        lesson["success_count"] = wins + int(lesson.get("inherited_wins", 0))
        prior = CONFIDENCE_PRIOR[_confidence(lesson.get("confidence"))]
        rate = (prior + lesson["success_count"]) / (1 + lesson["usage_count"])
        weight = lesson.get("weight")
        bank.schemas[lesson["id"]] = lesson
        bank.hooks[lesson["id"]] = _Hook(lesson["usage_count"], rate if weight is None else (rate + weight) / 2,
                                         lesson.get("module") or "any")
    report = _ism_audit(bank, SimpleNamespace(buffer=episodes))
    for lid, row in report.items():
        lesson = bank.schemas[lid]
        lesson["health"], lesson["lift"] = row["health"], row["lift"]
    _ism_promote(bank, min_uses=3, verbose=False)
    for lid, hook in bank.hooks.items():
        bank.schemas[lid]["weight"] = round(hook.success_rate, 4)
    before = set(bank.hooks)
    _ism_prune(bank, episodes_elapsed=len(finished), prune_after=6, min_uses=1, weak_sr_thresh=0.38,
               weak_min_uses=3, verbose=False)
    for lid in before - set(bank.hooks):
        lesson = next(item for item in sim["lessons"] if item["id"] == lid)
        lesson["status"] = "pruned"
        notes.append(f"lesson {lid} pruned (weight {lesson['weight']}, uses {lesson['usage_count']})")
    return notes


def recurrence(lesson: dict, others: list[dict]) -> dict:
    """RecMem gate over lessons of other runs: promote once similar lessons recur in
    PROMOTE_RUNS distinct runs (this one included)."""
    text = f"{lesson.get('cue', '')} {lesson.get('lesson', '')}"
    pending = [(f"{o.get('run', '')}|{o['id']}", f"{o.get('cue', '')} {o.get('lesson', '')}") for o in others]
    decision = gate(text, pending, similarity, min_consolidation_cnt=PROMOTE_RUNS, min_relevant_score=0.55)
    runs = sorted({item.split("|", 1)[0] for item in decision.relevant_ids} - {""})
    return {"promote": decision.consolidate and len(runs) + 1 >= PROMOTE_RUNS, "runs": runs,
            "relevant": decision.relevant_ids}


# ---------------------------------------------------------------- problem ledger


def ledger_of(sim: dict) -> Ledger:
    return Ledger.from_dict(sim.get("ledger") or {})


def record_attempt_outcome(sim: dict, problem: dict, attempt: dict, round_: int) -> str | None:
    """Once per finished attempt: bump the problem's try counter and start a cooldown when
    the problem is exhausted for this window."""
    if attempt.get("ledger_recorded"):
        return None
    ledger = ledger_of(sim)
    ledger.record_reflection(problem["id"], made_progress=attempt.get("verdict") == "helped")
    attempt["ledger_recorded"] = True
    note = None
    entry = ledger.get(problem["id"])
    if attempt.get("verdict") == "helped":
        entry.ever_passed = True
        entry.best_progress = 1.0
    if not entry.ever_passed and tried_out(entry, LEDGER) and entry.cooldown_until_epoch < round_:
        ledger.start_cooldown(problem["id"], round_, LEDGER)
        note = (f"problem {problem['id']} is on cooldown until round {round_ + LEDGER.cooldown_m}: "
                f"{entry.times_reflected} attempts, {entry.reflections_without_progress} in a row without progress")
    sim["ledger"] = ledger.to_dict()
    return note


def renew_cooldowns(sim: dict, round_: int) -> list[str]:
    ledger = ledger_of(sim)
    notes = []
    for pid, entry in list(ledger._e.items()):
        if 0 <= entry.cooldown_until_epoch <= round_:
            ledger.renew_attempt_window(pid)
            notes.append(f"problem {pid} cooldown over; fresh attempt window")
    sim["ledger"] = ledger.to_dict()
    return notes


def cooldown_of(sim: dict, pid: str, round_: int) -> int | None:
    entry = ledger_of(sim).get(pid)
    return entry.cooldown_until_epoch if entry.cooldown_until_epoch > round_ else None


# ---------------------------------------------------------------- revocation


def revoke(sim: dict, withdrawn: set[str]) -> list[str]:
    """Drop what can no longer be supported once these source runs are withdrawn."""
    known = set(sim.get("carried_from", [])) | {sim.get("run_id", "")}
    for lesson in sim["lessons"]:
        for conj in lesson.get("support_dnf", []):
            known |= set(conj)
    authorised = known - set(withdrawn)
    dropped = []
    for lesson in sim["lessons"]:
        if lesson.get("status") == "revoked":
            continue
        dnf = lesson.get("support_dnf") or [[lesson.get("run", sim.get("run_id", ""))]]
        if not keep(dnf, authorised):
            lesson["status"] = "revoked"
            dropped.append(lesson["id"])
    for problem in sim["problems"]:
        if problem.get("origin") != "this" and problem.get("opened_run") in withdrawn and problem.get("status") != "revoked":
            problem["status"] = "revoked"
            dropped.append(problem["id"])
    sim["carried_from"] = [run for run in sim.get("carried_from", []) if run not in withdrawn]
    return dropped
