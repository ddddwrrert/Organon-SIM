"""The SIM operations the JS bridge calls: one JSON request in, one JSON reply out.

    python -B sim_cli.py <request.json>

The request carries `command`, `run_dir` (<task>/run), `task_dir` and `context`
({benchmark, task, model, session, sim_home}); the reply is printed as one JSON line.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

from harness2.experience import has_experience, parse_experience
from harness2.library import Library

from . import store
from .evidence import combine, strength
from .guards import leak_hits, novelty, top_solutions
from .lifecycle import (
    FINAL_VERDICTS,
    cooldown_of,
    lesson_lifecycle,
    recurrence,
    record_attempt_outcome,
    renew_cooldowns,
    revoke,
)
from .metrics import METRICS, candidate_rows, chunk_summary, values, windows
from .render import render
from .verdict import attempt_verdict, compare

DECISIVE_E = 20.0
DIRECTIONS = ("up", "down")
CHANGE_TYPES = ("new", "improvement", "rollback", "inherited")
DEFAULT_PREDICTION = {"metric": "improve_rate", "direction": "up", "min_effect": None}


class SimError(Exception):
    pass


# ---------------------------------------------------------------- helpers


def _ctx(req: dict) -> dict:
    ctx = dict(req.get("context") or {})
    task_dir = Path(req["task_dir"])
    ctx.setdefault("task", task_dir.name)
    if not ctx.get("benchmark"):
        bench = os.environ.get("EVOLVE_SIM_BENCHMARK")
        if not bench:
            try:
                bench = json.loads((task_dir / "task.json").read_text(encoding="utf-8")).get("benchmark")
            except (OSError, json.JSONDecodeError):
                bench = None
        ctx["benchmark"] = bench or task_dir.parent.name or "default"
    return ctx


def _open(req: dict) -> tuple[dict, Path, Path, dict]:
    run_dir, task_dir = Path(req["run_dir"]), Path(req["task_dir"])
    ctx = _ctx(req)
    sim = store.load(run_dir)
    if not sim.get("run_id"):
        sim["run_id"] = time.strftime("%Y%m%d-%H%M%S") + f"-{uuid.uuid4().hex[:6]}"
    sim["context"] = {key: ctx.get(key) for key in ("benchmark", "task", "model", "session")}
    return sim, run_dir, task_dir, ctx


def _read_code(run_dir: Path):
    def read(att: dict) -> str:
        rel = att.get("code_path")
        if not rel:
            return ""
        try:
            return (store.sim_dir(run_dir) / rel).read_text(encoding="utf-8")
        except OSError:
            return ""
    return read


def _predictions(raw, warnings: list[str], label: str) -> list[dict]:
    out = []
    for item in raw or []:
        if isinstance(item, str):
            item = {"metric": item}
        if not isinstance(item, dict):
            continue
        metric = str(item.get("metric", "")).strip()
        if metric not in METRICS:
            warnings.append(f"{label}: unknown metric {metric!r}; known: {', '.join(METRICS)}")
            continue
        direction = str(item.get("direction") or ("down" if metric in ("fail_rate", "duplicate_rate") else "up"))
        if direction not in DIRECTIONS:
            warnings.append(f"{label}: direction of {metric} must be up or down")
            continue
        effect = item.get("min_effect")
        out.append({"metric": metric, "direction": direction,
                    "min_effect": float(effect) if isinstance(effect, (int, float)) and effect > 0 else None})
    return out


def _latest_attempt(sim: dict, package_id: str) -> dict | None:
    found = None
    for _, att in store.iter_attempts(sim):
        if att.get("package_id") == package_id and not att.get("inherited"):
            found = att
    return found


def _problem_of(sim: dict, attempt: dict) -> dict | None:
    problem, _ = store.find_attempt(sim, attempt["id"])
    return problem


# ---------------------------------------------------------------- observation


def update_observations(sim: dict, run_dir: Path, task_dir: Path) -> list[str]:
    chunks = store.read_chunks(run_dir)
    round_ = len(chunks)
    rows = candidate_rows(run_dir, task_dir)
    notes = []
    for problem, att in store.iter_attempts(sim):
        if att.get("inherited") or att.get("baseline") or att.get("final"):
            continue
        if not isinstance(att.get("activated_round"), int):
            continue
        w = windows(sim, att, chunks)
        if w["activated"] and not w["after"] and not w["closed"]:
            continue
        preds = [compare(p["metric"], values(rows, p["metric"], w["before"]), values(rows, p["metric"], w["after"]),
                         p["direction"], p.get("min_effect")) for p in att.get("predictions") or [DEFAULT_PREDICTION]]
        risks = [compare(r["metric"], values(rows, r["metric"], w["before"]), values(rows, r["metric"], w["after"]),
                         r["direction"], r.get("min_effect")) for r in att.get("risks") or []]
        v = attempt_verdict(preds, risks, activated=w["activated"], confounded=w["shared_round"])
        previous = att.get("verdict")
        att["observation"] = {
            "before_chunks": sorted(w["before"]),
            "after_chunks": sorted(w["after"]),
            "window_closed": w["closed"],
            "flags": w["flags"],
            "predictions": preds,
            "risks": risks,
            "change_evaluation": v["detail"],
            "updated_round": round_,
        }
        att["verdict"], att["change_verdict"] = v["verdict"], v["change_verdict"]
        att["fixed"] = [p["metric"] for p in preds if p["result"] == "confirmed"]
        att["missed"] = [p["metric"] for p in preds if p["result"] != "confirmed"]
        att["passed"], att["total"] = len(att["fixed"]), len(preds)
        att["e_value"] = preds[0].get("e_value", 1.0) if preds else 1.0
        decisive = (att["e_value"] or 0) >= DECISIVE_E or any(
            (r.get("e_value") or 0) >= DECISIVE_E for r in risks)
        if w["closed"] or (decisive and v["verdict"] in FINAL_VERDICTS):
            att["final"] = True
            att["final_round"] = round_
            if problem is not None:
                note = record_attempt_outcome(sim, problem, att, round_)
                if note:
                    notes.append(note)
        if att["verdict"] != previous:
            notes.append(f"{att['id']} ({problem['id'] if problem else '-'}): {previous or 'pending'} → {att['verdict']}")
    for problem in sim["problems"]:
        finals = [a.get("e_value") for a in problem["attempts"]
                  if a.get("final") and not a.get("inherited") and a.get("verdict") != "confounded"]
        inherited = float(problem.get("inherited_e_value", 1.0))
        problem["e_value"] = round(combine(finals) * inherited, 4)
    notes += lesson_lifecycle(sim)
    notes += renew_cooldowns(sim, round_)
    return notes


# ---------------------------------------------------------------- commands


def cmd_define(req: dict) -> dict:
    sim, run_dir, task_dir, ctx = _open(req)
    round_ = store.current_round(run_dir)
    fields = req.get("sim") or {}
    warnings: list[str] = []
    code = req.get("host_code") or ""
    plugin_id, package_id = req["plugin_id"], req["package_id"]
    rel = f"{store.PLUGINS_DIR}/{plugin_id}/{package_id}.js"
    path = store.sim_dir(run_dir) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")

    nov = novelty(sim, code, _read_code(run_dir))
    if nov["duplicate"]:
        warnings.append(f"near duplicate (similarity {nov['closest']['similarity']}) of {nov['closest']['attempt']}; "
                        "a no-op version wastes a round")
    elif nov["revisit"]:
        c = nov["closest"]
        warnings.append(f"close to {c['attempt']} ({c['problem']}), which was `{c['verdict']}`; revisit only with new "
                        "evidence, and say what is different in `rationale`")

    problem, created, similar = None, False, []
    ref = str(fields.get("problem") or "").strip()
    if ref:
        problem = store.get_problem(sim, ref)
        if problem is None:
            problem, created, similar = store.open_problem(
                sim, ref, module=str(fields.get("module") or ""), round_=round_, evidence=str(fields.get("evidence") or ""))
        if problem.get("status") == "revoked":
            warnings.append(f"problem {problem['id']} was revoked with its source run")
        cool = cooldown_of(sim, problem["id"], round_)
        if cool is not None:
            warnings.append(f"problem {problem['id']} is on cooldown until round {cool} after repeated attempts "
                            "without progress; prefer another problem")
        if similar:
            warnings.append("similar problems already exist: " + "; ".join(f"{s['id']} {s['name']!r}" for s in similar)
                            + " — reuse one of their ids if it is the same root cause")
    else:
        warnings.append("no `problem`: name the root cause in the search this version addresses, so SIM can track it")
    predictions = _predictions(fields.get("predictions"), warnings, "predictions")
    if not predictions:
        warnings.append("no `predictions`: SIM will judge this change on improve_rate up; state what should move")
    risks = _predictions(fields.get("risks"), warnings, "risks")
    lessons_used = [lid for lid in fields.get("lessons_used") or [] if store.get_lesson(sim, lid)]
    unknown = [lid for lid in fields.get("lessons_used") or [] if not store.get_lesson(sim, lid)]
    if unknown:
        warnings.append(f"unknown lessons_used: {', '.join(unknown)}")
    earlier = store.attempts_of_plugin(sim, plugin_id)
    change_type = fields.get("change_type") if fields.get("change_type") in CHANGE_TYPES else (
        "improvement" if earlier else "new")
    attempt = store.new_attempt(sim, problem, {
        "round": round_,
        "plugin_id": plugin_id,
        "package_id": package_id,
        "name": req.get("name", ""),
        "what": req.get("purpose", ""),
        "rationale": str(fields.get("rationale") or ""),
        "module": str(fields.get("module") or (problem or {}).get("module") or ""),
        "change_type": change_type,
        "files": [rel],
        "code_path": rel,
        "predictions": predictions,
        "risks": risks,
        "predicted": [p["metric"] for p in predictions] or ["improve_rate"],
        "lessons_used": lessons_used,
        "novelty": nov,
        "domain": ctx.get("benchmark"),
    })
    store.save(run_dir, sim)
    store.log_event(run_dir, "define", {"attempt": attempt["id"], "plugin_id": plugin_id, "package_id": package_id,
                                        "problem": problem["id"] if problem else None})
    return {"attempt_id": attempt["id"], "problem_id": problem["id"] if problem else None,
            "problem_created": created, "novelty": nov["novelty"], "warnings": warnings}


def cmd_activate(req: dict) -> dict:
    sim, run_dir, task_dir, _ = _open(req)
    round_ = store.current_round(run_dir)
    plugin_id, package_id = req["plugin_id"], req["package_id"]
    warnings: list[str] = []
    att = _latest_attempt(sim, package_id)
    if not req.get("ok", True):
        if att is not None:
            att.setdefault("activation_failures", []).append({"round": round_, "message": req.get("message", "")})
        store.save(run_dir, sim)
        store.log_event(run_dir, "activate_failed", {"plugin_id": plugin_id, "package_id": package_id})
        return {"attempt_id": att["id"] if att else None, "warnings": warnings}
    if att is None:
        att = store.new_attempt(sim, None, {"round": round_, "plugin_id": plugin_id, "package_id": package_id,
                                            "backfilled": True, "what": "(defined outside SIM)", "predictions": [],
                                            "risks": [], "predicted": ["improve_rate"], "change_type": "new"})
        warnings.append(f"{package_id} was not defined through evolve_define; recorded as backfilled {att['id']}")
    elif isinstance(att.get("activated_round"), int):
        problem = _problem_of(sim, att)
        clone = {k: v for k, v in att.items() if k in (
            "plugin_id", "package_id", "name", "what", "rationale", "module", "files", "code_path", "predictions",
            "risks", "predicted", "lessons_used", "domain")}
        att = store.new_attempt(sim, problem, {**clone, "round": round_, "change_type": "rollback",
                                               "reactivation_of": att["id"]})
    for other in store.attempts_of_plugin(sim, plugin_id):
        if other is not att and other.get("status") == "active":
            other["status"], other["ended_round"] = "superseded", round_
    changed = req.get("changed") or {}
    att["status"], att["accepted"], att["activated_round"] = "active", True, round_
    att["slots"] = sorted(changed)
    if not att.get("module"):
        att["module"] = ",".join(sorted(changed))
    if not changed and req.get("mode") == "run":
        warnings.append("no search slot changed; SIM will record this change as not_activated")
    notes = update_observations(sim, run_dir, task_dir)
    store.save(run_dir, sim)
    store.log_event(run_dir, "activate", {"attempt": att["id"], "plugin_id": plugin_id, "package_id": package_id,
                                          "round": round_, "slots": att["slots"]})
    return {"attempt_id": att["id"], "warnings": warnings, "notes": notes}


def cmd_deactivate(req: dict) -> dict:
    sim, run_dir, task_dir, _ = _open(req)
    round_ = store.current_round(run_dir)
    ended = []
    for att in store.attempts_of_plugin(sim, req["plugin_id"]):
        if att.get("status") == "active":
            att["status"], att["ended_round"] = "reverted", round_
            ended.append(att["id"])
    notes = update_observations(sim, run_dir, task_dir)
    store.save(run_dir, sim)
    store.log_event(run_dir, "deactivate", {"plugin_id": req["plugin_id"], "attempts": ended, "round": round_,
                                            "removed": bool(req.get("remove"))})
    return {"attempts": ended, "notes": notes}


def cmd_observe(req: dict) -> dict:
    sim, run_dir, task_dir, _ = _open(req)
    notes = update_observations(sim, run_dir, task_dir)
    chunks = store.read_chunks(run_dir)
    rows = candidate_rows(run_dir, task_dir)
    last = chunk_summary(rows, len(chunks) - 1) if chunks else {"n": 0}
    store.save(run_dir, sim)
    store.log_event(run_dir, "observe", {"round": len(chunks), "notes": notes})
    pending = [a["id"] for _, a in store.iter_attempts(sim) if a.get("final") and not a.get("decision")
               and not a.get("inherited") and not a.get("baseline")]
    lines = []
    if last.get("n"):
        lines.append("SIM chunk {c}: n={n}, improve_rate={i}, fail_rate={f}, new_best_rate={b}, duplicate_rate={d}, "
                     "parent_diversity={p}".format(c=last["chunk"], n=last["n"], i=last.get("improve_rate"),
                                                   f=last.get("fail_rate"), b=last.get("new_best_rate"),
                                                   d=last.get("duplicate_rate"), p=last.get("parent_diversity")))
    lines += [f"SIM: {note}" for note in notes]
    if pending:
        lines.append(f"SIM: finished changes awaiting sim_conclude: {', '.join(pending)}")
    return {"round": len(chunks), "chunk": last, "notes": notes, "pending_conclusions": pending,
            "summary": "\n".join(lines)}


def cmd_problem(req: dict) -> dict:
    sim, run_dir, _, _ = _open(req)
    round_ = store.current_round(run_dir)
    if req.get("merge_into"):
        problem = store.merge_problems(sim, req["merge_into"], req["name"])
        store.save(run_dir, sim)
        store.log_event(run_dir, "merge", {"keep": problem["id"], "drop": req["name"]})
        return {"problem_id": problem["id"], "merged": True}
    problem, created, similar = store.open_problem(sim, req["name"], module=str(req.get("module") or ""),
                                                   round_=round_, evidence=str(req.get("evidence") or ""))
    if req.get("status") in ("open", "solved", "abandoned"):
        problem["status"] = req["status"]
    store.save(run_dir, sim)
    store.log_event(run_dir, "problem", {"problem": problem["id"], "created": created})
    return {"problem_id": problem["id"], "created": created, "similar": similar,
            "cooldown_until": cooldown_of(sim, problem["id"], round_)}


def cmd_conclude(req: dict) -> dict:
    sim, run_dir, task_dir, ctx = _open(req)
    round_ = store.current_round(run_dir)
    problem, att = store.find_attempt(sim, req["attempt_id"])
    if att is None:
        raise SimError(f"unknown attempt {req['attempt_id']!r}")
    decision = req.get("decision")
    if decision not in ("keep", "revert", "revise"):
        raise SimError("decision must be keep, revert or revise")
    warnings: list[str] = []
    if not att.get("final"):
        warnings.append(f"{att['id']} is still under evidence (verdict {att.get('verdict') or 'pending'}); the decision "
                        "is recorded, the observation keeps updating")
    att["decision"], att["decision_note"], att["decision_round"] = decision, str(req.get("note") or ""), round_
    reply = str(req.get("reply") or "")
    parsed = parse_experience(reply) if reply else {}
    exp = dict(req.get("experience") or {}) or {k: v for k, v in parsed.items() if k != "edits"}
    if parsed.get("edits"):
        att["edits"] = parsed["edits"]
    elif req.get("edits"):
        att["edits"] = str(req["edits"])
    lesson = None
    if has_experience(exp):
        confidence = str(exp.get("confidence") or "medium")
        if att.get("verdict") not in ("helped", "hurt", "no observed effect") and confidence.lower().startswith("high"):
            confidence = f"low (downgraded: verdict is {att.get('verdict') or 'pending'}) — {confidence}"
            warnings.append("a lesson resting on a confounded or unresolved change is a guess; confidence set to low")
        text = " ".join(str(exp.get(k, "")) for k in ("cue", "lesson", "evidence"))
        hits = leak_hits(text, top_solutions(run_dir, task_dir))
        if hits:
            raise SimError("the lesson repeats solution code of this task's candidates "
                           f"({hits[0]['candidate']}, {hits[0]['longest_common']} chars); SIM stores search mechanisms "
                           "only — restate it without the solution")
        lesson = store.new_lesson(sim, {
            "cue": exp["cue"].strip(), "lesson": exp["lesson"].strip(), "evidence": exp["evidence"].strip(),
            "confidence": confidence, "problem_ids": [problem["id"]] if problem else [], "attempt_ids": [att["id"]],
            "module": att.get("module") or "", "run": sim["run_id"], "origin": "this",
            "support_dnf": [[sim["run_id"]]], "scope": ctx.get("benchmark"), "created_round": round_,
            "verdict": att.get("verdict"),
        })
        others = [item for item in sim["lessons"] if item.get("origin") != "this" and item.get("status") != "revoked"]
        rec = recurrence(lesson, others)
        if rec["promote"]:
            lesson["status"] = "promoted"
            lesson["support_dnf"] += [[run] for run in rec["runs"]]
            lesson["recurs_with"] = rec["relevant"]
    elif reply and "NO_ENTRY" not in reply and exp:
        warnings.append("the <experience> block needs cue, lesson and evidence; no lesson stored")
    if req.get("problem_status") in ("open", "solved", "abandoned") and problem is not None:
        problem["status"] = req["problem_status"]
    store.save(run_dir, sim)
    store.log_event(run_dir, "conclude", {"attempt": att["id"], "decision": decision,
                                          "lesson": lesson["id"] if lesson else None})
    return {"attempt_id": att["id"], "verdict": att.get("verdict"), "decision": decision,
            "lesson_id": lesson["id"] if lesson else None, "lesson_status": lesson["status"] if lesson else None,
            "plugin_id": att.get("plugin_id"), "active": att.get("status") == "active", "warnings": warnings}


def cmd_render(req: dict) -> dict:
    sim, run_dir, _, _ = _open(req)
    return {"text": render(sim, store.current_round(run_dir), full=bool(req.get("full")))}


def cmd_status(req: dict) -> dict:
    sim, run_dir, task_dir, _ = _open(req)
    chunks = store.read_chunks(run_dir)
    rows = candidate_rows(run_dir, task_dir)
    return {
        "run_id": sim["run_id"],
        "round": len(chunks),
        "text": render(sim, len(chunks), full=bool(req.get("full"))),
        "chunks": [chunk_summary(rows, i) for i in range(len(chunks))],
        "metrics": {name: {"kind": kind, "default_min_effect": eff, "meaning": desc}
                    for name, (kind, eff, desc) in METRICS.items()},
        "inherited": sim.get("inherited"),
    }


def _library(req: dict, ctx: dict) -> Library:
    home = req.get("sim_home") or ctx.get("sim_home")
    if not home:
        raise SimError("no SIM home: set EVOLVE_SIM_HOME or DSH_HOME")
    return Library(root=Path(home), domain=str(ctx["benchmark"]))


def cmd_export(req: dict) -> dict:
    sim, run_dir, task_dir, ctx = _open(req)
    lib = _library(req, ctx)
    read = _read_code(run_dir)
    active = sorted([(p, a) for p, a in store.iter_attempts(sim) if a.get("status") == "active"],
                    key=lambda pa: (pa[1].get("activated_round", 0), pa[1]["id"]))
    harness, plugins = {}, []
    for problem, att in active:
        code = read(att) if not att.get("inherited_code") else att["inherited_code"]
        rel = f"{att['plugin_id']}/{att['package_id']}.js"
        harness[rel] = code
        plugins.append({"path": rel, "name": att.get("name", ""), "purpose": att.get("what", ""),
                        "attempt": att["id"], "problem": problem["id"] if problem else None,
                        "activated_round": att.get("activated_round"), "verdict": att.get("verdict")})
    solutions = top_solutions(run_dir, task_dir)
    lessons = [dict(lesson) for lesson in sim["lessons"] if lesson.get("status") not in ("pruned", "revoked")]
    texts = list(harness.values()) + [f"{x.get('cue')} {x.get('lesson')} {x.get('evidence')}" for x in lessons] + [
        f"{p['name']} {p.get('evidence', '')}" for p in sim["problems"]]
    hits = [hit for text in texts for hit in leak_hits(text, solutions)]
    if hits and not req.get("force"):
        raise SimError(f"export refused: memory repeats this task's solution code ({hits[0]}); fix or pass force")
    entry = f"{ctx['task']}__{sim['run_id']}"
    manifest = {
        "run_id": sim["run_id"], "task": ctx["task"], "benchmark": ctx["benchmark"], "model": ctx.get("model"),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "round": store.current_round(run_dir),
        "inherited": sim.get("inherited"), "carried_from": sim.get("carried_from", []), "plugins": plugins,
        "reason": req.get("reason") or "manual",
    }
    edits = "\n\n".join(f"### {a['id']} {a.get('name', '')}\n{a['edits']}" for _, a in store.iter_attempts(sim)
                        if a.get("edits") and not a.get("inherited"))
    sim["exports"].append({"entry": entry, "at": manifest["exported_at"], "reason": manifest["reason"]})
    store.save(run_dir, sim)
    path = lib.add(entry, harness, sim=sim, manifest=manifest, edits=edits, lessons=lessons, run_id=sim["run_id"])
    store.log_event(run_dir, "export", {"entry": entry, "path": str(path)})
    return {"entry": entry, "path": str(path), "plugins": len(plugins), "lessons": len(lessons),
            "problems": len(sim["problems"]), "leak_hits": hits}


def _pick_source(lib: Library, ctx: dict, req: dict) -> Path:
    source = req.get("source")
    if source:
        candidate = Path(source)
        if not candidate.is_dir():
            candidate = lib.entry_dir(source)
        if not (candidate / "sim.json").is_file():
            raise SimError(f"no SIM entry at {source!r}")
        return candidate
    best, best_at = None, ""
    for name in lib.entries():
        d = lib.dir / "harnesses" / name
        try:
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("task") == ctx["task"] and not req.get("same_task"):
            continue
        if manifest.get("exported_at", "") > best_at:
            best, best_at = d, manifest.get("exported_at", "")
    if best is None:
        raise SimError(f"the SIM library for {ctx['benchmark']!r} has no entry from another task; run cold")
    return best


def cmd_inherit(req: dict) -> dict:
    sim, run_dir, _, ctx = _open(req)
    mode = req.get("mode")
    if mode not in ("cold", "harness", "problems", "full"):
        raise SimError("mode must be cold, harness, problems or full")
    round_ = store.current_round(run_dir)
    warnings = [] if round_ == 0 else [f"inheriting at round {round_}; SIM's transfer conditions inherit before the first evolve_run"]
    if mode == "cold":
        sim["inherited"] = {"mode": "cold", "sources": [], "round": round_}
        store.save(run_dir, sim)
        store.log_event(run_dir, "inherit", {"mode": "cold"})
        return {"mode": "cold", "plugins": [], "warnings": warnings}
    lib = _library(req, ctx)
    src_dir = _pick_source(lib, ctx, req)
    src = json.loads((src_dir / "sim.json").read_text(encoding="utf-8"))
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    src_run = src.get("run_id") or src_dir.name
    imported_p, imported_l = [], []
    if mode in ("problems", "full"):
        remap = {}
        for old in src.get("problems", []):
            if old.get("status") == "revoked":
                continue
            pid = f"P{sim['next_id']}"
            sim["next_id"] += 1
            remap[old["id"]] = pid
            atts = []
            for a in old.get("attempts", []):
                atts.append({**a, "inherited": True, "origin_run": a.get("origin_run") or src_run,
                             "id": f"{src_run}:{a['id']}"})
            sim["problems"].append({**old, "id": pid, "attempts": atts, "origin": src_run,
                                    "opened_run": old.get("opened_run") or src_run,
                                    "inherited_e_value": float(old.get("e_value", 1.0)), "e_value": float(old.get("e_value", 1.0))})
            sim["aliases"][f"{src_run}:{old['id']}"] = pid
            imported_p.append(pid)
        for old in src.get("lessons", []):
            if old.get("status") in ("pruned", "revoked"):
                continue
            new = store.new_lesson(sim, {k: v for k, v in old.items() if k not in ("id",)})
            new.update(origin=src_run, source_id=f"{src_run}:{old['id']}", run=old.get("run") or src_run,
                       inherited_uses=old.get("usage_count", 0), inherited_wins=old.get("success_count", 0),
                       problem_ids=[remap.get(pid, pid) for pid in old.get("problem_ids", [])],
                       support_dnf=old.get("support_dnf") or [[old.get("run") or src_run]])
            imported_l.append(new["id"])
    plugins = []
    if mode in ("harness", "full"):
        for item in manifest.get("plugins", []):
            path = src_dir / "harness" / item["path"]
            if path.is_file():
                plugins.append({**item, "host_code": path.read_text(encoding="utf-8")})
    carried = [run for run in src.get("carried_from", []) + [src_run] if run]
    sim["carried_from"] = list(dict.fromkeys(sim.get("carried_from", []) + carried))
    sim["inherited"] = {"mode": mode, "sources": [str(src_dir)], "round": round_, "source_run": src_run,
                        "source_task": manifest.get("task")}
    store.save(run_dir, sim)
    store.log_event(run_dir, "inherit", {"mode": mode, "source": str(src_dir), "problems": imported_p,
                                         "lessons": imported_l, "plugins": [p["path"] for p in plugins]})
    return {"mode": mode, "source": str(src_dir), "source_task": manifest.get("task"), "source_run": src_run,
            "problems": imported_p, "lessons": imported_l, "plugins": plugins, "warnings": warnings}


def cmd_inherit_bind(req: dict) -> dict:
    """Record the inherited plugins after the JS side re-defined and activated them."""
    sim, run_dir, _, _ = _open(req)
    round_ = store.current_round(run_dir)
    out = []
    for b in req.get("bindings") or []:
        code = b.get("host_code") or ""
        rel = f"{store.PLUGINS_DIR}/{b['plugin_id']}/{b['package_id']}.js"
        path = store.sim_dir(run_dir) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        att = store.new_attempt(sim, None, {
            "round": round_, "plugin_id": b["plugin_id"], "package_id": b["package_id"], "name": b.get("name", ""),
            "what": b.get("purpose", ""), "change_type": "inherited", "baseline": True, "files": [rel], "code_path": rel,
            "source": b.get("source"), "predictions": [], "risks": [], "predicted": [],
        })
        if b.get("ok"):
            att.update(status="active", accepted=True, activated_round=round_, slots=sorted(b.get("changed") or {}))
        else:
            att.update(status="failed", activation_error=b.get("message", ""))
        out.append(att["id"])
    store.save(run_dir, sim)
    store.log_event(run_dir, "inherit_bind", {"attempts": out})
    return {"attempts": out}


def cmd_revoke(req: dict) -> dict:
    sim, run_dir, _, ctx = _open(req)
    runs = set(req.get("runs") or [])
    if not runs:
        raise SimError("revoke needs `runs`")
    dropped = revoke(sim, runs)
    store.save(run_dir, sim)
    store.log_event(run_dir, "revoke", {"runs": sorted(runs), "dropped": dropped})
    return {"dropped": dropped, "carried_from": sim["carried_from"]}


COMMANDS = {
    "define": cmd_define,
    "activate": cmd_activate,
    "deactivate": cmd_deactivate,
    "observe": cmd_observe,
    "problem": cmd_problem,
    "conclude": cmd_conclude,
    "render": cmd_render,
    "status": cmd_status,
    "export": cmd_export,
    "inherit": cmd_inherit,
    "inherit_bind": cmd_inherit_bind,
    "revoke": cmd_revoke,
}


def handle(req: dict) -> dict:
    command = req.get("command")
    if command not in COMMANDS:
        raise SimError(f"unknown SIM command {command!r}")
    return COMMANDS[command](req)


def main(argv: list[str]) -> int:
    try:
        req = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        reply = {"ok": True, "result": handle(req)}
    except SimError as error:
        reply = {"ok": False, "error": str(error)}
    except Exception as error:  # noqa: BLE001
        reply = {"ok": False, "error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-2000:]}
    sys.stdout.write("\n" + json.dumps(reply, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()
    return 0
