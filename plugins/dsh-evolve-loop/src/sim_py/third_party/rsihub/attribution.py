# Copyright 2026 Simple Agent Lab and the RSIHub authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Extracted from Simple-Agent-Lab/RSIHub @ 0b74ebe8b5a710fffd22d3b9ccbc7e9177bb6062:
#   library/analyze/ahe.py          _transition, _change_verdict, and the per-change loop of
#                                   _change_evaluation (as change_evaluation)
#   library/mutate/ahe.py           MANIFEST_TEMPLATE
#   library/novelty/diff_similarity.py  the SequenceMatcher novelty rule (as diff_novelty)
# Modifications: change_evaluation takes the before/after outcome maps and the manifest as
# arguments instead of reading them from an RSIHub workspace; in Organon the "tasks" of a
# change are the predicted search metrics and an outcome is "pass" when the metric moved as
# predicted. diff_novelty takes the texts directly instead of git diffs.

from __future__ import annotations

import difflib
from typing import Any, Iterable

MANIFEST_TEMPLATE = {
    "iteration": 1,
    "changes": [
        {
            "id": "chg-1",
            "type": "new|improvement|rollback",
            "description": "what changed and why",
            "files": ["target/path.py"],
            "failure_pattern": "failure class addressed",
            "predicted_fixes": ["task-name"],
            "risk_tasks": [],
            "constraint_level": "middleware|tool_impl|tool_desc|skill|prompt|plugin|hook",
            "why_this_component": "why this component level fits the root cause",
        }
    ],
}


def _transition(before: str | None, after: str | None) -> str:
    if before == "fail" and after == "pass":
        return "fail_to_pass"
    if before == "pass" and after == "fail":
        return "pass_to_fail"
    if before == after == "pass":
        return "unchanged_pass"
    if before == after == "fail":
        return "unchanged_fail"
    return "unknown"


def _change_verdict(predicted: list[str], fixed: list[str], realized: list[str]) -> str:
    if realized and not fixed:
        return "HARMFUL"
    if realized and fixed:
        return "MIXED"
    if predicted and len(fixed) == len(predicted):
        return "EFFECTIVE"
    if fixed:
        return "PARTIALLY_EFFECTIVE"
    return "INEFFECTIVE"


def change_evaluation(before: dict[str, str], after: dict[str, str], changes: Iterable[dict]) -> dict[str, Any]:
    transitions = {
        task: _transition(before.get(task), after.get(task)) for task in sorted(before.keys() | after.keys())
    }
    changes = [change for change in changes if isinstance(change, dict)]
    predicted = {task for change in changes for task in change.get("predicted_fixes", [])}
    risks = {task for change in changes for task in change.get("risk_tasks", [])}
    evaluations = []
    for change in changes:
        change_predicted = [str(task) for task in change.get("predicted_fixes", [])]
        change_risks = [str(task) for task in change.get("risk_tasks", [])]
        fixed = [task for task in change_predicted if transitions.get(task) == "fail_to_pass"]
        still_failed = [task for task in change_predicted if task not in fixed]
        realized = [task for task in change_risks if transitions.get(task) == "pass_to_fail"]
        evaluations.append(
            {
                "change_id": str(change.get("id") or "unknown"),
                "description": str(change.get("description") or ""),
                "files": [str(path) for path in change.get("files", [])],
                "predicted_fixes": change_predicted,
                "actually_fixed": fixed,
                "still_failed": still_failed,
                "predicted_risks": change_risks,
                "risk_realized": realized,
                "verdict": _change_verdict(change_predicted, fixed, realized),
            }
        )
    unattributed = [
        task
        for task, transition in transitions.items()
        if transition == "pass_to_fail" and task not in predicted and task not in risks
    ]
    return {
        "status": "evaluated",
        "transitions": transitions,
        "prediction_results": {
            task: "confirmed" if transitions.get(task) == "fail_to_pass" else "not_confirmed"
            for task in sorted(predicted)
        },
        "risk_results": {
            task: "realized" if transitions.get(task) == "pass_to_fail" else "not_realized" for task in sorted(risks)
        },
        "change_evaluations": evaluations,
        "unattributed_regressions": unattributed,
        "summary": ", ".join(f"{item['change_id']}: {item['verdict']}" for item in evaluations),
    }


def diff_novelty(current: str, history: Iterable[str], threshold: float = 0.98) -> dict[str, Any]:
    """`novelty = 1 - max_similarity`; accepted only when the closest prior text is below
    `threshold`. An empty current text is treated as a duplicate."""
    if not current.strip():
        return {"novelty": 0.0, "accept": False, "similarity": 1.0, "closest": None}
    best, closest = 0.0, None
    for index, past in enumerate(history):
        if past.strip():
            ratio = difflib.SequenceMatcher(None, current, past).ratio()
            if ratio > best:
                best, closest = ratio, index
    return {"novelty": 1.0 - best, "accept": best < threshold, "similarity": best, "closest": closest}
