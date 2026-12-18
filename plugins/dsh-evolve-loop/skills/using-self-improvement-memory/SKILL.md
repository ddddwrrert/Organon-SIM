---
name: using-self-improvement-memory
description: Use whenever you change the search strategy, read an evolve_run result, or start or finish a run. Explains the self-improvement memory (SIM) — problems, attempts, predictions, verdicts and lessons — how to record a change so it can be judged, how to read the verdicts, how to conclude an attempt, and how memory is carried between runs.
---

# Using the self-improvement memory (SIM)

SIM is your record of how you improved the search: which **problems** you found in the search mechanism, which **attempts** (plugin versions) you made against each, what each attempt **predicted**, and what the run then **showed**. It follows the Self-Improvement Memory of arXiv 2611.18856. A compact view is in your context at every step; the full record is `run/sim/sim.json`, and `sim_status` prints it.

SIM is about the search, never about the task's solution. Workers never see it. Do not put solution code, algorithms for the task, or parameter values of a solution into a problem, a rationale or a lesson; SIM refuses lessons and exports that repeat this task's solution code.

## The cycle

1. **Diagnose a problem.** Name a root cause in the search — "selection keeps drawing the same parent", "workers repeat the parent's approach", "most children fail evaluation" — with the evidence that shows it (chunk metrics, population pattern, evaluation errors). Check the problems already in memory first; reuse an existing id when it is the same root cause.
2. **Define the attempt with what it predicts.** Pass the SIM fields to `evolve_define`:
   - `problem`: an existing id (`P2`) or a new root-cause statement;
   - `predictions`: the metrics this change should move once active, e.g. `[{ metric: "improve_rate", direction: "up" }]`;
   - `risks`: metrics it might harm, with the harmful direction, e.g. `[{ metric: "fail_rate", direction: "up" }]`;
   - `rationale`, `module`, `lessons_used` (lesson ids you are applying).

   Read `sim.warnings` in the result: near duplicates of earlier attempts, problems on cooldown, similar problems.
3. **Activate it, then run a chunk.** `evolve_activate` marks the attempt active from the next `evolve_run`. Change one thing at a time: two changes activated before the same chunk share their evidence, and SIM records both as `confounded`.
4. **Read the verdict.** After every `evolve_run`, SIM recomputes each attempt's verdict over the chunks since it became active (cut at the next change), against the chunks since the previous change:
   - `helped` — a prediction moved significantly in its direction and no risk was realized;
   - `hurt` — a prediction moved significantly the wrong way, or a risk was realized without any gain;
   - `no observed effect` — enough data to detect the predicted effect, and none was seen;
   - `inconclusive` — not enough data yet; `q` is the share of the required sample collected so far (`q < 1` means run more before judging);
   - `confounded` — another change took effect in the same round;
   - `not_activated` — the plugin was not running in the chunks after activation.

   `e` is anytime-valid evidence for the prediction (e ≥ 20 is strong); you may look after every chunk without inflating it. The `change_verdict` (EFFECTIVE, PARTIALLY_EFFECTIVE, INEFFECTIVE, HARMFUL, MIXED) counts confirmed predictions and realized risks.
5. **Conclude.** When an attempt is finished (its window closed by your next change, or decisive evidence), call `sim_conclude` with `keep`, `revert` (deactivates the plugin) or `revise` (define a new version next), and a `reply` with:
   - an `<edits>` block — component, candidates (attempt ids), change, observed, verdict;
   - at most one `<experience>` block — `cue` (the shape of situation), `lesson` (the operation on the search, naming the component), `evidence` (the attempt rows it rests on), `confidence` — or the single line `NO_ENTRY` when the record shows no reusable contrast.

   A lesson resting on a confounded or unresolved verdict is a guess and is stored with low confidence. Adoption alone never establishes that a change helped.

## Rules for using the memory (SIM App. D.2)

1. Treat entries as prior experience, with the flexibility to choose a different edit.
2. Check the domain, benchmark and model behind each entry.
3. Start with an existing diagnosis when it explains the current failure.
4. Reuse the rationale and reassess the edit after a benchmark or model change.
5. Revise, replace or override a change when new evidence warrants it.
6. Revisit a tested direction only when new evidence justifies it — the DO-NOT-re-propose list in your context names them; say in `rationale` what is new.
7. Create a new problem entry when existing diagnoses do not explain the failure.
8. Give task-specific evidence more weight in similar settings, and less when both benchmark and model change.

Two more from the run's own statistics:

- **Do not learn from luck.** One strong or weak chunk is not a verdict. Wait for `q ≥ 1` or strong `e` before concluding `helped` or `no observed effect`.
- **Respect cooldowns.** A problem attempted several times without progress goes on cooldown for a few rounds; work on another problem, then return with a fresh attempt window.

## Across runs

- **Start:** before the first `evolve_run`, choose how this run starts with `sim_inherit`: `cold` (nothing), `harness` (the latest other task's active plugins, re-defined and activated), `problems` (its problems, attempts and lessons, no plugins), or `full` (both). Inherited entries are evidence from another task, not instructions; their verdicts are not proof for this task.
- **Finish:** when the budget is used up, the run is exported automatically to the SIM library (`EVOLVE_SIM_HOME`, else `<DSH home>/evolve-sim/<benchmark>/`, with an `INDEX.md`). `sim_export` writes a checkpoint earlier.
- **Lessons recur or fade.** A lesson becomes `promoted` once a similar lesson recurs in another run; lessons cited by attempts that keep failing lose weight and are pruned. `sim_revoke` withdraws a source run; a lesson survives only if another run still supports it.

## Metrics SIM can test

| metric | kind | meaning |
| --- | --- | --- |
| `improve_rate` | rate | share of new candidates whose fitness beats their parent's |
| `fail_rate` | rate | share whose evaluation failed (fitness 0) |
| `new_best_rate` | rate | share that set a new best of the run |
| `duplicate_rate` | rate | share whose solution region is a near copy of the parent's |
| `rel_gain` | per candidate | (child − parent) / parent in merit, clipped to [−1, 1] |
| `best_increment` | per candidate | relative rise of the running best caused by the candidate |

All are computed from the recorded population and the official fitness; SIM never re-evaluates a candidate.
