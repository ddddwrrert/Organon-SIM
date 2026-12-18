# Third-party code in the SIM core

`third_party/` holds code taken from other projects, each directory with its original license. Every file states the
source commit and what was changed.

| directory | source (commit) | license | used for |
| --- | --- | --- | --- |
| `llm_power/` | llm-power (`0de9fe1`) — copied whole | MIT | required sample size, resolution `q`, power |
| `harness2/` | google-research/harness2 (`6868817`) — `library.py`, `selection.py`, `prompts.py` excerpts | Apache-2.0 | `<edits>`/`<experience>` record, `has_experience`, experience library and `INDEX.md` |
| `rsihub/` | Simple-Agent-Lab/RSIHub (`0b74ebe`) — `analyze/ahe.py`, `mutate/ahe.py`, `novelty/diff_similarity.py` excerpts | Apache-2.0 (see `NOTICE`) | change verdicts, prediction/risk evaluation, diff novelty |
| `ism/` | ISM (`6215452`) — `_ism_audit`, `_ism_promote`, `_ism_prune` | MIT | lesson audit, promotion/demotion, pruning |
| `recmem/` | RecMem (`a84252f`) — recurrence gate of `add_memory` | MIT | promoting lessons that recur across runs |
| `mem_support/` | 02-memory-support (`467b302`) — `kit/wkit/policy.py` | MIT | `keep()` for revoking a source run |
| `modularrsi/` | ModularRSI (`ed1e545`) — `editor_memory.py`, router `Ledger` | **CC BY-NC 4.0 (non-commercial)** | taboo index, per-problem cooldown |

Written for SIM (no reusable implementation existed): the SIM store and schema (arXiv 2611.18856, App. D), the
before/after windows and verdict rules, the betting e-process (`simcore/evidence.py`), the leak guard and the
Organon/DSH bridge.

The ModularRSI excerpts are licensed for non-commercial use only. Replace `third_party/modularrsi/` before any
commercial use; `simcore/lifecycle.py` and `simcore/render.py` are the only callers.
