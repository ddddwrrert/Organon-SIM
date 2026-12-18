# ModularRSI self-evolution code — CC BY-NC 4.0 (see LICENSE-MODULARRSI.md in this directory).
# Non-commercial use only. Attribution: the ModularRSI authors.
#
# Extracted from ModularRSI @ ed1e545bc60f050b404474e51ee18021777a0e23,
# src/harbor/agents/terminus_2_modular/self_evo/router.py: RouterConfig, LedgerEntry and
# Ledger. Modifications: the TrialSummary import is dropped (record_encounter only reads
# `.task` and `.n_pass`), the Bucket enum is reduced to the value string, and FILENAME is a
# constructor argument so SIM can keep one ledger per memory store. In SIM a "task" of the
# ledger is a SIM problem id and an "epoch" is a search chunk.

"""Per-problem attempt history with exhaustion cooldown.

Exhaustion enters a cooldown and later receives a fresh attempt window rather than a
permanent blacklist.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class RouterConfig:
    k: int = 3
    wasteful_episodes: int = 30
    wasteful_repeat_ratio: float = 0.5
    # a task that has been reflected on this many times WITHOUT progress goes
    # on cooldown for `cooldown_m` epochs (anti flip-flop / stop burning budget).
    stuck_n: int = 3
    cooldown_m: int = 2


@dataclass
class LedgerEntry:
    task: str
    ever_passed: bool = False  # has this task passed in ANY roll/epoch so far
    times_reflected: int = 0  # how many edits have targeted this task's failure
    reflections_without_progress: int = 0
    best_progress: float = 0.0  # best "closeness" seen (0..1); 1.0 once it passes
    cooldown_until_epoch: int = -1  # skip reflection on this task until this epoch
    cooldown_cycles: int = 0  # how many exhaust→cooldown→renew cycles so far
    last_bucket: str = ""
    last_epoch: int = -1


class Ledger:
    """Per-task repair history, persisted to `<run_dir>/<FILENAME>`."""

    FILENAME = "router_ledger.json"

    def __init__(self, entries: dict[str, LedgerEntry] | None = None):
        self._e: dict[str, LedgerEntry] = entries or {}

    @classmethod
    def load(cls, run_dir: Path, filename: str | None = None) -> "Ledger":
        p = Path(run_dir) / (filename or cls.FILENAME)
        try:
            raw = json.loads(p.read_text())
            return cls({k: LedgerEntry(**v) for k, v in raw.items()})
        except FileNotFoundError:
            return cls()
        except Exception:
            # corrupt ledger must never kill a run — start fresh, keep the file
            return cls()

    @classmethod
    def from_dict(cls, raw: dict) -> "Ledger":
        try:
            return cls({k: LedgerEntry(**v) for k, v in (raw or {}).items()})
        except Exception:
            return cls()

    def to_dict(self) -> dict:
        return {k: asdict(v) for k, v in self._e.items()}

    def save(self, run_dir: Path, filename: str | None = None) -> None:
        p = Path(run_dir) / (filename or self.FILENAME)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))

    def get(self, task: str) -> LedgerEntry:
        return self._e.get(task) or LedgerEntry(task=task)

    def _entry(self, task: str) -> LedgerEntry:
        if task not in self._e:
            self._e[task] = LedgerEntry(task=task)
        return self._e[task]

    def record_encounter(self, o, bucket: str, epoch: int) -> None:
        """After classifying a task this epoch: update ever_passed / bucket."""
        e = self._entry(o.task)
        if o.n_pass > 0:
            e.ever_passed = True
            e.best_progress = 1.0
        e.last_bucket = bucket
        e.last_epoch = epoch

    def record_reflection(self, task: str, made_progress: bool) -> None:
        """After an edit targeted this task's failure: bump the try counter and
        the no-progress streak (used to decide cooldown)."""
        e = self._entry(task)
        e.times_reflected += 1
        if made_progress:
            e.reflections_without_progress = 0
        else:
            e.reflections_without_progress += 1

    def start_cooldown(self, task: str, epoch: int, cfg: RouterConfig) -> None:
        self._entry(task).cooldown_until_epoch = epoch + cfg.cooldown_m

    def renew_attempt_window(self, task: str) -> None:
        """Cooldown expiry grants a fresh attempt window.

        The no-progress streak resets so the task re-enters FIXABLE_FAIL —
        without this, the counters stay over threshold and the task bounces
        straight back into exhaustion (the permanent-blacklist bug).
        `times_reflected` is kept as lifetime history; `cooldown_cycles`
        counts how often this task has been through the cycle."""
        e = self._entry(task)
        e.reflections_without_progress = 0
        e.cooldown_until_epoch = -1
        e.cooldown_cycles += 1


def tried_out(entry: LedgerEntry, cfg: RouterConfig) -> bool:
    """The exhaustion test of classify(): N tries with zero progress in this window."""
    return entry.times_reflected >= cfg.stuck_n and entry.reflections_without_progress >= cfg.stuck_n
