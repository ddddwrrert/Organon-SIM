# Copyright 2026 Google LLC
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
# Adapted from google-research/harness2 @ 6868817518876de8fd170c6a8354daca273b6191,
# harness2/core/library.py. Modifications: a "harness" is the set of Organon search-plugin
# sources (relative path -> source text) instead of a harness2 SurfaceSpec tree; the grader
# verdict assertion is replaced by the caller-supplied `guard`; entries additionally carry
# the SIM memory file `sim.json` and a `manifest.json`. Layout, add/forget/retain and the
# INDEX.md rebuild follow the original.

"""The per-domain experience library R: what earlier runs in this domain produced.

    <root>/<domain>/INDEX.md
    <root>/<domain>/harnesses/<run>/harness/<rel>   the full plugin tree of the run
    <root>/<domain>/harnesses/<run>/EXPERIENCE.md   what each edit did + lessons
    <root>/<domain>/harnesses/<run>/sim.json        the run's self-improvement memory
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .experience import _field, domain_dir, has_experience, slug


@dataclass
class Library:
    """One domain library: read before each run, appended after."""

    root: Path
    domain: str
    guard: Callable[[str], None] | None = None

    @property
    def dir(self) -> Path:
        return Path(self.root) / domain_dir(self.domain)

    @property
    def index(self) -> Path:
        return self.dir / "INDEX.md"

    def entry_dir(self, task_id: str) -> Path:
        return self.dir / "harnesses" / slug(task_id)

    def exists(self) -> bool:
        return self.index.is_file()

    def entries(self) -> list[str]:
        d = self.dir / "harnesses"
        return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.is_dir() else []

    def forget(self, task_ids: Sequence[str]) -> None:
        """Drop the entries for these tasks and rebuild INDEX.md; unknown tasks are ignored."""
        removed = False
        for tid in task_ids:
            d = self.entry_dir(tid)
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
                removed = True
        if removed:
            self.rebuild_index()

    def retain(self, task_ids: Sequence[str]) -> None:
        """Keep only the entries preceding the current task in this stream."""
        keep = {slug(task_id) for task_id in task_ids}
        self.forget([entry for entry in self.entries() if entry not in keep])

    def add(
        self,
        task_id: str,
        harness: Mapping[str, str],
        *,
        sim: dict,
        manifest: dict,
        edits: str = "",
        lessons: Sequence[dict] = (),
        why: str = "",
        run_id: str = "",
    ) -> Path:
        """Store one run's plugin tree, memory and lessons, and rebuild INDEX.md from disk.

        Unlike harness2, a run without a lesson is still stored: SIM's Harness Transfer and
        Problem-Only conditions need the tree and the problem memory even when nothing in
        the run qualifies as a transferable lesson. Only lessons passing has_experience are
        written into EXPERIENCE.md.
        """
        good = [exp for exp in lessons if has_experience(exp)]
        if self.guard is not None:
            for rel, text in harness.items():
                self.guard(text)
            self.guard(json.dumps(good) + why + edits)
        d = self.entry_dir(task_id)
        shutil.rmtree(d / "harness", ignore_errors=True)
        (d / "harness").mkdir(parents=True, exist_ok=True)
        for rel, text in harness.items():
            out = d / "harness" / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        (d / "sim.json").write_text(json.dumps(sim, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        lines = [
            f"# {task_id}",
            "",
            f"- run: `{run_id}`" if run_id else "- run: (unnamed)",
            f"- components: {_inventory(harness)}",
            "",
        ]
        if why.strip():
            lines += ["## Why this was chosen", why.strip(), ""]
        if edits.strip():
            lines += ["## What each edit did", edits.strip(), ""]
        for exp in good:
            lines += [f"## Transferable lesson{(' ' + exp['id']) if exp.get('id') else ''}"]
            lines += [
                f"- **{f}**: {str(exp[f]).strip()}"
                for f in ("cue", "lesson", "evidence", "confidence")
                if exp.get(f)
            ]
            lines += [""]
        (d / "EXPERIENCE.md").write_text("\n".join(lines), encoding="utf-8")
        self.rebuild_index()
        return d

    def rebuild_index(self) -> Path:
        """Regenerate INDEX.md from what is on disk."""
        rows = [
            f"# Library — {self.domain}",
            "",
            "Each entry is an earlier run in THIS domain, stored with its FULL search-plugin "
            "tree, its self-improvement memory and what each edit did. Browse this index, "
            "then open the entries that look relevant to the matter in front of you.",
            "",
        ]
        names = self.entries()
        if not names:
            rows.append("_(empty — this is the first run in this domain)_")
        for name in names:
            ed = self.dir / "harnesses" / name
            cue = _field(ed / "EXPERIENCE.md", "cue")
            tree = {str(p.relative_to(ed / "harness")): "" for p in (ed / "harness").rglob("*") if p.is_file()}
            rows += [
                f"## `harnesses/{name}/`",
                f"- harness: `harnesses/{name}/harness/` — {_inventory(tree)}",
                f"- why:     `harnesses/{name}/EXPERIENCE.md`",
                f"- memory:  `harnesses/{name}/sim.json`",
            ]
            if cue:
                rows.append(f"- cue:     {cue}")
            rows.append("")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index.write_text("\n".join(rows), encoding="utf-8")
        return self.index


def _inventory(tree: Mapping[str, str]) -> str:
    """A one-line census of the plugin packages actually in this tree."""
    n = sum(1 for rel in tree if rel.endswith(".js"))
    return f"{n} plugin package{'s' if n != 1 else ''}" if n else "no plugins (built-in search only)"
