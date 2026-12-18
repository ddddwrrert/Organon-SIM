# MIT License — Copyright (c) the RecMem authors (see LICENSE in this directory).
#
# Adapted from RecMem @ a84252f6e5587fd4a8caac03ec9f6c732b7a7f35, recmem/rec_mem.py,
# RecMem.add_memory steps 2-3 (the recurrence gate in front of consolidation).
# Modifications: the embedding vector store is replaced by a caller-supplied similarity
# function over the pending items, and the consolidation / archive side effects are returned
# as a decision instead of being performed. The defaults (min_consolidation_cnt=6 looks at
# the top 2*min_consolidation_cnt hits, min_relevant_score=0.7) follow RecMem's.

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass
class GateDecision:
    consolidate: bool
    relevant_ids: list[str]
    relevant_count: int


def gate(
    new_item: str,
    pending: Sequence[tuple[str, str]],
    similarity: Callable[[str, str], float],
    *,
    min_consolidation_cnt: int = 6,
    min_relevant_score: float = 0.7,
    gating_raw_topk: int | None = None,
) -> GateDecision:
    """Step 2 of add_memory: count the pending items related to `new_item`; consolidate
    once the new item plus its relatives reach `min_consolidation_cnt`, else archive it
    as pending (step 3)."""
    top_k = gating_raw_topk if gating_raw_topk is not None else 2 * min_consolidation_cnt
    hits = sorted(((similarity(new_item, content), item_id) for item_id, content in pending), reverse=True)[:top_k]
    relevant_vec_ids = [item_id for score, item_id in hits if score > min_relevant_score]
    relevant_count = len(relevant_vec_ids) + 1
    return GateDecision(
        consolidate=relevant_count >= min_consolidation_cnt,
        relevant_ids=relevant_vec_ids,
        relevant_count=relevant_count,
    )
