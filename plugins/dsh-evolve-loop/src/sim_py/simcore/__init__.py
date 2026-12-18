"""SIM for Organon: the Self-Improvement Memory of arXiv 2611.18856, kept by the orchestrator.

The memory records, per search run, the problems the orchestrator diagnosed in its own
search (a root cause in the search mechanism, never in the task's solution), every change
it tried against each problem, what each change predicted, and what the run then showed.
It is read only by the orchestrator, carried across runs through a harness2-style library,
and never shown to the workers that write candidate solutions.
"""

import sys
from pathlib import Path

_THIRD_PARTY = Path(__file__).resolve().parent.parent / "third_party"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))
