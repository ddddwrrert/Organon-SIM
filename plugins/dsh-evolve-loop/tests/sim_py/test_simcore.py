import json
import subprocess
import sys
from pathlib import Path

import pytest

SIM_PY = Path(__file__).resolve().parents[2] / "src" / "sim_py"
sys.path.insert(0, str(SIM_PY))

from simcore import store  # noqa: E402
from simcore.cli import SimError, handle  # noqa: E402
from simcore.evidence import betting_e_value  # noqa: E402
from simcore.lifecycle import revoke  # noqa: E402
from simcore.metrics import candidate_rows, evolve_region  # noqa: E402
from simcore.verdict import compare  # noqa: E402

PLUGIN = "export default { name: 'x', apply(ctx) { ctx.effect(() => evolve.register('select', s)) } }"


class Run:
    def __init__(self, root: Path, name: str = "task_a"):
        self.task = root / "bench" / name
        self.run = self.task / "run"
        (self.run / "candidates").mkdir(parents=True)
        (self.task / "task.json").write_text(json.dumps({"program": "main.py", "timeout": 5, "max_retries": 0}))
        self.n = 0
        self.home = root / "simhome"
        self._add("c000000", None, 1.0)
        self.chunk_ids: list[str] = []

    def _add(self, cid, parent, fitness, body=None):
        d = self.run / "candidates" / cid
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.py").write_text(f"import x\n#EVOLVE_START\n{body or 'v = ' + repr(cid)}\n#EVOLVE_END\n")
        with open(self.run / "population.jsonl", "a") as handle_:
            handle_.write(json.dumps({"id": cid, "parent": parent, "fitness": fitness, "survival": "yes"}) + "\n")

    def chunk(self, fitnesses, plugins=None):
        ids = []
        for f in fitnesses:
            self.n += 1
            cid = f"c{self.n:06d}"
            self._add(cid, "c000000", f)
            ids.append(cid)
        row = {"index": len(store.read_chunks(self.run)), "new_ids": ids}
        if plugins is not None:
            row["plugins"] = plugins
        (self.run / "sim").mkdir(parents=True, exist_ok=True)
        with open(self.run / "sim" / "chunks.jsonl", "a") as h:
            h.write(json.dumps(row) + "\n")
        return handle(self.req("observe"))

    def req(self, command, **extra):
        return {"command": command, "run_dir": str(self.run), "task_dir": str(self.task),
                "context": {"benchmark": "bench", "session": "s1", "model": "m"}, "sim_home": str(self.home), **extra}


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


def define(run, package, problem="selection keeps picking the same parent", **sim):
    return handle(run.req("define", plugin_id="evo1", package_id=package, name="tournament", purpose="spread parents",
                          host_code=PLUGIN + package, sim={"problem": problem, **sim}))


def test_evolve_region_strips_markers():
    assert evolve_region("a\n#EVOLVE_START\nb\nc\n#EVOLVE_END\nd") == "b\nc"
    assert evolve_region("no markers") == "no markers"


def test_e_value_grows_only_against_a_false_null():
    assert betting_e_value([1] * 30, 0.2) > 100
    assert betting_e_value([0] * 30, 0.2) <= 1.0


def test_compare_binary_confirms_a_large_effect_and_reports_resolution():
    r = compare("improve_rate", [0] * 18 + [1] * 2, [1] * 16 + [0] * 4, "up")
    assert r["result"] == "confirmed" and r["e_value"] > 1
    small = compare("improve_rate", [0, 1, 0, 0], [1, 0, 1, 0], "up")
    assert small["result"] in ("inconclusive", "insufficient") and small["q"] < 1


def test_full_cycle_define_activate_observe_conclude(run):
    run.chunk([1.0] * 9 + [1.2])
    d = define(run, "pkg1", predictions=[{"metric": "improve_rate", "direction": "up"}],
               risks=[{"metric": "fail_rate", "direction": "up"}], rationale="parent concentration")
    assert d["problem_created"] and d["attempt_id"] == "A1"
    handle(run.req("activate", plugin_id="evo1", package_id="pkg1", mode="run", changed={"select": {}}))
    out = run.chunk([1.5] * 9 + [0.9], plugins=[{"plugin_id": "evo1", "package_id": "pkg1"}])
    assert "A1" in out["summary"]
    handle(run.req("deactivate", plugin_id="evo1"))
    sim = store.load(run.run)
    att = sim["problems"][0]["attempts"][0]
    assert att["verdict"] == "helped" and att["final"] and att["change_verdict"] == "EFFECTIVE"
    assert att["fixed"] == ["improve_rate"] and sim["problems"][0]["e_value"] > 1
    reply = ("<edits>\ncomponent: select\ncandidates: A1\nchange: tournament\nobserved: more improvements\n"
             "verdict: helped\n</edits>\n<experience>\ncue: one parent dominates selection\n"
             "lesson: in select, sample parents by tournament of size 3\nevidence: A1 improve_rate 0.1 -> 0.9\n"
             "confidence: high\n</experience>")
    c = handle(run.req("conclude", attempt_id="A1", decision="keep", reply=reply))
    assert c["lesson_id"] == "L1" and c["lesson_status"] == "candidate"
    text = handle(run.req("render"))["text"]
    assert "P1" in text and "L1" in text


def test_simultaneous_changes_are_confounded(run):
    run.chunk([1.0] * 10)
    define(run, "pkg1")
    handle(run.req("define", plugin_id="evo2", package_id="pkg2", name="b", purpose="b", host_code="other code" * 20,
                   sim={"problem": "mutation prompt too long"}))
    handle(run.req("activate", plugin_id="evo1", package_id="pkg1", mode="run", changed={"select": {}}))
    handle(run.req("activate", plugin_id="evo2", package_id="pkg2", mode="run", changed={"mutate": {}}))
    run.chunk([2.0] * 10)
    verdicts = {a["verdict"] for _, a in store.iter_attempts(store.load(run.run))}
    assert verdicts == {"confounded"}


def test_package_not_running_is_not_activated(run):
    run.chunk([1.0] * 5)
    define(run, "pkg1")
    handle(run.req("activate", plugin_id="evo1", package_id="pkg1", mode="run", changed={}))
    run.chunk([1.0] * 5, plugins=[])
    handle(run.req("deactivate", plugin_id="evo1"))
    _, att = store.find_attempt(store.load(run.run), "A1")
    assert att["verdict"] == "not_activated"


def test_duplicate_code_and_taboo_revisit_are_flagged(run):
    run.chunk([1.0] * 10)
    define(run, "pkg1")
    handle(run.req("activate", plugin_id="evo1", package_id="pkg1", mode="run", changed={"select": {}}))
    run.chunk([0.5] * 10)
    handle(run.req("deactivate", plugin_id="evo1"))
    again = define(run, "pkg1")
    assert any("near duplicate" in w for w in again["warnings"])


def test_confounded_lesson_confidence_is_downgraded(run):
    run.chunk([1.0] * 4)
    define(run, "pkg1")
    out = handle(run.req("conclude", attempt_id="A1", decision="revise",
                         experience={"cue": "c", "lesson": "in select do x", "evidence": "none yet", "confidence": "high"}))
    lesson = store.get_lesson(store.load(run.run), out["lesson_id"])
    assert lesson["confidence"].startswith("low")


def test_leaking_solution_code_into_a_lesson_is_refused(run):
    body = "def solve(points):\n    return sorted(points, key=lambda p: (p[0] * 31 + p[1] * 17) % 1000003)[:42]"
    run._add("c000099", "c000000", 99.0, body=body)
    define(run, "pkg1")
    with pytest.raises(SimError):
        handle(run.req("conclude", attempt_id="A1", decision="keep",
                       experience={"cue": "c", "lesson": body, "evidence": "e"}))


def test_export_and_inherit_full_across_tasks(tmp_path):
    a = Run(tmp_path, "task_a")
    a.chunk([1.0] * 10)
    define(a, "pkg1")
    handle(a.req("activate", plugin_id="evo1", package_id="pkg1", mode="run", changed={"select": {}}))
    a.chunk([2.0] * 10)
    handle(a.req("conclude", attempt_id="A1", decision="keep",
                 experience={"cue": "one parent dominates", "lesson": "in select use tournament", "evidence": "A1"}))
    exported = handle(a.req("export", reason="test"))
    assert exported["plugins"] == 1 and (Path(exported["path"]) / "EXPERIENCE.md").is_file()
    assert (a.home / "bench" / "INDEX.md").is_file()

    b = Run(tmp_path, "task_b")
    got = handle(b.req("inherit", mode="full"))
    assert got["source_task"] == "task_a" and len(got["plugins"]) == 1 and got["problems"] == ["P1"]
    handle(b.req("inherit_bind", bindings=[{"plugin_id": "evo9", "package_id": "pkgX", "ok": True,
                                            "host_code": got["plugins"][0]["host_code"], "changed": {"select": {}}}]))
    sim = store.load(b.run)
    assert sim["carried_from"] == [store.load(a.run)["run_id"]]
    assert sim["lessons"][0]["origin"] != "this"

    # A recurring lesson in task_b is promoted, and revoking task_a's run withdraws only the
    # support that came from it.
    b.chunk([1.0] * 10)
    define(b, "pkgB", problem="selection keeps picking the same parent again")
    out = handle(b.req("conclude", attempt_id="A2", decision="keep",
                       experience={"cue": "one parent dominates", "lesson": "in select use tournament", "evidence": "A2"}))
    assert out["lesson_status"] == "promoted"
    sim = store.load(b.run)
    dropped = revoke(sim, {store.load(a.run)["run_id"]})
    assert sim["lessons"][0]["status"] == "revoked"
    assert store.get_lesson(sim, out["lesson_id"])["status"] == "promoted"
    assert out["lesson_id"] not in dropped


def test_problem_cooldown_after_repeated_failures(run):
    run.chunk([1.0] * 8)
    for i in range(3):
        define(run, f"pkg{i}")
        handle(run.req("activate", plugin_id="evo1", package_id=f"pkg{i}", mode="run" if i == 0 else "update",
                       changed={"select": {}}))
        run.chunk([1.0] * 8)
    handle(run.req("deactivate", plugin_id="evo1"))
    sim = store.load(run.run)
    entry = sim["ledger"]["P1"]
    assert entry["times_reflected"] == 3 and entry["cooldown_until_epoch"] >= 0
    later = define(run, "pkg9")
    assert any("cooldown" in w for w in later["warnings"])


def test_cli_entry_point_prints_one_json_reply(run, tmp_path):
    req = tmp_path / "req.json"
    req.write_text(json.dumps(run.req("status")))
    out = subprocess.run([sys.executable, "-B", str(SIM_PY / "sim_cli.py"), str(req)], capture_output=True, text=True)
    reply = json.loads(out.stdout.strip().splitlines()[-1])
    assert reply["ok"] and "metrics" in reply["result"]
