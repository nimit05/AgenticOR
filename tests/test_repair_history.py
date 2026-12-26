"""Failure history across method switches, fresh builds and runs (reviewer item P1-c). Owner: five-fx4-repair.

    starter/.venv/bin/python -m unittest tests.test_repair_history -v

fora.lessons (record, bounded summary, distinct defeats, earlier runs of the same key, a paired run's sibling tracks
left unread), the coordinator's entries (C1/C2, how each candidate was made, sealed names never recorded) and the
prompts that carry the history (A2's build and repair, A1's revision).
"""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, lessons, llm, registry
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.types import INFEASIBLE, OK, REGRESSION, REVISE, Case, Finding, Review
from tests.support import Script, as_json, make_ctx, toy_problem
from tests.test_a1a2_samples import GREEDY, a2_reply, formulation_json
from tests.test_coord_flow import Harness


def entry(sha: str, case: str = "reg-a", *, run: str = "p/r1", method: str = "m1", blocking: bool = True,
          key_id: str | None = "k1", how: str = "build", time: float = 1.0) -> dict:
    return {"time": time, "run": run, "key_id": key_id, "stage": "C1", "label": "C1-1", "candidate": sha[:12],
            "sha256": sha, "method": method, "how": how, "cases": 5, "passed": 4, "failed": 1,
            "failures": [{"case": case, "kind": "regression", "class": "infeasible", "blocking": blocking,
                          "message": "Infeasible: leg 3 is not covered", "input": f"in-{case}", "bytes": 2_000_000,
                          "seconds": 59.0, "limit": 60}],
            "tried": "greedy cover then CP-SAT", "diagnosis": ["the construction gives up at scale"]}


class LessonsUnitTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-lessons-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_record_and_summary_count_distinct_solvers_per_blocking_case(self):
        run = self.root / "runs" / "p" / "r1"
        for k, sha in enumerate(["a" * 64, "b" * 64, "a" * 64]):  # the same bytes twice count once
            lessons.record(run, entry(sha, method=f"m{k}", time=k))
        lessons.record(run, entry("c" * 64, case="train-x", blocking=False))
        hard = lessons.defeats(lessons.entries(run))
        self.assertEqual(list(hard), ["in-reg-a"])  # non-blocking failures are not defeats
        self.assertEqual(len(hard["in-reg-a"]["hashes"]), 2)
        text = lessons.section(run, "a2")
        self.assertIn("Failure history of this problem", text)
        self.assertIn("reg-a (regression, 1953 KB, limit 60 s): failed by 2 distinct solver(s)", text)
        self.assertIn("tried: greedy cover then CP-SAT", text)
        self.assertIn("diagnosis: the construction gives up at scale", text)
        self.assertIn("Do not repeat what failed", text)
        self.assertIn("formulation's feasibility strategy", lessons.section(run, "a1"))
        self.assertEqual(lessons.section(run, "a5"), "")  # the checker stays independent

    def test_summary_is_bounded(self):
        run = self.root / "r"
        for k in range(150):
            lessons.record(run, entry(f"{k:064x}", case=f"reg-{k % 9}", method="m" * 300, time=k))
        self.assertLessEqual(len(lessons.section(run, "a2")), lessons.CHARS)
        self.assertLessEqual(len(lessons.load(run)["entries"]), lessons.MAX_ENTRIES)

    def test_earlier_runs_of_the_same_key_are_read_and_sibling_tracks_are_not(self):
        runs = self.root / "runs"
        lessons.record(runs / "p" / "old1", entry("a" * 64, run="p/old1", time=1))
        lessons.record(runs / "p" / "old2" / "gpt-author", entry("b" * 64, run="p/old2/gpt-author", time=2))
        lessons.record(runs / "p" / "old3", entry("c" * 64, run="p/old3", key_id="other-key", time=3))
        lessons.record(runs / "p" / "now" / "gpt-author", entry("d" * 64, run="p/now/gpt-author", time=4))
        mine = runs / "p" / "now" / "opus-author"
        read = lessons.import_earlier(mine, runs, "p", key_id="k1", runs=6, exclude=runs / "p" / "now")
        shas = {e["sha256"][0] for e in lessons.load(mine)["earlier"]}
        self.assertEqual(shas, {"a", "b"})  # other key and the sibling track of the same paired run left out
        self.assertEqual(len(read), 3)  # the other key's file is read, its entries filtered
        # once per run: a resume keeps the first import
        lessons.record(runs / "p" / "old4", entry("e" * 64, run="p/old4", time=5))
        lessons.import_earlier(mine, runs, "p", key_id="k1", runs=6, exclude=runs / "p" / "now")
        self.assertNotIn("e", {e["sha256"][0] for e in lessons.load(mine)["earlier"]})
        # the summary labels attempts of earlier runs
        lessons.record(mine, entry("f" * 64, run="p/now/opus-author", time=6))
        self.assertIn("[earlier run p/old1]", lessons.section(mine, "a2"))

    def test_no_failures_no_section(self):
        run = self.root / "r"
        passing = entry("a" * 64) | {"failures": [], "failed": 0, "passed": 5}
        lessons.record(run, passing)
        self.assertEqual(lessons.section(run, "a2"), "")
        self.assertEqual(lessons.section(self.root / "missing", "a2"), "")


class PromptTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def test_discovery_sees_general_failures_but_still_runs_the_gate(self):
        problem = toy_problem()
        formulation = a1.parse_formulation(formulation_json(), version=1)
        fake = Script({"a2": [a2_reply(GREEDY)]})
        ctx = make_ctx(fake, overrides={"combined": {"enabled": True}})
        gate = Case("private-sized-example", problem.public[0].path, 5, REGRESSION, expected={"feasible": True})
        lessons.set_registry(ctx.run_dir, [entry("a" * 64, method="inherited trick")])
        lessons.record(ctx.run_dir, entry("b" * 64, case="recognizable-case", method="first construction"))
        candidate = a2.build(problem, formulation, formulation.methods[0], ctx, gate=[gate])
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn("first construction / infeasible", prompt)
        for detail in ("inherited trick", "recognizable-case", gate.name, "leg 3 is not covered"):
            self.assertNotIn(detail, prompt)
        self.assertEqual(candidate.metrics["gate"]["cases"], [gate.name])
        self.assertEqual(candidate.metrics["gate"]["failed"], [])

    def test_a2_build_and_a1_revision_carry_the_history(self):
        problem = toy_problem()
        formulation = a1.parse_formulation(formulation_json(), version=1)
        fake = Script({"a2": [a2_reply(GREEDY)]})
        ctx = make_ctx(fake)
        lessons.record(ctx.run_dir, entry("a" * 64, method="an earlier method"))
        a2.build(problem, formulation, formulation.methods[0], ctx)
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn("Failure history of this problem", prompt)
        self.assertIn("an earlier method", prompt)
        self.assertLess(prompt.index("Failure history"), prompt.index("## Task"))
        review = Review("C1", REVISE, "v1", findings=[Finding(observation="R2 is not enforced", owner="A1")])
        revised = formulation_json(responses=[{"finding": "F1", "action": "explained", "detail": "x binary"}])
        fake1 = Script({"a1": [as_json(revised)]})
        ctx1 = make_ctx(fake1, tmp=ctx.run_dir)
        a1.revise(problem, formulation, review, ctx1)
        self.assertIn("Failure history of this problem", fake1.requests[0][1][-1]["content"])


class CoordinatorHistoryTest(unittest.TestCase):
    def blocking_harness(self, overrides=None) -> tuple[Harness, Case]:
        h = Harness(self, overrides=(overrides or {}) | {"data": {"gate": 0}, "repair": {"feasibility": False}})
        witness = h.witnessed("reg-hard")
        case = Case("reg-hard", h.variant("reg-hard"), 5, REGRESSION, expected=witness)
        h.kit = replace(h.kit, regression=[case])
        h.outcome = lambda tag, c: (INFEASIBLE, None) if c.name == "reg-hard" else (OK, 10.0)
        return h, case

    def test_every_attempt_is_recorded_with_how_it_was_made(self):
        h, case = self.blocking_harness(overrides={"budget": {"same_failure_limit": 2, "repairs": 3}})
        coordinator.baseline_phase(h.problem, h.ctx)
        rows = lessons.entries(h.ctx.run_dir, earlier=False)
        c1 = [e for e in rows if e["stage"] == "C1"]
        self.assertTrue(c1)
        self.assertEqual({e["how"] for e in c1} >= {"build", "repair", "rebuild"}, True, [e["how"] for e in c1])
        self.assertEqual({e["method"] for e in c1}, {"m1", "m2"})
        for e in c1:
            self.assertEqual([f["case"] for f in e["failures"]], ["reg-hard"])
            self.assertTrue(e["failures"][0]["blocking"])
            self.assertEqual(len(e["sha256"]), 64)
            self.assertEqual(e["failures"][0]["bytes"], Path(case.path).stat().st_size)
        self.assertGreaterEqual(len(lessons.defeats(rows)[c1[0]["failures"][0]["input"]]["hashes"]), 3)
        # sealed stress names never enter the history
        text = json.dumps(rows)
        self.assertNotIn("stress-1", text)
        self.assertIn("failed by", lessons.section(h.ctx.run_dir, "a2"))

    def test_a_later_run_reads_the_earlier_runs_history(self):
        h, _case = self.blocking_harness()
        coordinator.baseline_phase(h.problem, h.ctx)
        later = make_ctx(None, tmp=h.ctx.run_dir.parent / "r2", overrides={"repair": {"feasibility": False}})
        later.settings.root = h.ctx.settings.root
        run = coordinator._Run(h.problem, later)
        run.history_start()
        earlier = lessons.load(later.run_dir)["earlier"]
        self.assertTrue(earlier)
        self.assertEqual({e["run"] for e in earlier}, {"toyknap/r1"})
        self.assertTrue(any(e["event"] == "earlier runs" for e in run.st["history"]))


class RegistryDiagnosticsTest(unittest.TestCase):
    """Plan task 2, bullet 4: the surviving DISCLOSED diagnostics of hashes that never had a failure history of their
    own (archived and legacy solvers, earlier pipelines): the registry's failed_by records on its regression suite
    join the history; a paired track never reads what its open sibling track recorded; restarts never duplicate."""

    def test_legacy_failures_join_the_history_the_sibling_stays_unread_and_restarts_add_no_duplicate(self):
        h = Harness(self, overrides={"data": {"gate": 0}, "repair": {"feasibility": False}})
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        case = Case("reg-hard", h.variant("reg-hard"), 5, REGRESSION, expected=h.witnessed("reg-hard"))
        legacy, sibling, older = "e" * 64, "f" * 64, "9" * 64
        note = {"status": "infeasible", "checker": {"outcome": "infeasible",
                                                    "first_line": "Infeasible: request 7 delivered before its pickup"}}
        registry.add_regressions(settings, key, [case.to_dict() | {"failure": note}], failed_by=legacy,
                                 why="native replay with the published checker", actor="replay")
        registry.add_regressions(settings, key, [case], failed_by=older, why="restored: Infeasible: leg 4 uncovered",
                                 actor="coordinator toyknap/P0/gpt-author")  # an earlier paired run: readable
        registry.add_regressions(settings, key, [case], failed_by=sibling, why="sibling's own repair check",
                                 actor="coordinator toyknap/P1/gpt-author")  # this paired run's other track
        folder = h.tmp / "runs" / "toyknap" / "P1" / "opus-author"
        ctx = make_ctx(None, tmp=folder, overrides={"repair": {"feasibility": False}})
        ctx.settings.root = h.tmp
        with mock.patch.object(coordinator._Run, "paired_mode", new_callable=mock.PropertyMock, return_value=True):
            run = coordinator._Run(h.problem, ctx)
            run.history_start()
            rows = [e for e in lessons.entries(folder) if e.get("how") == "registry record"]
            self.assertEqual({e["sha256"] for e in rows}, {legacy, older})  # never the open sibling's records
            mine = next(e for e in rows if e["sha256"] == legacy)
            failure = mine["failures"][0]
            self.assertEqual((failure["class"], failure["blocking"]), ("infeasible", True))
            self.assertEqual(failure["input"], run._input(case.path)[0])  # the same identity the trigger counts
            text = lessons.section(folder, "a2")
            self.assertIn("request 7 delivered before its pickup", text)
            self.assertIn("failed by 2 distinct solver(s)", text)
            self.assertNotIn("sibling's own repair check", json.dumps(lessons.load(folder)))
            again = coordinator._Run(h.problem, ctx)  # a restart (a new process per phase) refreshes, never duplicates
            again.history_start()
            self.assertEqual(len([e for e in lessons.entries(folder) if e.get("how") == "registry record"]), 2)


if __name__ == "__main__":
    unittest.main()
