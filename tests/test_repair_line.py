"""The feasibility-repair line for problems that keep failing the same blocking cases (reviewer item P1-a).
Owner: five-fx4-repair.

    starter/.venv/bin/python -m unittest tests.test_repair_line -v

The trigger rule (no eligible incumbent; one known-feasible blocking case failed by at least [repair] defeated_by
distinct solver hashes, counted from the registry's failed_by records, the fallback designation and the failure
history), the seed (the registry's fallback designation, or this run's best candidate by the fallback criteria), the
line (A2 feasibility repairs of the best so far, never replaced by a repair that breaks a public case; then C2), the
hand-over from a repeated failure inside develop(), the authorship rule inside tracks, and A2's prompt.
"""

import json
import re
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, lessons, llm, registry
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.types import INFEASIBLE, OK, REGRESSION, Candidate, Case, Report, RunResult
from tests.support import Script, make_ctx, toy_problem
from tests.test_a1a2_samples import GREEDY, GREEDY_V2, a2_reply, formulation_json
from tests.test_coord_flow import Harness, tagged


class LineHarness(Harness):
    """The coordinator harness plus a mocked a2.repair_feasibility: each call returns the parent's tag + `steps`."""

    def __init__(self, test, overrides=None, steps=("fix",)):
        super().__init__(test, overrides=overrides)
        self.steps = list(steps)
        self.feasibility_calls: list[dict] = []
        patcher = mock.patch.object(a2, "repair_feasibility", side_effect=self.repair_feasibility)
        self.mock_repair_feasibility = patcher.start()
        test.addCleanup(patcher.stop)

    def repair_feasibility(self, problem, f, cand, ctx, report=None, *, failing=(), gate=(), seed=""):
        self.count += 1
        step = self.steps.pop(0) if self.steps else "again"
        tag = re.search(r"# TAG:(\S+)", cand.solver).group(1)
        self.order.append(("repair_feasibility", tag, step))
        self.feasibility_calls.append({"failing": [c.name for c in failing], "seed": seed, "parent": cand.id,
                                       "report": [r.case for r in (report.results if report else [])]})
        return replace(cand, solver=tagged(f"{tag}-{step}{self.count}"), parent=cand.id, origin="A2")


def blocking_case(h: Harness, name: str = "block-hard") -> Case:
    return Case(name, h.variant(name), 5, REGRESSION, expected=h.witnessed(name))


def fails_unless_fixed(name_test):
    return lambda tag, c: (INFEASIBLE, None) if name_test(c.name) and "fix" not in tag else (OK, 10.0)


class TriggerTest(unittest.TestCase):
    def setup(self, overrides=None):
        h = LineHarness(self, overrides=(overrides or {}) | {"data": {"gate": 0}})
        coordinator.baseline_phase(h.problem, h.ctx)  # a run with a reviewed formulation and a kit
        # ... whose release published an incumbent: these tests look at a problem with none
        empty = registry.view(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)) | {"incumbent": None}
        patcher = mock.patch.object(registry, "view", return_value=empty)
        patcher.start()
        self.addCleanup(patcher.stop)
        run = coordinator._Run(h.problem, h.ctx)
        case = blocking_case(h, "hard-input")
        return h, run, case

    def registry_failures(self, h: Harness, case: Case, shas: list[str]) -> None:
        key = registry.key_of(h.problem, h.ctx.settings)
        for sha in shas:
            registry.add_regressions(h.ctx.settings, key, [case], failed_by=sha, why="test failure")

    def test_registry_failed_by_of_two_distinct_hashes_triggers(self):
        h, run, case = self.setup()
        self.registry_failures(h, case, ["a" * 64])
        run.kit = replace(run.kit, regression=[])
        run.merge_regressions()
        self.assertIsNone(run.feasibility_trigger())  # one solver failed it: not yet
        self.registry_failures(h, case, ["b" * 64, "a" * 64])  # the same hash again counts once
        trigger = run.feasibility_trigger()
        name = run.kit.regression[0].name
        self.assertEqual(trigger["cases"], [name])
        self.assertEqual(trigger["defeated_by"], {name: 2})
        self.assertEqual(trigger["sources"], ["registry failed_by"])
        with mock.patch.object(registry, "view", return_value={"incumbent": "c" * 64}):
            self.assertIsNone(run.feasibility_trigger())  # an eligible incumbent: never
        run.pin = {"sha256": "d" * 64}
        with mock.patch.object(coordinator._Run, "paired_mode", new_callable=mock.PropertyMock, return_value=True):
            self.assertIsNone(run.feasibility_trigger())  # a paired track with a pinned incumbent: never
        run.pin = {}
        h2, run2, _ = self.setup(overrides={"repair": {"feasibility": False}})
        run2.merge_regressions()
        self.assertIsNone(run2.feasibility_trigger())  # switched off

    def test_the_fallback_designation_and_the_history_count_too(self):
        h, run, case = self.setup()
        self.registry_failures(h, case, ["a" * 64])
        run.kit = replace(run.kit, regression=[])
        run.merge_regressions()
        name = run.kit.regression[0].name
        with mock.patch.object(registry, "fallback", return_value={
                "sha256": "f" * 64, "tier": "fallback", "unresolved": [f"1 blocking feasibility failure(s): ['{name}']"]}):
            trigger = run.feasibility_trigger()
        self.assertEqual(trigger["defeated_by"], {name: 2})
        self.assertIn("fallback designation", trigger["sources"])
        lessons.record(h.ctx.run_dir, {"sha256": "e" * 64, "failures": [
            {"case": "renamed", "blocking": True, "input": run._input(case.path)[0], "class": "infeasible"}]})
        trigger = run.feasibility_trigger()  # another name, the same input: the history's hash counts
        self.assertEqual(trigger["defeated_by"], {name: 2})
        self.assertIn("failure history", trigger["sources"])

    def test_tracks_seed_only_from_their_own_family(self):
        h, run, _case = self.setup()
        with mock.patch.object(coordinator._Run, "track", new_callable=mock.PropertyMock, return_value="t1"):
            for families, allowed in ((["gpt"], True), (["claude"], False), ([], False)):
                found = {"status": "known" if families else "unknown", "families": families}
                with mock.patch.object(registry, "authorship", return_value=found):
                    self.assertEqual(run.seed_allowed("a" * 64), allowed, families)
        self.assertTrue(run.seed_allowed("a" * 64))  # outside tracks any record may seed


class LineFlowTest(unittest.TestCase):
    def designate(self, h: Harness, case: Case, failed_by: list[str]) -> tuple[str, Candidate]:
        """A registry with the blocking case failed by `failed_by` and a designated fallback (editable source)."""
        settings, key = h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)
        cand = Candidate(solver=tagged("fb"), origin="A2", method="m2")
        path = h.tmp / "fb-candidate.json"
        path.write_text(json.dumps(cand.to_dict()))
        data = engine.compose(cand.solver, cand.strengthening).encode()
        sha = registry.sha256(data)
        registry.save_record(settings, key, data, info={"candidate": cand.id, "origin": "A2", "method": "m2"},
                             parent={"candidate.json": path})
        for failed in [*failed_by, sha]:
            registry.add_regressions(settings, key, [case], failed_by=failed, why="earlier run")
        name = registry.regression_rows(settings, key)[0]["name"]
        registry.set_fallback(settings, key, sha, tier="fallback", why="test",
                              unresolved=[f"1 blocking feasibility failure(s): ['{name}']"])
        return name, cand

    def test_across_runs_the_line_is_the_primary_path_seeded_from_the_fallback(self):
        h = LineHarness(self, overrides={"data": {"gate": 0}}, steps=("try", "fix"))
        case = blocking_case(h)
        name, fb = self.designate(h, case, ["a" * 64])
        h.outcome = fails_unless_fixed(lambda n: n.startswith("reg-"))
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        self.assertNotIn("build", h.names())  # no fresh method build: the line came first
        line = state["feasibility_lines"][0]
        self.assertEqual(line["when"], "before the first build")
        self.assertEqual(line["trigger"]["cases"], [name])
        self.assertIn("fallback designation", line["seed"]["source"])
        self.assertEqual(line["seed"]["candidate"], fb.id)
        self.assertEqual([a["kept"] for a in line["attempts"]], [False, True])  # the try fails as the seed did
        self.assertEqual(line["outcome"], "frozen")
        self.assertEqual(h.feasibility_calls[0]["failing"], [name])
        self.assertIn("fallback designation", h.feasibility_calls[0]["seed"])
        self.assertEqual(h.feasibility_calls[1]["parent"], fb.id)  # still the best so far: the try was not kept
        self.assertRegex(h.released_source(), r"# TAG:fb-fix\d")
        self.assertEqual(state["incumbent"]["id"], line["best"])
        # every line step is in the failure history
        labels = [e["label"] for e in lessons.entries(h.ctx.run_dir, earlier=False)]
        self.assertEqual(labels[:3], ["line1-seed", "line1-1", "line1-2"])

    def test_within_a_run_a_repeated_blocking_failure_hands_over_to_the_line(self):
        h = LineHarness(self, overrides={"data": {"gate": 0}, "budget": {"same_failure_limit": 2, "repairs": 3}})
        h.kit = replace(h.kit, regression=[blocking_case(h)])
        h.outcome = fails_unless_fixed(lambda n: n == "block-hard")
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        builds = [o[1] for o in h.order if o[0] == "build"]
        self.assertEqual(builds, ["m1"])  # neither a fresh rebuild of m1 nor m2
        self.assertTrue(any(e["event"] == "feasibility line" and e["stage"] == "method" for e in state["history"]))
        self.assertFalse(any(e["event"] == "back to the reviewed model" for e in state["history"]))
        line = state["feasibility_lines"][0]
        self.assertEqual((line["when"], line["outcome"]), ("after m1", "frozen"))
        self.assertEqual(line["trigger"]["defeated_by"], {"block-hard": 2})
        self.assertEqual(line["trigger"]["sources"], ["failure history"])
        self.assertIn("this run's", line["seed"]["source"])

    def test_an_unresolved_line_keeps_the_best_and_method_development_goes_on(self):
        h = LineHarness(self, overrides={"data": {"gate": 0}, "budget": {"same_failure_limit": 2, "repairs": 3},
                                         "repair": {"attempts": 2, "lines": 1}}, steps=("breaks", "again"))
        h.kit = replace(h.kit, regression=[blocking_case(h)])
        public = h.problem.public[0].name

        def outcome(tag, c):
            if "breaks" in tag and c.name == public:
                return INFEASIBLE, None  # the repair breaks a public case
            if c.name == "block-hard" and not tag.startswith("m2"):
                return INFEASIBLE, None
            return OK, 10.0

        h.outcome = outcome
        state = coordinator.baseline_phase(h.problem, h.ctx)
        line = state["feasibility_lines"][0]
        self.assertEqual(line["outcome"], "unresolved")
        self.assertEqual([a["kept"] for a in line["attempts"]], [False, False])
        self.assertEqual(line["best"], line["seed"]["candidate"])  # a repair breaking a public case never replaces it
        self.assertEqual(len(state["feasibility_lines"]), 1)  # [repair] lines = 1
        self.assertIn("m2", [o[1] for o in h.order if o[0] == "build"])  # method development continued
        self.assertEqual(state["status"], "released")

    def test_no_line_without_repeated_defeats(self):
        h = LineHarness(self, overrides={"data": {"gate": 0}, "repair": {"defeated_by": 9}})
        h.kit = replace(h.kit, regression=[blocking_case(h)])
        h.outcome = fails_unless_fixed(lambda n: n == "block-hard")
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertNotIn("feasibility_lines", state)
        self.assertNotIn("repair_feasibility", h.names())
        self.assertTrue(any(e["event"] == "back to the reviewed model" for e in state["history"]))


class PromptTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def test_feasibility_repair_prompt_and_reply(self):
        problem = toy_problem()
        formulation = a1.parse_formulation(formulation_json(), version=1)
        fake = Script({"a2": [a2_reply(GREEDY)]})
        ctx = make_ctx(fake)
        lessons.record(ctx.run_dir, {"sha256": "a" * 64, "method": "an earlier method", "failures": [
            {"case": "reg-x", "blocking": True, "input": "i1", "class": "infeasible", "bytes": 5000}]})
        witness = ctx.run_dir / "w.json"
        witness.write_text(json.dumps({"objective_value": 77, "chosen": [0]}))
        case = Case("reg-x", problem.public[-1].path, 5, REGRESSION,
                    expected={"feasible": True, "witness": str(witness), "witness_objective": 77.0})
        report = Report([RunResult(case="reg-x", kind=REGRESSION, status=INFEASIBLE, message="Infeasible: item 3 twice",
                                   objective=None, claimed=50.0, seconds=4.2, limit=5)])
        seed = Candidate(solver=GREEDY_V2, origin="A2", method=formulation.methods[0].name)
        new = a2.repair_feasibility(problem, formulation, seed, ctx, report, failing=[case], seed="the fallback")
        role, messages, _model = fake.requests[0]
        self.assertEqual(role, "a2:feasibility")
        prompt = messages[-1]["content"]
        for needle in ("Task: feasibility repair", "### reg-x (regression", "objective 77 is known",
                       "Checker: Infeasible: item 3 twice", "the fallback", "Failure history of this problem",
                       "an earlier method", "ONLY goal"):
            self.assertIn(needle, prompt)
        self.assertEqual(new.parent, seed.id)
        self.assertEqual(new.origin, "A2")


if __name__ == "__main__":
    unittest.main()
