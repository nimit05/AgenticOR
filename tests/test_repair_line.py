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
import shutil
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, feasibility, lessons, llm, registry, wrappers
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.types import (CHECKER_ERROR, CRASH, HOLD, INFEASIBLE, OK, REGRESSION, Candidate, Case, Report,
                        RunResult)
from tests.support import ROOT, Script, make_ctx, registry_as_of, toy_problem
from tests.test_a1a2_samples import GREEDY, GREEDY_V2, a2_reply, formulation_json
from tests.test_coord_flow import Harness, review, tagged
from tests.test_paired import ASTRA, OPUS


class LineHarness(Harness):
    """The coordinator harness plus a mocked a2.repair_feasibility: each call returns the parent's tag + `steps`."""

    def __init__(self, test, overrides=None, steps=("fix",)):
        super().__init__(test, overrides=overrides)
        self.steps = list(steps)
        self.feasibility_calls: list[dict] = []
        patcher = mock.patch.object(a2, "repair_feasibility", side_effect=self.repair_feasibility)
        self.mock_repair_feasibility = patcher.start()
        test.addCleanup(patcher.stop)

    def repair_feasibility(self, problem, f, cand, ctx, report=None, *, failing=(), gate=(), seed="", attempts=(),
                           attribution=None):
        self.count += 1
        step = self.steps.pop(0) if self.steps else "again"
        tag = re.search(r"# TAG:(\S+)", cand.solver).group(1)
        self.order.append(("repair_feasibility", tag, step))
        self.feasibility_calls.append({"failing": [c.name for c in failing], "seed": seed, "parent": cand.id,
                                       "report": [r.case for r in (report.results if report else [])],
                                       "attempts": list(attempts), "attribution": attribution})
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
        empty = registry.view(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)) | {"incumbent": None}
        with mock.patch.object(coordinator._Run, "paired_mode", new_callable=mock.PropertyMock, return_value=True):
            with mock.patch.object(registry, "view", return_value=empty | {"eligible": ["d" * 64]}):
                self.assertIsNone(run.feasibility_trigger())  # a paired track whose pin is still eligible: never
            # plan task 2: CURRENT eligibility decides; the launch record still names the pin after its suspension
            with mock.patch.object(registry, "view", return_value=empty | {"suspended": {"d" * 64: {"why": "x"}}}):
                self.assertEqual(run.feasibility_trigger()["cases"], [name])
            run.pin = {"sha256": "d" * 64, "suspended": True}  # suspended at its qualification (pin.json)
            with mock.patch.object(registry, "view", return_value=empty | {"eligible": ["d" * 64]}):
                self.assertEqual(run.feasibility_trigger()["cases"], [name])
            with mock.patch.object(registry, "view", side_effect=OSError("unreadable")):
                run.pin = {"sha256": "d" * 64}
                self.assertIsNone(run.feasibility_trigger())  # an unreadable registry proves nothing: as recorded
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


def until_m2(tag, c):
    """The regression case fails for every solver but a fixed repair and method m2's builds (bounded method cycling)."""
    return (INFEASIBLE, None) if c.name.startswith("reg-") and "fix" not in tag and not tag.startswith("m2") \
        else (OK, 10.0)


class ProgressTest(unittest.TestCase):
    """Plan task 4: per-input outcomes on the public and tiny cases (a repair that breaks one that passed is never
    kept, however the counts compare), distinct confirmed blockers then remaining failures on the other cases, unknowns
    (checker errors, missing rows, host interruptions) retried and never progress, every attempt recorded, partial
    progress apart from the best complete answer, and the normal C2 path after a successful repair."""

    def line(self, steps, outcome, overrides=None):
        h = LineHarness(self, overrides={"data": {"gate": 0}} | (overrides or {}), steps=steps)
        case = blocking_case(h)
        name, fb = LineFlowTest.designate(self, h, case, ["a" * 64])
        h.outcome = outcome
        return h, name, fb

    def test_a_repair_that_swaps_which_public_case_fails_never_replaces_the_seed(self):
        problem = toy_problem()
        first, second = problem.public[0].name, problem.public[1].name

        def outcome(tag, c):
            if "fix" in tag:
                return OK, 10.0
            if "swap" in tag:  # fixes the regression and the first public case, breaks the second
                return (INFEASIBLE, None) if c.name == second else (OK, 10.0)
            return (INFEASIBLE, None) if c.name == first or c.name.startswith("reg-") else (OK, 10.0)

        h, name, fb = self.line(("swap", "fix"), outcome)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        line = state["feasibility_lines"][0]
        first_try, second_try = line["attempts"]
        self.assertFalse(first_try["kept"])  # by the old counts (1 public failure, 0 < 1 blocking) it was "better"
        self.assertIn(second, first_try["why"])
        self.assertEqual(first_try["broke"], [second])
        self.assertEqual(sorted(first_try["fixed"]), sorted([first, name]))
        self.assertEqual(h.feasibility_calls[1]["parent"], fb.id)  # the seed stays the line's best
        self.assertEqual(line["partial"]["candidate"], first_try["candidate"])  # progress kept apart
        self.assertEqual(sorted(line["partial"]["fixed"]), sorted([first, name]))
        self.assertTrue(second_try["kept"])
        self.assertEqual(line["outcome"], "frozen")
        self.assertEqual(first_try["outcomes"][second], "fail")  # every per-input outcome is kept
        self.assertEqual(second_try["outcomes"], {c: "pass" for c in line["cases"]})

    def test_a_checker_error_after_a_measured_failure_is_retried_and_never_progress(self):
        runs = Counter()

        def outcome(tag, c):
            if c.name.startswith("reg-"):
                runs[(tag, c.name)] += 1
                if "err" in tag:  # the published checker never judges this attempt's answer
                    return CHECKER_ERROR, None
                if "flaky" in tag:  # a checker failure, then a measurement on the retry
                    return (CHECKER_ERROR, None) if runs[(tag, c.name)] == 1 else (OK, 10.0)
                return INFEASIBLE, None
            return OK, 10.0

        h, name, fb = self.line(("err", "flaky"), outcome)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        line = state["feasibility_lines"][0]
        err, flaky = line["attempts"]
        self.assertFalse(err["kept"])  # infeasible -> checker_error is no progress
        self.assertEqual(err["unknown"], [name])
        self.assertEqual(err["outcomes"][name], "unknown")
        self.assertIn("unresolved", err["why"])
        err_tag = next(k[0] for k in runs if "err" in k[0])
        self.assertEqual(runs[(err_tag, name)], 3)  # measured once and retried twice ([repair] retries)
        self.assertEqual(h.feasibility_calls[1]["parent"], fb.id)  # the last measured parent stays
        self.assertTrue(any(e["stage"] == "evaluator" and name in e["why"] for e in state["history"]))
        self.assertEqual(line["infrastructure"][0]["cases"], [name])
        self.assertTrue(flaky["kept"])  # measured on the retry: a real fix
        self.assertEqual(line["outcome"], "frozen")
        self.assertIn("unresolved", h.feasibility_calls[1]["attempts"][0]["why"])  # A2 hears of every attempt

    def test_a_late_exception_after_the_first_feasible_answer_is_a_failed_attempt(self):
        h, name, fb = self.line(("late", "fix"), fails_unless_fixed(lambda n: n.startswith("reg-")))
        fake = engine.evaluate

        def evaluate(source, cases, **kw):
            report = fake(source, cases, **kw)
            if "late" in source:
                for r in report.results:
                    if r.case.startswith("reg-"):
                        r.status, r.objective, r.first_feasible_s = CRASH, None, 1.5
                        r.message, r.exit_code = "Exited with code 1", 1
                        r.log = "FORA_PROGRESS feasible 1.5 9\\nTraceback: IndexError in improve()"
            return report

        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            state = coordinator.baseline_phase(h.problem, h.ctx)
        line = state["feasibility_lines"][0]
        late = line["attempts"][0]
        self.assertFalse(late["kept"])
        self.assertEqual(late["outcomes"][name], "fail")  # a feasible answer it never wrote counts for nothing
        self.assertIn("first validated answer at 1.5 s", " ".join(late["details"]))
        self.assertIn("crash", " ".join(late["details"]))
        shown = h.feasibility_calls[1]["attempts"][0]
        self.assertIn("first validated answer at 1.5 s", " ".join(shown["details"]))
        self.assertEqual(line["outcome"], "frozen")

    def test_an_unresolved_line_survives_a_method_switch_and_a_resume_without_reusing_its_seed(self):
        h, name, fb = self.line(("again", "again"), until_m2,
                                overrides={"repair": {"attempts": 2, "lines": 2}, "budget": {"repairs": 1}})
        state = coordinator.baseline_phase(h.problem, h.ctx)
        lines = state["feasibility_lines"]
        self.assertEqual(lines[0]["outcome"], "unresolved")
        self.assertEqual([a["kept"] for a in lines[0]["attempts"]], [False, False])
        self.assertTrue(all("outcomes" in a and a["why"] for a in lines[0]["attempts"]))  # recorded, not lost
        self.assertIn("build", h.names())  # method development (a switch) followed
        labels = [e["label"] for e in lessons.entries(h.ctx.run_dir, earlier=False)]
        self.assertEqual(labels[:3], ["line1-seed", "line1-1", "line1-2"])
        self.assertTrue(any(lab.startswith("C1-") for lab in labels[3:]))
        resumed = coordinator._Run(h.problem, h.ctx)  # a new process: the record, the history and the seeds stay
        self.assertEqual(len(resumed.st["feasibility_lines"]), len(lines))
        used = {x for e in lines for x in (e["seed"]["sha256"], e.get("best_sha256"))}
        seed = resumed.feasibility_seed({"cases": [name], "why": "test"}, len(lines) + 1)
        self.assertTrue(seed is None or seed["sha256"] not in used)
        self.assertTrue(any(e["why"].startswith("an earlier line") for e in resumed.last_seed_search["excluded"]))

    def test_a_successful_repair_still_needs_the_normal_c2_before_it_is_frozen(self):
        h, name, fb = self.line(("fix",), until_m2, overrides={"repair": {"lines": 1}})
        h.reviews["C2"] = [review("C2", HOLD)]  # inconclusive at C2 without an owner: never frozen
        state = coordinator.baseline_phase(h.problem, h.ctx)
        line = state["feasibility_lines"][0]
        self.assertTrue(line["attempts"][0]["kept"])
        self.assertEqual(line["outcome"], "not verified at C2")
        order = h.names()
        self.assertLess(order.index("repair_feasibility"), order.index("review_baseline"))
        self.assertNotEqual((state.get("incumbent") or {}).get("id"), line["best"])

    def test_a_silent_empty_answer_on_a_known_feasible_case_is_a_failure(self):
        h = LineHarness(self, overrides={"data": {"gate": 0}})
        witness = h.tmp / "w.json"
        witness.write_text(json.dumps({"objective_value": 9, "chosen": [1, 2]}))  # positive demand: decisions exist
        empty = h.tmp / "a.json"
        empty.write_text(json.dumps({"objective_value": 0, "chosen": []}))
        case = Case("reg-x", h.variant("reg-x"), 5, REGRESSION,
                    expected={"feasible": True, "witness": str(witness), "witness_objective": 9.0})
        row = RunResult(case="reg-x", kind=REGRESSION, status=OK, message="feasible", objective=0.0, claimed=0.0,
                        seconds=0.1, limit=5, solution=str(empty), checked=True)
        self.assertEqual(feasibility.classify(row, case, direction="maximize")["class"], feasibility.EMPTY)
        self.assertEqual(feasibility.classify(replace(row, checked=False), case, direction="minimize")["class"],
                         feasibility.EMPTY)  # objective 0 is only the solver's own claim
        # the published checker accepted it and recomputed a better objective: doing nothing is a valid plan
        self.assertIsNone(feasibility.classify(row, case, direction="minimize")["class"])
        nothing = h.tmp / "w0.json"
        nothing.write_text(json.dumps({"objective_value": 0, "chosen": []}))  # nothing to decide: empty is right
        quiet = replace(case, expected={"feasible": True, "witness": str(nothing), "witness_objective": 0.0})
        self.assertIsNone(feasibility.classify(row, quiet, direction="minimize")["class"])


def legacy_text(tag: str) -> str:
    """A tagged solver as the earlier pipeline composed it (fora.wrappers "legacy-generate-cuts-1")."""
    return wrappers.LEGACY_CUT_HOOK + tagged(tag).rstrip() + wrappers.STARTER_DATA_LOADER


def track_run(h: Harness, track: str | None, *, name: str | None = None) -> coordinator._Run:
    """A run of `track` (its author models are the track's) on a fresh folder with the harness run's kit and reviewed
    formulation, over the harness's registry and fake engine."""
    folder = h.tmp / "runs" / "toyknap" / (name or f"t-{track}")
    for item in (coordinator.KIT, coordinator.FORMULATION):
        (folder / item).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(h.ctx.run_dir / item, folder / item)
    ctx = make_ctx(None, tmp=folder, overrides={"data": {"gate": 0}} | ({"run": {"track": track}} if track else {}))
    ctx.settings.root = h.tmp
    ctx.memory = mock.MagicMock()
    run = coordinator._Run(h.problem, ctx)
    run.merge_regressions()
    return run


class SeedTest(unittest.TestCase):
    """Plan task 2: the strongest COMPATIBLE parent seeds the line: the designation (a legacy wrapper recovered by
    fora.wrappers, its exact bytes measured), eligible and failed registry records, this run's candidates; the
    author-family rule inside tracks; every exclusion explained; suspended hashes stay suspended."""

    def setUp(self):
        h = self.h = LineHarness(self, overrides={"data": {"gate": 0}})
        self.settings, self.key = h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)
        self.legacy = legacy_text("legacy")
        self.lsha = registry.sha256(self.legacy.encode())
        registry.import_candidate(self.settings, self.key, self.legacy.encode(), provenance={
            "source": "submission 2 (test)", "authorship": registry._authorship([ASTRA], ["its author calls"])})
        self.case = blocking_case(h)
        registry.add_regressions(self.settings, self.key, [self.case], failed_by="a" * 64, why="earlier run")
        registry.suspend(self.settings, self.key, self.lsha, why="confirmed failure (test)", witnesses=[self.case])
        self.reg = registry.regression_rows(self.settings, self.key)[0]["name"]
        registry.set_fallback(self.settings, self.key, self.lsha, tier="fallback", why="test",
                              unresolved=[f"1 blocking feasibility failure(s): ['{self.reg}']"])
        h.outcome = fails_unless_fixed(lambda n: n.startswith("reg-"))

    def claude_record(self, tag: str = "claude-rec") -> tuple[str, Candidate]:
        """A claude-authored fora record with its editable candidate, composed with the spaced loader of earlier
        releases (its exact bytes differ from its current composition)."""
        cand = Candidate(solver=tagged(tag), origin="A2", method="m1")
        text = engine.compose(cand.solver, None, loader="legacy-2")
        path = self.h.tmp / f"{tag}.json"
        path.write_text(json.dumps(cand.to_dict()))
        registry.save_record(self.settings, self.key, text.encode(), parent={"candidate.json": path}, info={
            "candidate": cand.id, "origin": "A2", "method": "m1",
            "authorship": registry._authorship([OPUS], ["its review binding"])})
        sha = registry.sha256(text.encode())
        registry.add_regressions(self.settings, self.key, [self.case], failed_by=sha, why="earlier run")
        return sha, cand

    def baseline(self) -> None:
        coordinator.baseline_phase(self.h.problem, self.h.ctx)  # a reviewed formulation and a kit to copy
        # plan task 6: a designation never stands beside an eligible incumbent. The harness run's release fails the
        # regression case (fails_unless_fixed), so it is suspended as a confirmed failure before the archive is
        # designated again, as a run that finds the failure would do.
        incumbent = registry.view(self.settings, self.key)["incumbent"]
        if incumbent:
            registry.suspend(self.settings, self.key, incumbent, why="confirmed failure (test)", witnesses=[self.case])
        registry.set_fallback(self.settings, self.key, self.lsha, tier="fallback", why="test (again: the harness "
                              "run's release superseded it)", unresolved=[f"1 blocking feasibility failure(s): ['{self.reg}']"])

    def test_the_legacy_designation_seeds_its_authors_track_and_the_other_track_falls_through(self):
        self.baseline()
        csha, ccand = self.claude_record()
        trigger = {"cases": [self.reg], "why": "test"}
        gpt = track_run(self.h, "gpt-author")
        seed = gpt.feasibility_seed(trigger, 1)
        self.assertEqual(seed["sha256"], self.lsha)  # the designated legacy archive, its exact bytes
        self.assertIn("fallback designation", seed["source"])
        self.assertIn("legacy-generate-cuts-1", seed["source"])
        self.assertTrue(seed["cand"].solver.startswith(wrappers.LEGACY_CUT_HOOK))  # the hook its body calls
        self.assertEqual(gpt.exact[seed["cand"].id], self.legacy)
        self.assertEqual(gpt.exact_sha(seed["cand"]), self.lsha)
        excluded = {e["sha256"]: e["why"] for e in seed["excluded"]}
        self.assertIn("claude", excluded[csha])  # another family's code: never developed in this track
        opus = track_run(self.h, "opus-author")
        seed = opus.feasibility_seed(trigger, 1)
        self.assertEqual((seed["sha256"], seed["cand"].id), (csha, ccand.id))  # falls through to a compatible parent
        self.assertEqual(opus.exact[ccand.id], registry.solver_bytes(self.settings, self.key, csha).decode())
        self.assertIn("gpt", {e["sha256"]: e["why"] for e in seed["excluded"]}[self.lsha])
        self.assertIn(self.lsha, registry.view(self.settings, self.key)["suspended"])  # never un-suspended
        # an unusable designation (unrecoverable bytes) falls through to another compatible parent outside tracks
        plain = track_run(self.h, None, name="plain")
        with mock.patch.object(wrappers, "FORMATS", wrappers.FORMATS[:-1]):  # the legacy format unknown
            seed = plain.feasibility_seed(trigger, 1)
        reasons = {e["sha256"]: e["why"] for e in seed["excluded"]}
        self.assertIn("not recoverable", reasons[self.lsha])
        self.assertNotEqual(seed["sha256"], self.lsha)

    def test_seeds_rank_on_the_line_evidence_alone(self):
        self.baseline()
        run = track_run(self.h, None, name="rank")
        cases = run.line_cases()
        public = run.p.public[0].name
        self.assertIn(self.reg, [c.name for c in cases])

        def report(**status):
            return Report([RunResult(case=c.name, kind=c.kind, status=status.get(c.name, OK), message="x",
                                     objective=10.0 if status.get(c.name, OK) == OK else None, claimed=10.0,
                                     seconds=0.1, limit=5) for c in cases])

        blocked, broken = report(**{self.reg: INFEASIBLE}), report(**{public: INFEASIBLE})
        unmeasured = report(**{self.reg: CHECKER_ERROR})
        self.assertGreater(run.seed_rank(blocked, cases, 1), run.seed_rank(broken, cases, 0))  # public cases first
        self.assertEqual(run.seed_rank(unmeasured, cases, 0), run.seed_rank(blocked, cases, 0))  # unmeasured: no pass
        self.assertGreater(run.seed_rank(report(), cases, 3), run.seed_rank(blocked, cases, 0))
        self.assertGreater(run.seed_rank(blocked, cases, 0), run.seed_rank(blocked, cases, 1))  # then the order
        with mock.patch.object(coordinator.fallbacks, "sort_key", side_effect=AssertionError("not the line's rule")):
            seed = run.feasibility_seed({"cases": [self.reg], "why": "test"}, 1)
        self.assertEqual(seed["ranking"][0]["sha256"], seed["sha256"])
        self.assertIn("blocking", seed["ranking"][0])

    def test_without_a_compatible_parent_each_exclusion_is_explained_and_fresh_construction_follows(self):
        self.baseline()
        opus = track_run(self.h, "opus-author", name="opus-fresh")
        self.assertIsNone(opus.feasibility_seed({"cases": [self.reg], "why": "test"}, 1))
        excluded = {e["sha256"]: e["why"] for e in opus.last_seed_search["excluded"]}
        self.assertIn(self.lsha, excluded)
        self.assertTrue(all(why for why in excluded.values()))

    def test_tracks_take_independent_paths_through_the_baseline(self):
        h = self.h  # no incumbent anywhere: the gpt track repairs its family's archive, the opus track builds afresh
        registry.add_regressions(self.settings, self.key, [self.case], failed_by="b" * 64, why="earlier run")
        states = {}
        for track in ("gpt-author", "opus-author"):
            ctx = make_ctx(None, tmp=h.tmp / "runs" / "toyknap" / f"S/{track}",
                           overrides={"data": {"gate": 0}, "run": {"track": track}})
            ctx.settings.root = h.tmp
            ctx.memory = mock.MagicMock()
            states[track] = coordinator.baseline_phase(h.problem, ctx)
        gpt, opus = states["gpt-author"], states["opus-author"]
        line = gpt["feasibility_lines"][0]
        self.assertEqual((line["seed"]["sha256"], line["outcome"]), (self.lsha, "frozen"))
        self.assertIn("fallback designation", line["seed"]["source"])
        skipped = [e for e in opus["history"] if e["event"] == "feasibility line: no seed"]
        self.assertTrue(skipped and "gpt" in skipped[0]["why"], opus["history"][-5:])  # the exclusion, explained
        self.assertTrue(skipped[0]["why"].startswith("before the first build"))
        for later in opus.get("feasibility_lines") or []:  # later lines start from the track's OWN candidates only
            self.assertNotEqual(later["seed"]["sha256"], self.lsha)
            self.assertIn("this run's", later["seed"]["source"])
        self.assertTrue(any(e["event"] == "start" and e["stage"] == "method" for e in opus["history"]))  # fresh build
        self.assertIn(self.lsha, registry.view(self.settings, self.key)["suspended"])


LIVE_REGISTRY = ROOT.parent / "registry"
LIVE_RUNS = ROOT.parent / "AgenticOR-five" / "runs"
EXAMPLES = {  # plan task 2's four designations no track could use: slug -> (hash, the track of its authors' family)
    "cordeau2006": ("f73c83f44ad5fcc619e18f51bb5fa5d7fd22eb17c23492902e996f984a89a348", "gpt-author"),
    "wang2019_lmts": ("b4987960c8bdee896e40be919b0e3a7ccabd71da1f64b4c9cc7c5d8bcdcdae2b", "gpt-author"),
    "hoffman1993": ("7264e2b0911e84fc58fdf16ebb575b16d8c26487e9009b601503487468378bfb", "gpt-author"),
    "stocksim2026": ("ba44c6eddaac08633d4a763fa255c31a905be992926be3de1ac1348621e1ce89", "opus-author"),
}


@unittest.skipUnless(all((LIVE_REGISTRY / s).is_dir() and (LIVE_RUNS / s).is_dir() for s in EXAMPLES),
                     "the live registry and runs snapshot are not beside this worktree")
class LiveExamplesTest(unittest.TestCase):
    """On a COPY of the four keys (records, eligibility, designation; the large regression folders left out), the
    live runs only read: before, the two lineage-less designations were refused in both tracks and the two legacy
    wrappers were unrecoverable; now each is recovered for its authors' track only, as its exact bytes."""

    def test_each_designation_is_recovered_for_its_compatible_author_only(self):
        import os
        import tempfile

        from fora import config, lineage

        tmp = Path(tempfile.mkdtemp(prefix="fora-examples-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        copy = tmp / "registry"
        for slug in EXAMPLES:
            shutil.copytree(LIVE_REGISTRY / slug, copy / slug, ignore=shutil.ignore_patterns("regression", "exposure*"))
        for path in copy.rglob("*"):
            path.chmod(path.stat().st_mode | 0o200)
        registry_as_of(copy)  # the live keys have their authors since, and Hoffman another designation

        def run_of(track: str, key: dict) -> coordinator._Run:
            ctx = make_ctx(None, tmp=tmp / "runs" / "x" / f"{key['problem']}-{track}", overrides={"run": {"track": track}})
            run = coordinator._Run(toy_problem(), ctx)
            run._key = key  # the live key: only the registry is read
            return run

        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(copy)}):
            settings = config.load()
            keys = {slug: registry.keys(settings, slug)[0] for slug in EXAMPLES}
            views = {slug: registry.view(settings, keys[slug]) for slug in EXAMPLES}
            for slug in ("hoffman1993", "stocksim2026"):  # the plan's evidence: their authors were lost
                sha = EXAMPLES[slug][0]
                self.assertFalse(any(run_of(t, keys[slug]).seed_allowed(sha) for t in ("gpt-author", "opus-author")))
            lineage.backfill(settings, ["hoffman1993", "stocksim2026"], apply=True)
            for slug, (sha, mine) in EXAMPLES.items():
                self.assertEqual(registry.fallback(settings, keys[slug])["sha256"], sha)
                for track in ("gpt-author", "opus-author"):
                    run = run_of(track, keys[slug])
                    allowed, why = run.seed_permission(sha)
                    self.assertEqual(allowed, track == mine, f"{slug} {track}: {why}")
                    if not allowed:
                        continue
                    parent = run.registry_parent(sha)
                    self.assertIsNotNone(parent["cand"], f"{slug}: {parent.get('why')}")
                    measured = parent["exact"] or engine.compose(parent["cand"].solver, parent["cand"].strengthening)
                    self.assertEqual(registry.sha256(measured.encode()), sha)  # its exact bytes are what is measured
                    if slug in ("cordeau2006", "wang2019_lmts"):
                        self.assertEqual(parent["format"], "legacy-generate-cuts-1")
                view = registry.view(settings, keys[slug])
                self.assertEqual((view["suspended"], view["eligible"], view["generation"]),
                                 (views[slug]["suspended"], views[slug]["eligible"], views[slug]["generation"]))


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
        self.assertNotIn("objective 77", prompt)
        for needle in ("Task: feasibility repair", "### reg-x (regression", "a feasible solution is known",
                       "Checker: Infeasible: item 3 twice", "the fallback", "Failure history of this problem",
                       "an earlier method", "violated invariant", "unseen sizes"):
            self.assertIn(needle, prompt)
        self.assertEqual(new.parent, seed.id)
        self.assertEqual(new.origin, "A2")

    def test_the_prompt_carries_runs_constraints_earlier_repairs_and_attribution_but_no_witness(self):
        """Plan task 4: visible input dimensions, constraint ids, checker messages, the time to the first feasible
        answer, the termination, memory, output bytes and the line's earlier repairs; never a witness's decisions or a
        sealed case."""
        problem = toy_problem()
        formulation = a1.parse_formulation(formulation_json(), version=1)
        fake = Script({"a2": [a2_reply(GREEDY)]})
        ctx = make_ctx(fake)
        witness = ctx.run_dir / "w.json"
        witness.write_text(json.dumps({"objective_value": 77, "chosen": [314159, 271828]}))
        case = Case("reg-x", problem.public[-1].path, 5, REGRESSION,
                    expected={"feasible": True, "witness": str(witness), "witness_objective": 77.0})
        report = Report([RunResult(case="reg-x", kind=REGRESSION, status=CRASH, message="Exited with code 1",
                                   objective=None, claimed=None, seconds=4.6, limit=5, peak_mb=812.0,
                                   first_feasible_s=1.5, exit_code=1, output_bytes=None,
                                   log="Traceback: IndexError in improve()"),
                         RunResult(case="stress-secret", kind="stress", status=INFEASIBLE, message="Infeasible: x",
                                   objective=None, claimed=None, seconds=1.0, limit=5)])
        attempts = [{"attempt": 1, "candidate": "abc123", "kept": False, "why": "breaks previously passing case(s) "
                     "['tiny_instance'] while fixing ['reg-x']", "fixed": ["reg-x"], "broke": ["tiny_instance"],
                     "details": ["reg-x [regression]: crash; solver crash (exit code 1) after 4.6/5 s"]}]
        attribution = {"component": "construction", "evidence": "no complete, validated answer within the limit"}
        seed = Candidate(solver=GREEDY_V2, origin="A2", method=formulation.methods[0].name)
        a2.repair_feasibility(problem, formulation, seed, ctx, report, failing=[case], seed="the fallback",
                              attempts=attempts, attribution=attribution)
        prompt = fake.requests[0][1][-1]["content"]
        for needle in ("Structure:", "first validated answer at 1.5 s", "peak 812 MB", "solver crash (exit code 1)",
                       "output none", "Constraint requirements to validate", "R1", "Earlier repairs in this line",
                       "attempt 1 (abc123): not kept: breaks previously passing", "broke tiny_instance",
                       "The construction: no complete, validated answer", "Set the recovery time aside BEFORE",
                       "recompute the objective", "silent sentinel"):
            self.assertIn(needle, prompt)
        self.assertNotIn("314159", prompt)  # a witness is never an answer to copy
        self.assertNotIn("stress-secret", prompt)  # sealed cases never reach an author


if __name__ == "__main__":
    unittest.main()
