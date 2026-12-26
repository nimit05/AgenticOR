"""A published checker that cannot judge an answer (it timed out, crashed or is unavailable) is MISSING EVIDENCE, never
the solver's failure: a required case whose solver exited 0 with an output but whose checker failed is "unmeasured"
(hold or retry) in every recheck and replay, and no rollback recheck, pin qualification, post-release check or
registry replay suspends the hash on it. A genuine checker rejection (an infeasible verdict) still fails and suspends.
Offline: no model, no Docker; the toy checker and the algorithm interpreter run for real (the checker failure is
simulated at its subprocess call).

    starter/.venv/bin/python -B -m unittest tests.test_checker_error_hold -v
"""

import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, paired, registry, release, selection
from fora.types import CHECKER_ERROR, INFEASIBLE, OK, PUBLIC, REGRESSION, Case, Kit, RunResult
from tests.support import algo_python, toy_problem
from tests.test_coord_flow import Harness
from tests.test_registry_evidence import knap
from tests.test_registry_submission import complete, settings_at
from tests.test_select_units import GREEDY
from tests.test_trust_writes import foreign_record


@contextmanager
def checker(verdict: str, *instances):
    """The published checker on the given instances (by content) times out ("timeout") or rejects the answer with an
    infeasible verdict ("reject"); on every other instance it runs for real."""
    targets = {Path(p).read_bytes() for p in instances}
    real = subprocess.run

    def run(command, *args, **kw):
        given = Path(kw.get("cwd") or ".") / "in" / "instance.json"
        if "--instance_path" in list(command) and given.is_file() and given.read_bytes() in targets:
            if verdict == "timeout":
                raise subprocess.TimeoutExpired(command, kw.get("timeout"))
            out = Path(kw["cwd"]) / "out" / "result.json"
            out.write_text(json.dumps({"feasible": False, "violations": ["simulated rejection"],
                                       "computed_objective_value": 0}))
            return subprocess.CompletedProcess(command, 0, "", "")
        return real(command, *args, **kw)

    with mock.patch.object(engine.subprocess, "run", side_effect=run):
        yield


class Store:
    """A registry with GREEDY (feasible on every toy case) as the incumbent and one sealed regression case with a
    checker-accepted feasible solution (a required case)."""

    def __init__(self, test: unittest.TestCase):
        self.root = Path(tempfile.mkdtemp(prefix="fora-chk-"))
        test.addCleanup(shutil.rmtree, self.root, True)
        self.settings, self.problem = settings_at(self.root), toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.text = engine.compose(GREEDY)
        self.sha = complete(self.settings, self.problem, self.text, self.root)
        folder = self.root / "witness"
        folder.mkdir()
        (folder / "nine.json").write_text(json.dumps(knap(9, [5, 5, 4], [7, 8, 3])))
        (folder / "nine.sol.json").write_text(json.dumps({"objective_value": 11.0, "chosen": [1, 2]}))
        registry.add_regressions(self.settings, self.key, [Case(
            "block-nine", str(folder / "nine.json"), 5, REGRESSION,
            expected={"feasible": True, "witness": str(folder / "nine.sol.json"), "witness_objective": 11.0})],
            why="an earlier hash failed it")
        self.case = registry.regression_cases(self.settings, self.key)[0]
        self.public = self.problem.public[0]

    def view(self) -> dict:
        return registry.view(self.settings, self.key)


class ClassificationTests(unittest.TestCase):
    def test_a_checker_that_cannot_judge_is_a_checker_error_and_not_a_measurement(self):
        row = RunResult(case="c", kind=PUBLIC, status=CHECKER_ERROR, message="The checker did not finish within 120 s.",
                        objective=None, claimed=10.0, seconds=1.0, limit=10, exit_code=0, checked=True)
        self.assertFalse(row.measured)  # the source every consumer reads (release, failures, selection, fallback)
        self.assertFalse(selection.measured(row))
        self.assertEqual(selection.cause(row)[0], selection.INFRASTRUCTURE)
        problem, python = toy_problem(), algo_python()
        root = Path(tempfile.mkdtemp(prefix="fora-chk-"))
        self.addCleanup(shutil.rmtree, root, True)
        answer = root / "answer.json"
        answer.write_text(json.dumps({"objective_value": 0.0, "chosen": []}))
        instance = problem.public[0].path
        # the checker is unavailable (its file is gone): no verdict
        self.assertEqual(engine.check(python, str(root / "gone.py"), instance, answer)[0], CHECKER_ERROR)
        # the checker was killed by a signal: no verdict
        killed = root / "killed.py"
        killed.write_text("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
        self.assertEqual(engine.check(python, str(killed), instance, answer)[0], CHECKER_ERROR)
        # the checker timed out: no verdict
        with checker("timeout", instance):
            self.assertEqual(engine.check(python, problem.checker, instance, answer)[0], CHECKER_ERROR)
        # the official reading stays: a checker that exits non-zero rejects the answer
        raising = root / "raising.py"
        raising.write_text("raise KeyError('chosen')\n")
        self.assertEqual(engine.check(python, str(raising), instance, answer)[0], INFEASIBLE)
        self.assertEqual(engine.check(python, problem.checker, instance, answer)[0], OK)


class RecheckTests(unittest.TestCase):
    def test_pin_records_the_actual_registry_decision_for_a_protected_champion(self):
        s = Store(self)
        registry.protect(s.settings, s.key, s.sha, why="champion")
        for label, case, suspended in (("regression", s.case, False), ("public", s.public, True)):
            with checker("reject", case.path):
                pin = paired.pin_incumbent(s.settings, s.problem, s.root / "runs" / "toyknap" / label,
                                           python=algo_python(), log=lambda m: None)
            self.assertFalse(pin["qualified"])
            self.assertEqual(pin["suspended"], suspended)
            self.assertEqual(pin["suspended"], s.sha in s.view()["suspended"])
            self.assertEqual(pin["token"], s.view()["token"])

    def test_a_checker_timeout_on_required_cases_is_unmeasured_never_failed(self):
        s = Store(self)
        with checker("timeout", s.case.path, s.public.path):
            check = release.recheck(s.settings, "toyknap", s.problem, algo_python(), s.text)
            replayed = release.replay(s.settings, "toyknap", s.problem, algo_python(), s.text,
                                      [*s.problem.public, s.case])
        for result in (check, replayed):
            self.assertFalse(result["ok"])
            self.assertEqual(result["failed"], [])
            self.assertEqual(sorted(result["unmeasured"]), sorted([s.case.name, s.public.name]))
            detail = result["details"][s.case.name]
            self.assertEqual((detail["solver"]["outcome"], detail["solver"]["exit_code"], detail["checker"]["outcome"]),
                             ("exited", 0, "error"))
            self.assertFalse(detail["measured"])
        self.assertFalse(next(r for r in replayed["rows"] if r["case"] == s.case.name)["measured"])
        # a genuine rejection of the same answer still fails
        with checker("reject", s.case.path):
            check = release.recheck(s.settings, "toyknap", s.problem, algo_python(), s.text)
        self.assertEqual((check["ok"], check["failed"], check["unmeasured"]), (False, [s.case.name], []))

    def test_the_pin_qualification_holds_on_a_checker_timeout_and_suspends_on_a_rejection(self):
        s = Store(self)
        with checker("timeout", s.case.path):
            pin = paired.pin_incumbent(s.settings, s.problem, s.root / "runs" / "toyknap" / "r1", python=algo_python(),
                                       log=lambda m: None)
        self.assertFalse(pin["qualified"])
        self.assertFalse(pin.get("suspended"))
        self.assertEqual((pin["qualification"]["failed"], pin["qualification"]["unmeasured"]), ([], [s.case.name]))
        self.assertNotIn(s.sha, s.view()["suspended"])
        self.assertEqual(s.view()["incumbent"], s.sha)
        self.assertEqual(registry.failures(s.settings, s.key, s.sha), [])
        with checker("reject", s.case.path):
            pin = paired.pin_incumbent(s.settings, s.problem, s.root / "runs" / "toyknap" / "r2", python=algo_python(),
                                       log=lambda m: None)
        self.assertTrue(pin["suspended"])
        self.assertIn(s.sha, s.view()["suspended"])

    def test_a_post_release_check_and_a_registry_replay_never_suspend_on_a_checker_timeout(self):
        s = Store(self)
        release.publish(s.settings, "toyknap", s.text, info={"candidate": "c1", "run": "toyknap/r1"})
        with checker("timeout", s.public.path):
            post = release.post_check(s.settings, "toyknap", s.problem, algo_python())
        self.assertTrue(post["inconclusive"])  # the coordinator and the CLI suspend only a conclusive failure
        self.assertNotIn("failed", post)
        with checker("timeout", s.case.path, s.public.path):
            result = registry.replay_hash(s.settings, s.problem, s.sha, python=algo_python(), suspend_on_failure=True,
                                          public=True, log=lambda m: None)
        self.assertEqual(result["failed"], [])
        self.assertNotIn(s.sha, s.view()["suspended"])
        self.assertEqual(registry.failures(s.settings, s.key, s.sha), [])
        with checker("reject", s.case.path):
            result = registry.replay_hash(s.settings, s.problem, s.sha, python=algo_python(), suspend_on_failure=True,
                                          log=lambda m: None)
        self.assertEqual(result["failed"], [s.case.name])
        self.assertIn(s.sha, s.view()["suspended"])


class RollbackTests(unittest.TestCase):
    """The coordinator's automatic rollback (_Run.fallback) rechecks the most recent eligible version: a checker error
    on a public case holds it (no rollback, no suspension); a rejection suspends it."""

    def setUp(self):
        self.h = Harness(self)
        self.settings = self.h.ctx.settings
        self.key = registry.key_of(self.h.problem, self.settings)
        self.earlier = foreign_record(self.settings, self.key, "earlier")
        registry.add_eligible(self.settings, self.key, self.earlier, why="an earlier verified version")
        self.run = coordinator._Run(self.h.problem, self.h.ctx)
        self.run.kit = Kit(invariants=[], verifier="", tiny=[], stress=[])

    def test_a_checker_error_in_the_rollback_recheck_never_suspends(self):
        self.h.outcome = lambda tag, c: (CHECKER_ERROR, None) if c.kind == PUBLIC else (OK, 10.0)
        self.assertIsNone(self.run.fallback("the published version was suspended"))
        view = registry.view(self.settings, self.key)
        self.assertNotIn(self.earlier, view["suspended"])
        self.assertIn(self.earlier, view["eligible"])
        self.assertFalse(self.run.st.get("suspended"))
        self.h.outcome = lambda tag, c: (INFEASIBLE, None) if c.kind == PUBLIC else (OK, 10.0)
        self.assertIsNone(self.run.fallback("the published version was suspended"))
        self.assertIn(self.earlier, registry.view(self.settings, self.key)["suspended"])


if __name__ == "__main__":
    unittest.main()
