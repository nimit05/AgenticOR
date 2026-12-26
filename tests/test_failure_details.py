"""Failure details (issues 04, 19 and 20 of the issue register, framework side; issue 21 at the pin): the engine
records the solver's termination apart from the published checker's outcome, the exact output (kept path, SHA-256,
byte size against the 16 MiB limit) and the solver-reported time to its first validated answer; the details reach
A1 and A2 in compact form; the A2 contract asks for a validated answer kept through every improvement; the
diagnostic replay writes only to its output folder. (The pin's failed cases: tests/test_failure_pin.py.)
Offline: no model, no Docker; the toy checker and the algorithm interpreter run for real.

    starter/.venv/bin/python -m unittest tests.test_failure_details -v
"""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fora import engine, failures, registry
from fora.agents import a1_prompts, a2_prompts
from fora.types import (CRASH, INFEASIBLE, NO_OUTPUT, OK, PUBLIC, REGRESSION, STRESS, TIMEOUT, TOO_LARGE, VALIDATION,
                        Candidate, Case, Finding, Report, Review, RunResult)
from tests.support import ROOT, algo_python, toy_problem
from tests.test_coord_flow import formulation
from tests.test_registry_evidence import TRAP, knap
from tests.test_registry_submission import complete, settings_at
from tests.test_select_units import GREEDY

BIG = ("def solve(instance, time_limit_s):\n"
       f"    return {{'objective_value': 0.0, 'chosen': [], 'pad': 'x' * {engine.MAX_SOLUTION_BYTES + 10}}}\n")
CRASHER = "def solve(instance, time_limit_s):\n    raise RuntimeError('construction failed: no route')\n"
SILENT = "def solve(instance, time_limit_s):\n    import os\n    os._exit(0)\n"
SLEEPER = "def solve(instance, time_limit_s):\n    import time\n    time.sleep(30)\n    return {}\n"
PROGRESS = GREEDY.replace("    items = sorted(", "    print('FORA_PROGRESS feasible 0.25 10', flush=True)\n    items = sorted(")


def run(source: str, case: Case, keep: Path):
    report = engine.evaluate(engine.compose(source), [case], slug="toyknap", python=algo_python(),
                             checker=toy_problem().checker, keep=keep)
    return report.results[0]


class EngineCaptureTests(unittest.TestCase):
    """The termination status, the exact output and the checker's outcome of every run, recorded apart."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-fail-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.case = toy_problem().public[0]

    def test_a_too_large_answer_is_a_measured_failure_with_its_size_and_digest(self):
        r = run(BIG, self.case, self.tmp / "keep")
        self.assertEqual(r.status, TOO_LARGE)
        self.assertIn("16 MiB", r.message)
        self.assertGreater(r.output_bytes, engine.MAX_SOLUTION_BYTES)
        kept = Path(r.solution)
        self.assertTrue(kept.is_file() and str(kept).startswith(str(self.tmp)))  # the exact output stays in the run
        self.assertEqual(r.output_sha256, hashlib.sha256(kept.read_bytes()).hexdigest())
        self.assertEqual((r.exit_code, r.signal), (0, None))
        d = failures.detail(r, self.case)
        self.assertEqual((d["solver"]["outcome"], d["checker"]["outcome"]), ("exited", "not_run"))
        self.assertTrue(d["output"]["over_limit"])
        self.assertEqual(d["output"]["limit_bytes"], engine.MAX_SOLUTION_BYTES)
        self.assertIn("OVER the 16.0 MiB limit", failures.compact(d))

    def test_the_solver_outcome_is_recorded_apart_from_the_checker_outcome(self):
        crash = run(CRASHER, self.case, self.tmp / "crash")
        self.assertEqual((crash.status, crash.exit_code, crash.output_bytes), (CRASH, 1, None))
        d = failures.detail(crash, self.case)
        self.assertEqual((d["solver"]["outcome"], d["solver"]["exit_code"], d["checker"]["outcome"]), ("crash", 1, "not_run"))
        self.assertIn("no route", d["log_tail"])
        silent = run(SILENT, self.case, self.tmp / "silent")
        self.assertEqual((silent.status, silent.exit_code, silent.output_bytes), (NO_OUTPUT, 0, None))
        self.assertIs(failures.detail(silent)["output"]["written"], False)
        slow = run(SLEEPER, Case("slow", self.case.path, 1, PUBLIC), self.tmp / "slow")
        self.assertEqual(slow.status, TIMEOUT)
        self.assertEqual((slow.exit_code, slow.signal), (None, 9))  # killed at the limit
        self.assertEqual(failures.detail(slow)["solver"]["outcome"], "timeout")
        tmp = self.tmp / "w"
        tmp.mkdir()
        (tmp / "seven.json").write_text(json.dumps(knap(7, [3, 4, 5], [5, 6, 9])))
        wrong = run(TRAP, Case("seven", str(tmp / "seven.json"), 5, REGRESSION), self.tmp / "wrong")
        self.assertEqual((wrong.status, wrong.exit_code), (INFEASIBLE, 0))
        d = failures.detail(wrong)
        self.assertEqual((d["solver"]["outcome"], d["checker"]["outcome"]), ("exited", "infeasible"))
        self.assertEqual(d["checker"]["first_line"], "Infeasible: weight 12 exceeds capacity 7")
        self.assertEqual(d["output"]["sha256"], hashlib.sha256(Path(wrong.solution).read_bytes()).hexdigest())

    def test_time_to_the_first_validated_answer_comes_from_the_solver_progress_line(self):
        r = run(PROGRESS, self.case, self.tmp / "progress")
        self.assertEqual(r.status, OK)
        self.assertEqual(r.first_feasible_s, 0.25)
        self.assertIsNone(run(GREEDY, self.case, self.tmp / "quiet").first_feasible_s)


class RoutingTests(unittest.TestCase):
    """The failure details reach A2 (implementation) and A1 (formulation) repair prompts in compact form."""

    def rows(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-route-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "reg-1.json"
        out.write_text(json.dumps({"objective_value": 3.0, "chosen": [0, 1, 2]}))
        return [
            RunResult("tiny_instance", PUBLIC, OK, "feasible", 90.0, 90.0, 0.1, 5, exit_code=0, output_bytes=40),
            RunResult("reg-1", REGRESSION, INFEASIBLE, "Infeasible: weight 12 exceeds capacity 7; item 3 twice",
                      None, 3.0, 50.5, 60, solution=str(out), peak_mb=812.0, exit_code=0,
                      output_bytes=out.stat().st_size, output_sha256="ab" * 32, first_feasible_s=4.5),
            RunResult("reg-2", REGRESSION, CRASH, "Exited with code 1: IndexError: list index out of range",
                      None, None, 2.0, 60, exit_code=1),
            RunResult("secret-validation", VALIDATION, TIMEOUT, "Time limit exceeded (60 s)", None, None, 60.0, 60),
            RunResult("secret-stress", STRESS, CRASH, "Killed by signal 9", None, None, 1.0, 60, signal=9),
        ]

    def test_a2_repair_prompt_carries_the_compact_failure_details(self):
        report = Report(self.rows())
        review = Review("C2", "REVISE", "c1", findings=[Finding(observation="reg-1 [regression]: rejected", owner="A2",
                                                                 requirement="R3")])
        problem, form = toy_problem(), formulation()
        cand = Candidate(solver=GREEDY, origin="A2", method=form.methods[0].name)
        text = a2_prompts.repair_messages(problem, form, form.methods[0], cand, review, report, [])[1]["content"]
        self.assertIn("Failure details (solver outcome and checker outcome apart)", text)
        self.assertIn("reg-1 [regression]: infeasible; solver exited (exit code 0) after 50.5/60 s; peak 812 MB; "
                      "first validated answer at 4.5 s", text)
        self.assertIn("checker infeasible: Infeasible: weight 12 exceeds capacity 7", text)
        self.assertIn("requirements R3", text)
        self.assertIn("reg-2 [regression]: crash; solver crash (exit code 1)", text)
        self.assertIn("checker not_run (the solver crashed)", text)
        self.assertNotIn("secret", text)  # hidden suites never reach an author
        self.assertIn("4b. Keep a validated answer", text)

    def test_a2_fix_and_gate_messages_carry_the_compact_details(self):
        rows = self.rows()
        self.assertIn("details: reg-2 [regression]: crash; solver crash (exit code 1)", a2_prompts.failure_message(rows[2]))
        case = Case("reg-1", rows[1].solution, 60, REGRESSION, expected={"feasible": True, "witness_objective": 2.0})
        text = a2_prompts.gate_message(rows[0], [(case, rows[1], {"class": INFEASIBLE})], [])
        self.assertIn("details: reg-1 [regression]: infeasible; solver exited (exit code 0)", text)
        self.assertIn("a feasible solution is known", text)
        self.assertNotIn("objective 2", text)

    def test_a1_revision_prompt_carries_the_failing_runs_of_the_review(self):
        rows = [{"case": r.case, "kind": r.kind, "status": r.status, "message": r.message, "seconds": r.seconds,
                 "limit": r.limit, "peak_mb": r.peak_mb, "solution": r.solution, "objective": r.objective}
                for r in self.rows()]
        findings = [Finding(observation="reg-2 [regression]: crashed on the capacity block", owner="A1",
                            requirement="R2")]
        review = Review("C2", "REVISE", "c1", findings=findings, evidence={"cases": rows, "disclosed": []})
        text = a1_prompts.revision_messages(toy_problem(), formulation(), review, findings, "")[1]["content"]
        self.assertIn("Failing runs (solver outcome and published checker outcome apart", text)
        self.assertIn("reg-1 [regression]: infeasible; solver exited (exit code 0) after 50.5/60 s", text)
        self.assertIn("checker infeasible: Infeasible: weight 12 exceeds capacity 7", text)
        self.assertIn("reg-2 [regression]: crash; solver crash (exit code 1)", text)
        self.assertIn("requirements R2", text)
        self.assertNotIn("secret", text)
        none = Review("C0", "REVISE", "v1", findings=findings, evidence={})
        self.assertNotIn("Failing runs", a1_prompts.revision_messages(toy_problem(), formulation(), none, findings,
                                                                      "")[1]["content"])


class ContractTests(unittest.TestCase):
    def test_the_a2_contract_keeps_a_validated_answer_and_never_returns_an_unchecked_attempt(self):
        text = a2_prompts.CONTRACT
        for needle in ("4b. Keep a validated answer", "Construct a COMPLETE answer first",
                       "Keep the last validated answer through every improvement step",
                       "Never return an unchecked final construction attempt", "Reserve time for recovery",
                       "no fixed cap", "FORA_PROGRESS feasible"):
            self.assertIn(needle, text)
        contracts = (ROOT / "CONTRACTS.md").read_text()
        self.assertIn("Never return an unchecked final construction attempt", contracts)
        self.assertIn(f"{engine.MAX_SOLUTION_BYTES:,} bytes", contracts)  # the output limit's constant, documented
        self.assertEqual(engine.MAX_SOLUTION_BYTES, failures.LIMIT_BYTES)


class ReplayDiagnosticTests(unittest.TestCase):
    def test_the_replay_diagnostic_writes_details_to_its_folder_and_never_to_the_registry(self):
        root = Path(tempfile.mkdtemp(prefix="fora-replay-"))
        self.addCleanup(shutil.rmtree, root, True)
        settings, problem = settings_at(root), toy_problem()
        sha = complete(settings, problem, engine.compose(TRAP), root)
        key = registry.key_of(problem, settings)
        w = root / "witness"
        w.mkdir()
        (w / "seven.json").write_text(json.dumps(knap(7, [3, 4, 5], [5, 6, 9])))
        (w / "seven.sol.json").write_text(json.dumps({"objective_value": 11.0, "chosen": [0, 1]}))
        case = Case("block-seven", str(w / "seven.json"), 5, REGRESSION,
                    expected={"feasible": True, "witness": str(w / "seven.sol.json"), "witness_objective": 11.0})
        registry.suspend(settings, key, sha, why="confirmed", witnesses=[case])
        self.assertEqual(failures.default_hashes(settings, key), [sha])
        before = {str(p): (p.stat().st_mtime_ns, p.stat().st_size)
                  for p in registry.location(settings).rglob("*") if p.is_file()}
        out = root / "diagnostic"
        summary = failures.replay(settings, problem, [sha], out, python=algo_python(), log=lambda m: None)
        after = {str(p): (p.stat().st_mtime_ns, p.stat().st_size)
                 for p in registry.location(settings).rglob("*") if p.is_file()}
        self.assertEqual(before, after)  # read-only on the registry
        found = summary["hashes"][sha]
        self.assertEqual(len(found["failed"]), 1)
        row = next(r for r in found["rows"] if r["failed"])
        self.assertEqual((row["status"], row["solver"], row["checker"]), (INFEASIBLE, "exited", "infeasible"))
        self.assertGreater(row["output_bytes"], 0)
        details = json.loads((out / sha[:12] / "details.json").read_text())
        self.assertTrue(Path(details[row["case"]]["output"]["path"]).is_file())
        self.assertTrue((out / "summary.json").is_file() and (out / sha[:12] / "report.json").is_file())
        with self.assertRaises(ValueError):  # never into the registry folder
            failures.replay(settings, problem, [sha], registry.location(settings) / "x", python=algo_python())


if __name__ == "__main__":
    unittest.main()
