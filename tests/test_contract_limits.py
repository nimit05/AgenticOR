"""Decision 4: the generated-solver contract follows the competition's rules on when a solver must stop and answer,
and generated cases have no size cap. Offline (no model; the generator and a helper run in the algorithm
environment).

    starter/.venv/bin/python -m unittest tests.test_contract_limits -v

Official rules (frontieror-challenge.com/docs/main/submission-format, /scoring): the limit is 10 s, 60 s or 5 min
by the problem's time class, whatever the instance's size; a program still running at its limit is stopped and the
instance scores 0 even if it already wrote a solution; give the algorithm a time budget a few seconds under
--time-limit, write the solution file and exit; 4 GB without swap, a 16 MB solution, 256 processes and threads,
1,024 open files.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fora import engine, infra_genrunner, instances, selection
from fora.agents import a1_prompts, a2_programmer as a2, a2_prompts, a2_static as static
from fora.types import OK, TIMEOUT, TRAIN, Report, RunResult
from tests.support import algo_python, make_ctx, toy_problem
from tests.test_a1a2_samples import GREEDY, MIP_SOLVER
from tests.test_a6_adversary import KNOB_GEN


def row(seconds: float, limit: int, status: str = OK) -> RunResult:
    return RunResult(case="c", kind="public", status=status, message="", objective=1.0, claimed=1.0,
                     seconds=seconds, limit=limit)


class DeadlineFormulaTests(unittest.TestCase):
    def test_the_formula_per_time_class(self):
        self.assertEqual([engine.time_budget(L) for L in (10, 60, 300)], [8.0, 53.0, 269.0])
        self.assertEqual(engine.time_budget(2), 1.0)  # the floor: half the limit, never negative
        self.assertGreater(engine.time_budget(0.5), 0.0)
        for limit in (10, 60, 300):  # "a few seconds under": at least 2 s, and it leaves the 5% runtime margin
            margin = limit - engine.time_budget(limit)
            self.assertGreaterEqual(margin, 2.0)
            self.assertLessEqual((engine.time_budget(limit) + engine.EXIT_ALLOWANCE_S) / limit,
                                 1.0 - selection.DEFAULTS["min_margin"])

    def test_the_contract_states_the_same_formula_everywhere(self):
        formula = "max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)"
        self.assertIn(formula, a2_prompts.CONTRACT)
        self.assertIn("_START = time.monotonic()", a2_prompts.CONTRACT)
        self.assertIn("10 s -> 8 s, 60 s -> 53 s, 300 s -> 269 s", a2_prompts.CONTRACT)
        self.assertIn("3a. Anytime, at any size", a2_prompts.CONTRACT)
        self.assertIn("exits with code 0", a2_prompts.CONTRACT)
        self.assertIn("max(0.5 x limit, 0.9 x limit - 1 s)", a1_prompts.SYSTEM)
        self.assertIn('"anytime"', a1_prompts.FORMAT)
        contracts = (Path(__file__).resolve().parent.parent / "CONTRACTS.md").read_text()
        self.assertIn("max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)", contracts)

    def test_static_check_wants_a_start_clock_before_third_party_imports(self):
        self.assertEqual(static.clock_gaps(static.analyse(GREEDY)), [])
        self.assertEqual(static.clock_gaps(static.analyse(MIP_SOLVER)), [])
        old_style = GREEDY.replace("_START = time.monotonic()\n", "").replace(
            "deadline = _START +", "deadline = time.monotonic() +")
        self.assertIn("No module-level start clock", static.contract_gaps(static.analyse(old_style), needs_mip=False)[0])
        late = "import numpy as np\nimport time\n_START = time.monotonic()\n\ndef solve(i, t):\n    return _START\n"
        self.assertIn("after a third-party import", static.clock_gaps(static.analyse(late))[0])
        unused = "import time\n_START = time.monotonic()\n\ndef solve(i, t):\n    return {}\n"
        self.assertIn("never read", static.clock_gaps(static.analyse(unused))[0])

    def test_a_run_that_ends_after_the_contract_deadline_is_a_contract_gap(self):
        self.assertEqual(a2.late_gaps(Report([row(8.9, 10), row(50.0, 60)])), [])
        gaps = a2.late_gaps(Report([row(9.3, 10), row(55.0, 60)]))
        self.assertEqual(len(gaps), 2)
        self.assertIn("past the contract deadline (8 s from process start", gaps[0])
        self.assertEqual(a2.late_gaps(Report([row(10.0, 10, TIMEOUT)])), [])  # a timeout is a failure, not a gap

    def test_the_engine_applies_the_sandbox_open_file_limit_and_times_the_whole_process(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-limits-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        script = tmp / "limits.py"
        script.write_text("import resource\nprint('nofile', resource.getrlimit(resource.RLIMIT_NOFILE)[0])\n")
        run = engine.run_helper(algo_python(), script, [], timeout=30)
        self.assertIn(f"nofile {engine.MAX_OPEN_FILES}", run["output"])
        # a solution written before the limit does not count: a run still going at its limit is a TIMEOUT
        late = ("import time\n_START = time.monotonic()\n\ndef solve(instance, time_limit_s):\n"
                "    time.sleep(time_limit_s + 5)\n    return {'objective_value': 0.0, 'chosen': []}\n")
        problem = toy_problem()
        case = instances.Case("late", problem.public[0].path, 1, "public")
        report = engine.evaluate(engine.compose(late), [case], slug=problem.slug, python=algo_python(),
                                 checker=problem.checker, workers=1)
        self.assertEqual(report.results[0].status, TIMEOUT)


class NoSizeCapTests(unittest.TestCase):
    def test_size_levels_above_one_ask_for_more_than_size_max(self):
        self.assertEqual(infra_genrunner._size_max({"SIZE_MAX": 5000}), 5000.0)  # no 1000 cap
        self.assertEqual(infra_genrunner._knobs({"levels": {"size": 1.5}}, 4.0)["size"], 8.0)
        self.assertEqual(instances._levels({"size": 1.7})["size"], 1.7)
        self.assertEqual(instances._levels({"density": 1.7})["density"], 1.0)  # the other axes stay in [0, 1]
        self.assertFalse(hasattr(infra_genrunner, "MAX_BYTES"))  # no byte cap on a generated instance

    def test_a_case_beyond_size_max_is_generated_and_kept(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-nocap-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        ctx = make_ctx(None, tmp=tmp / "run")
        cases, found = instances.generate(toy_problem(), KNOB_GEN, ctx, kind=TRAIN, out_dir=tmp / "out", seed=11,
                                          knobs=[{"size": 1.5}], prefix="big")
        self.assertEqual(found, [])
        self.assertEqual(len(json.loads(Path(cases[0].path).read_text())["items"]), 480)  # 4 ** 1.5 = 8 x 60
        self.assertTrue(cases[0].expected["feasible"])

    def test_the_generator_prompt_says_size_max_is_no_limit(self):
        prompt = instances._knob_prompt(toy_problem(), "training", "", "", "")
        self.assertIn("it is NOT a limit", prompt)
        self.assertNotIn("48 MB", prompt)
        self.assertIn("NO upper limit", prompt)


if __name__ == "__main__":
    unittest.main()
