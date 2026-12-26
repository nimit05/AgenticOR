"""fora.engine enforces the sandbox memory limit while a capped program runs (RLIMIT_AS is not enforced on macOS;
22 December 2026: both paired runs were killed when the host ran out of memory during candidate runs).

Plan task 3: the generator, the solver and the checker are monitored SEPARATELY. A missing memory reading is unknown
(None, and `monitored` False when a cap could not be watched), never 0. The checker runs under its own memory limit
(fora/infra_checkrun.py) and reports its own time and memory on every answer; a checker stopped at that limit gives no
verdict (CHECKER_ERROR: a defective test, never the solver's failure). The generator's process and calls report their
own memory, and a generator stopped at its limit is named as such."""
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import engine, instances
from fora.types import CHECKER_ERROR, OK, TRAIN, Case, MEMORY
from tests.support import algo_python, make_ctx, toy_problem

GROW = "import time\nblock = bytearray({mb} * 1024 * 1024)\nblock[::4096] = b'x' * len(block[::4096])\ntime.sleep({sleep})\n"


class MemoryCap(unittest.TestCase):
    def test_helper_directory_does_not_shadow_standard_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "types.py").write_text("raise RuntimeError('shadowed types')")
            script = root / "helper.py"
            script.write_text("from types import GenericAlias\nprint('loaded')")
            result = engine.run_helper(algo_python(), script, [], timeout=10)
            self.assertEqual(result["code"], 0, result["output"])
            self.assertIn("loaded", result["output"])

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fora-memcap-"))
        patch = mock.patch.object(engine, "MEMORY_POLL_S", 0.2)
        patch.start()
        self.addCleanup(patch.stop)

    def run_script(self, mb, sleep, cap, limit=30.0):
        script = self.dir / "grow.py"
        script.write_text(GROW.format(mb=mb, sleep=sleep))
        start = time.monotonic()
        run = engine.run_process([sys.executable, str(script)], cwd=self.dir, env={"PATH": "/usr/bin:/bin"},
                                 limit=limit, log=self.dir / "log.txt", memory_mb=cap)
        return run, time.monotonic() - start

    def test_a_program_past_the_cap_is_killed_at_once(self):
        run, took = self.run_script(mb=300, sleep=20, cap=100)
        self.assertTrue(run["memory_killed"])
        self.assertFalse(run["timed_out"])
        self.assertGreater(run["peak_mb"], 100)
        self.assertLess(took, 10)  # not left to run to its 20 s sleep or the 30 s limit

    def test_a_program_under_the_cap_runs_to_the_end(self):
        run, _ = self.run_script(mb=20, sleep=0.6, cap=500)
        self.assertFalse(run["memory_killed"])
        self.assertEqual(run["code"], 0)
        self.assertGreater(run["peak_mb"], 15)

    def test_no_cap_no_watch(self):
        with mock.patch.object(engine, "_group_memory_mb") as sampled:
            run, _ = self.run_script(mb=5, sleep=0.5, cap=None)
        sampled.assert_not_called()
        self.assertFalse(run["memory_killed"])

    def test_a_solver_past_the_sandbox_limit_is_a_memory_failure(self):
        solver = self.dir / "solve.py"
        solver.write_text(GROW.format(mb=300, sleep=20))
        instance = self.dir / "instance.json"
        instance.write_text("{}")
        case = Case(name="big", path=str(instance), time_limit=30, kind="public")
        with mock.patch.object(engine, "MEMORY_MB", 100):
            result = engine._attempt(solver, case, slug="toy", python=sys.executable, checker=None)
        self.assertEqual(result.status, MEMORY)
        self.assertIn("Out of memory", result.message)


# A checker that grows past any small cap before it judges (then judges like the toy checker).
GREEDY_CHECKER = """import json, sys, time
block = bytearray({mb} * 1024 * 1024)
block[::4096] = b'x' * len(block[::4096])
time.sleep({sleep})
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
json.dump({{"feasible": True, "violations": [], "computed_objective_value": 0}}, open(args["--result_path"], "w"))
"""
SOLVER = """import json, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
json.dump({"objective_value": 0.0, "chosen": []}, open(args["--output"], "w"))
"""


class MissingMonitor(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fora-monitor-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        patch = mock.patch.object(engine, "MEMORY_POLL_S", 0.2)
        patch.start()
        self.addCleanup(patch.stop)

    def run_script(self, mb, sleep, cap):
        script = self.dir / "grow.py"
        script.write_text(GROW.format(mb=mb, sleep=sleep))
        return engine.run_process([sys.executable, str(script)], cwd=self.dir, env={"PATH": "/usr/bin:/bin"},
                                  limit=30.0, log=self.dir / "log.txt", memory_mb=cap)

    def test_a_watched_cap_says_so(self):
        self.assertTrue(self.run_script(mb=5, sleep=0.7, cap=500)["monitored"])
        self.assertIsNone(self.run_script(mb=5, sleep=0.1, cap=None)["monitored"])  # no cap asked: nothing to watch

    def test_a_cap_that_could_not_be_watched_is_reported_not_assumed(self):
        with mock.patch.object(engine, "_group_memory_mb", return_value=None):
            run = self.run_script(mb=20, sleep=0.7, cap=500)
        self.assertFalse(run["monitored"])  # no footprint and no `ps` reading: the cap was not enforced live
        self.assertGreater(run["peak_mb"], 15)  # the process's own reading is still a reading

    def test_no_reading_at_all_is_unknown_never_zero(self):
        with mock.patch.object(engine, "_group_memory_mb", return_value=None), \
                mock.patch.object(engine, "_peak_mb", return_value=0.0):
            run = self.run_script(mb=5, sleep=0.5, cap=500)
            self.assertIsNone(run["peak_mb"])
            solver = self.dir / "solve.py"
            solver.write_text(SOLVER)
            problem = toy_problem()
            result = engine._attempt(solver, problem.public[0], slug="toyknap", python=sys.executable,
                                     checker=problem.checker)
        self.assertEqual(result.status, OK)
        self.assertIsNone(result.peak_mb)  # the solver's memory is unknown, not 0 MB
        self.assertIsNotNone(result.checker_seconds)  # the checker's own readings are separate


class CheckerMonitor(unittest.TestCase):
    def test_monitor_startup_failure_is_not_solver_infeasibility(self):
        wrapper = self.dir / "wrapper.py"
        wrapper.write_text("raise ImportError('monitor failed')")
        with mock.patch.object(engine, "CHECK_RUNNER", wrapper):
            result = engine.check_measured(algo_python(), self.problem.checker, self.problem.public[0].path, self.answer)
        self.assertEqual(result["status"], CHECKER_ERROR)
        self.assertIn("monitor failed", result["message"])

    def test_monitor_does_not_import_its_sibling_types(self):
        wrapper = self.dir / "wrapper.py"
        shutil.copy2(engine.CHECK_RUNNER, wrapper)
        (self.dir / "types.py").write_text("raise ImportError('wrong types')")
        with mock.patch.object(engine, "CHECK_RUNNER", wrapper):
            result = engine.check_measured(algo_python(), self.problem.checker, self.problem.public[0].path, self.answer)
        self.assertEqual(result["status"], OK, result["message"])

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fora-checkcap-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.problem = toy_problem()
        self.answer = self.dir / "answer.json"
        self.answer.write_text(json.dumps({"objective_value": 0.0, "chosen": []}))

    def test_the_checker_reports_its_own_time_and_memory(self):
        found = engine.check_measured(algo_python(), self.problem.checker, self.problem.public[0].path, self.answer)
        self.assertEqual((found["status"], found["objective"]), (OK, 0.0))
        self.assertGreater(found["peak_mb"], 1)
        self.assertGreater(found["seconds"], 0)
        solver = self.dir / "solve.py"
        solver.write_text(SOLVER)
        result = engine._attempt(solver, self.problem.public[0], slug="toyknap", python=algo_python(),
                                 checker=self.problem.checker)
        self.assertEqual(result.status, OK)
        self.assertIsNotNone(result.checker_mb)
        self.assertIsNotNone(result.peak_mb)  # the solver's own reading, apart from the checker's

    def test_a_checker_past_its_limit_is_a_defective_test_not_a_solver_failure(self):
        greedy = self.dir / "greedy.py"
        greedy.write_text(GREEDY_CHECKER.format(mb=300, sleep=20))
        start = time.monotonic()
        with mock.patch.object(engine, "CHECKER_MEMORY_MB", 100):
            found = engine.check_measured(algo_python(), str(greedy), self.problem.public[0].path, self.answer)
            self.assertLess(time.monotonic() - start, 10)  # stopped at once, not left to its 20 s
            self.assertEqual(found["status"], CHECKER_ERROR)
            self.assertIn("memory limit", found["message"])
            self.assertGreater(found["peak_mb"], 100)
            solver = self.dir / "solve.py"
            solver.write_text(SOLVER)
            result = engine._attempt(solver, Case("big", self.problem.public[0].path, 30, "public"), slug="toyknap",
                                     python=algo_python(), checker=str(greedy))
        self.assertEqual(result.status, CHECKER_ERROR)
        self.assertFalse(result.measured)  # missing evidence, never the solver's failure
        self.assertGreater(result.checker_mb, 100)
        self.assertLess(result.peak_mb, 100)  # the solver's memory is its own

    def test_a_witness_check_is_bounded_by_the_allowance(self):
        greedy = self.dir / "greedy.py"
        greedy.write_text(GREEDY_CHECKER.format(mb=300, sleep=20))
        with mock.patch.object(engine, "MEMORY_POLL_S", 0.2):
            found = instances.timed_check(algo_python(), str(greedy), self.problem.public[0].path, self.answer,
                                          timeout=30, memory_mb=100)
        self.assertEqual(found["status"], CHECKER_ERROR)
        self.assertTrue(found["memory_killed"])
        self.assertLess(found["seconds"], 10)


class GeneratorMonitor(unittest.TestCase):
    def test_the_generator_reports_its_memory_and_is_stopped_at_its_limit(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-genmem-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        problem = toy_problem()
        ctx = make_ctx(None, tmp=tmp / "run")
        small = ("def generate(seed, knobs):\n"
                 "    items = [{'id': i, 'weight': 5, 'value': 7} for i in range(8)]\n"
                 "    return {'instance': {'capacity': 20, 'items': items},\n"
                 "            'witness': {'objective_value': 7.0, 'chosen': [0]}}\n")
        cases, found = instances.generate(problem, small, ctx, kind=TRAIN, out_dir=tmp / "ok", seed=1,
                                          knobs=[{"size": 0.0}])
        record = instances.records(tmp / "ok")[cases[0].name]
        self.assertGreater(record["generator_mb"], 1)  # the generator's own memory, per call
        self.assertGreater(record["checker_mb"], 1)  # and the checker's, apart
        greedy = small.replace("    items = ", "    block = [0] * 60_000_000\n"
                                              "    for i in range(40_000_000):\n"
                                              "        block[i] = i\n"
                                              "    items = ")
        with mock.patch.object(engine, "MEMORY_POLL_S", 0.2), mock.patch.object(engine, "MEMORY_MB", 200):
            cases, found = instances.generate(problem, greedy, ctx, kind=TRAIN, out_dir=tmp / "big", seed=1,
                                              knobs=[{"size": 0.0}])
        self.assertEqual(cases, [])
        self.assertTrue(any("stopped at the 200 MB memory limit" in p for p in found))
        dropped = instances.rejections(tmp / "big")
        self.assertIn("stopped at the 200 MB memory limit", next(iter(dropped.values()))["reason"])


if __name__ == "__main__":
    unittest.main()
