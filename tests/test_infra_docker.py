"""fora.docker_gate: status conversion and availability (offline), plus one real replay of the toy fixture
in the official image (skipped when Docker or the images are missing; slow under amd64 emulation)."""

import json
import tempfile
import unittest
from pathlib import Path

from fora import docker_gate, engine
from fora.types import CRASH, INFEASIBLE, INVALID_JSON, MEMORY, OK, TIMEOUT, Case
from frontieror.testing import InstanceResult
from tests.support import ROOT, toy_problem

GREEDY = '''
def solve(instance, time_limit_s):
    chosen, load = [], 0
    for item in sorted(instance["items"], key=lambda it: -it["value"] / it["weight"]):
        if load + item["weight"] <= instance["capacity"]:
            chosen.append(item["id"])
            load += item["weight"]
    value = sum(it["value"] for it in instance["items"] if it["id"] in set(chosen))
    return {"objective_value": float(value), "chosen": chosen}
'''


class Convert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fora-gate-")
        self.out = Path(self.tmp.name) / "starter-out"
        self.out.mkdir()
        self.case = Case(name="c1", path="/x/c1.json", time_limit=5, kind="public")

    def tearDown(self):
        self.tmp.cleanup()

    def result(self, status, message="", objective=None, solution=None, checked=False):
        (self.out / "solution.json").unlink(missing_ok=True)
        if solution is not None:
            (self.out / "solution.json").write_text(json.dumps(solution))
        return InstanceResult(instance="c1", status=status, message=message, wall_s=1.23456, time_limit_s=5,
                              objective=objective, log="tail", output_dir=self.out, checked=checked)

    def test_ok_keeps_solution_and_log(self):
        keep = Path(self.tmp.name) / "keep"
        r = docker_gate.convert(self.result("ok", "Feasible", 7.0, {"objective_value": 7, "chosen": [1]}, True),
                                self.case, keep)
        self.assertEqual((r.status, r.objective, r.claimed, r.checked, r.seconds, r.limit, r.kind),
                         (OK, 7.0, 7.0, True, 1.235, 5, "public"))
        self.assertEqual(json.loads(Path(r.solution).read_text())["chosen"], [1])
        self.assertEqual((keep / "c1.log").read_text(), "tail")

    def test_failures(self):
        r = docker_gate.convert(self.result("infeasible", "Infeasible:\nweight", None, {"objective_value": 9}), self.case)
        self.assertEqual((r.status, r.objective, r.claimed, r.solution), (INFEASIBLE, None, 9.0, None))
        self.assertEqual(r.message, "Infeasible: weight")
        r = docker_gate.convert(self.result("crash", "Killed (exit code 137), most likely memory"), self.case)
        self.assertEqual((r.status, r.claimed), (MEMORY, None))
        self.assertEqual(docker_gate.convert(self.result("crash", "Exited with code 1"), self.case).status, CRASH)
        r = docker_gate.convert(self.result("invalid_format", "chosen: required"), self.case)
        self.assertEqual((r.status, r.message), (INVALID_JSON, "Invalid solution format: chosen: required"))
        self.assertEqual(docker_gate.convert(self.result("timeout", "timed out"), self.case).status, TIMEOUT)
        self.assertEqual(docker_gate.convert(self.result("something new"), self.case).status, CRASH)
        r = docker_gate.convert(self.result("ok", "Feasible", 3.0, {"objective_value": float("nan")}), self.case)
        self.assertEqual((r.status, r.claimed), (OK, None))


class Available(unittest.TestCase):
    def test_missing_or_unknown_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(docker_gate.available(Path(tmp)))
            (Path(tmp) / "data" / "image").mkdir(parents=True)
            (Path(tmp) / "data" / "image" / "image.json").write_text(json.dumps(
                {"pull": "fora-test/no-such-image:0", "checker_pull": "fora-test/no-such-image:1"}))
            self.assertFalse(docker_gate.available(Path(tmp)))
            (Path(tmp) / "data" / "image" / "image.json").write_text(json.dumps({"pull": None}))
            self.assertFalse(docker_gate.available(Path(tmp)))


@unittest.skipUnless(docker_gate.available(ROOT), "Docker or the official images are not available")
class Replay(unittest.TestCase):
    def test_toy_fixture_in_the_official_image(self):
        problem = toy_problem()
        runs = ROOT / "runs"
        before = set(runs.rglob("*")) if runs.exists() else set()
        with tempfile.TemporaryDirectory(prefix="fora-gate-") as tmp:
            keep = Path(tmp) / "keep"
            report = docker_gate.replay(problem, engine.compose(GREEDY), root=ROOT, keep=keep, log=lambda m: None)
            self.assertEqual([r.case for r in report.results], [c.name for c in problem.public])
            for r in report.results:
                self.assertEqual(r.status, OK, r.message + r.log)
                self.assertTrue(r.checked)
                self.assertEqual(r.objective, r.claimed)
                self.assertTrue(Path(r.solution).is_file())
            self.assertEqual(report.results[0].objective, 90.0)  # tiny: items 1 and 3 (value 40 + 50)
            self.assertEqual(sorted(p.name for p in keep.iterdir()),
                             sorted(f"{c.name}.{ext}" for c in problem.public for ext in ("json", "log")))
        after = set(runs.rglob("*")) if runs.exists() else set()
        self.assertEqual(after - before, set())  # the starter's files stayed out of runs/


if __name__ == "__main__":
    unittest.main()
