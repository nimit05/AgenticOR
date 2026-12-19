"""fora.run summary and the coordinator's command-line context, on fake run folders. Owner: COORD."""

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import config, coordinator, run
from tests.support import FIXTURES, algo_python


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.runs = Path(tempfile.mkdtemp(prefix="fora-runs-"))
        self.addCleanup(shutil.rmtree, self.runs, ignore_errors=True)

    def fake_run(self, slug: str, run_id: str, state: dict, calls: list[dict], worker_calls: list[dict] = ()):
        folder = self.runs / slug / run_id
        folder.mkdir(parents=True)
        (folder / "state.json").write_text(json.dumps(state))
        write_jsonl(folder / "calls.jsonl", calls)
        if worker_calls:
            write_jsonl(folder / "evolution" / "calls.jsonl", list(worker_calls))
        return folder

    def test_summary_from_state_and_call_records(self):
        state = coordinator.new_state("alpha", "r1") | {
            "status": "released", "clock": {"spent_s": 1530.0},
            "incumbent": {"id": "abc", "origin": "A3", "method": "ls", "released": True},
            "release": {"candidate": "abc", "origin": "A3", "method": "ls", "phase": "improve", "sha256": "f00",
                        "public": {"tiny_instance": 12.5, "large_instance_1": 99.0},
                        "stress": {"ok": 2, "total": 3}, "regression": {"ok": 1, "total": 1},
                        "docker": {"status": "pass"}},
            "unresolved": [],
        }
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        calls = [
            {"time": 1.0, "role": "a1", "model": "m", "reply": "x", "usage": usage},
            {"time": 2.0, "role": "a5:verifier", "model": "m", "reply": "x", "usage": usage},
            {"time": 3.0, "role": "a5", "model": "m", "error": "HTTPError 500"},
            {"time": 4.0, "role": "a2", "model": "m", "reply": "x", "usage": {}},
        ]
        worker = [{"time": 5.0, "role": "a3", "model": "m", "reply": "x", "usage": usage},
                  {"time": 1.0, "role": "a1", "model": "m", "reply": "x", "usage": usage}]  # duplicate of a1's row
        folder = self.fake_run("alpha", "r1", state, calls, worker)
        (folder / "comparison.json").write_text(json.dumps({
            "winner": "abc", "why": "gain", "rows": [
                {"variant": "B", "candidate": "base", "skipped": None, "validation": {"ok": 1, "total": 1}},
                {"variant": "H", "candidate": "abc", "skipped": None, "validation": {"ok": 2, "total": 2, "quality": 1.1}},
                {"variant": "HC", "candidate": None, "skipped": "incompatible: names"}]}))
        unresolved = coordinator.new_state("beta", "r1") | {"status": "unresolved", "clock": {"spent_s": 600.0},
                                                             "unresolved": ["no method produced a verified baseline"]}
        self.fake_run("beta", "r1", unresolved, [{"time": 9.0, "role": "a1", "model": "m", "reply": "x",
                                                  "usage": {"input_tokens": 7, "output_tokens": 3}}])
        summary = run.summarize(self.runs, ["alpha", "beta", "gamma"], "r1",
                                {"alpha": {"baseline": 0, "improve": 0}})
        alpha, beta, gamma = summary["problems"]
        self.assertEqual(alpha["released"]["candidate"], "abc")
        self.assertEqual(alpha["released"]["origin"], "A3")
        self.assertEqual(alpha["public"]["tiny_instance"], 12.5)
        self.assertEqual(alpha["held_out"]["stress"], {"ok": 2, "total": 3})
        self.assertEqual(alpha["held_out"]["validation"]["total"], 2)
        self.assertEqual(alpha["docker"], "pass")
        self.assertEqual(alpha["calls"]["a1"]["calls"], 1)
        self.assertEqual(alpha["calls"]["a5"], {"calls": 1, "errors": 1, "prompt_tokens": 100,
                                                "completion_tokens": 20, "total_tokens": 120})
        self.assertEqual(alpha["calls"]["a3"]["calls"], 1)
        self.assertEqual(alpha["tokens"], 360)
        self.assertEqual(alpha["minutes"], 25.5)
        self.assertEqual(alpha["selection"]["skipped"], {"HC": "incompatible: names"})
        self.assertEqual(alpha["exit"], {"baseline": 0, "improve": 0})
        self.assertIsNone(beta["released"])
        self.assertEqual(beta["tokens"], 10)
        self.assertEqual(beta["unresolved"], ["no method produced a verified baseline"])
        self.assertEqual(gamma["status"], "missing")
        self.assertEqual(summary["released"], 1)
        text = run.table(summary)
        self.assertIn("abc (A3)", text)
        self.assertIn("stress 2/3", text)
        self.assertIn("1/3 problems released", text)
        json.dumps(summary)  # serializable

    def test_latest_run_is_used_without_run_id(self):
        self.fake_run("alpha", "20261201-000000", coordinator.new_state("alpha", "a"), [])
        time.sleep(0.01)
        self.fake_run("alpha", "20261202-000000", coordinator.new_state("alpha", "b") | {"status": "released"}, [])
        row = run.summarize_problem(self.runs, "alpha", None)
        self.assertEqual(row["run_id"], "20261202-000000")
        self.assertEqual(row["status"], "released")


class RunPassTests(unittest.TestCase):
    def test_child_output_is_prefixed_and_saved(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-pass-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        script = tmp / "fake.py"
        script.write_text("print('[alpha] already prefixed')\nprint('raw line')\nraise SystemExit(3)\n")
        out = tmp / "alpha" / "r1" / "baseline.out"
        original_popen = run.subprocess.Popen
        commands = []

        def popen(command, **kw):  # run a stand-in script instead of the coordinator
            commands.append(command)
            return original_popen([algo_python(), str(script)], **kw)

        with mock.patch.object(run.subprocess, "Popen", side_effect=popen):
            code = run.run_coordinator("alpha", "baseline", root=tmp, run_id="r1", python="py", data=None,
                                       sets=["run.docker=false"], out=out)
        self.assertEqual(code, 3)
        self.assertEqual(out.read_text().splitlines(), ["[alpha] already prefixed", "[alpha] raw line"])
        self.assertEqual(commands[0][1:], ["-m", "fora.coordinator", "alpha", "--phase", "baseline", "--run-id", "r1",
                                           "--python", "py", "--set", "run.docker=false"])


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-root-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        real = config.load

        def load(path=None, overrides=None):
            settings = real(path, overrides)
            settings.root = self.root
            return settings

        patcher = mock.patch.object(coordinator.config, "load", side_effect=load)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_parse_sets_merges_nested_tables(self):
        overrides = coordinator.parse_sets(["budget.calls.a3=50", "run.docker=false", "models.a1=['x', 'y']",
                                            "budget.threshold=0.01", "run.note=plain text"])
        self.assertEqual(overrides["budget"]["calls"]["a3"], 50)
        self.assertEqual(overrides["budget"]["calls"]["a1"], 10)  # the rest of the table is kept
        self.assertIs(overrides["run"]["docker"], False)
        self.assertEqual(overrides["models"]["a1"], ["x", "y"])
        self.assertEqual(overrides["budget"]["threshold"], 0.01)
        self.assertEqual(overrides["run"]["note"], "plain text")
        with self.assertRaises(ValueError):
            coordinator.parse_sets(["nodot=1"])

    def test_clock_spans_both_phases(self):
        problem, ctx = coordinator.build_context("toyknap", "baseline", run_id="r1", data=str(FIXTURES),
                                                 python=algo_python(), sets=["budget.compute_minutes=10"])
        self.assertEqual(ctx.run_dir, self.root / "runs" / "toyknap" / "r1")
        self.assertAlmostEqual(ctx.budget.remaining_s(), 600, delta=5)
        state = coordinator.load_state(ctx.run_dir)
        self.assertEqual(state["clock"]["budget_s"], 600)
        # the baseline phase spent 4 minutes and 3 a2 calls
        state["clock"]["spent_s"] = 240.0
        state["calls_used"] = {"a2": 3}
        coordinator.save_state(ctx.run_dir, state)
        _, ctx2 = coordinator.build_context("toyknap", "improve", data=str(FIXTURES), python=algo_python(),
                                            sets=["budget.compute_minutes=10"])
        self.assertEqual(ctx2.run_dir.name, "r1")  # the latest run
        self.assertAlmostEqual(ctx2.budget.remaining_s(), 360, delta=5)
        self.assertEqual(ctx2.budget.used, {"a2": 3})
        self.assertEqual(ctx2.budget.left("a2"), 13)
        ctx2.log("hello")
        self.assertIn("[toyknap]", (ctx2.run_dir / "log.txt").read_text())

    def test_main_runs_a_phase(self):
        with mock.patch.object(coordinator, "baseline_phase", return_value={"status": "released", "incumbent": {
                "id": "x", "origin": "A2", "released": True}}) as phase:
            coordinator.main(["toyknap", "--phase", "baseline", "--run-id", "r2", "--data", str(FIXTURES),
                              "--python", algo_python(), "--set", "run.docker=false"])
        problem, ctx = phase.call_args.args
        self.assertEqual(problem.slug, "toyknap")
        self.assertIs(ctx.settings.run["docker"], False)
        self.assertIn("done: status released", (ctx.run_dir / "log.txt").read_text())

    def test_unknown_problem_exits(self):
        with self.assertRaises(SystemExit):
            coordinator.build_context("nosuch", "baseline", run_id="r", data=str(FIXTURES), python=algo_python())


if __name__ == "__main__":
    unittest.main()
