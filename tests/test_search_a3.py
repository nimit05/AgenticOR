"""A3: a tiny OpenEvolve run (fake model replies through FORA_FAKE_REPLIES) on the toy knapsack."""

import json
import os
import subprocess
import sys
import time
import unittest

from fora import evolve_run
from fora.agents import a3_evolution
from fora.types import Candidate
from tests.search_fixtures import SearchCase, diff, formulation, read, references, train_cases
from tests.support import toy_problem

IMPROVE = diff('    key = lambda it: it["weight"]', '    key = lambda it: -it["value"] / it["weight"]',
               "Order items by value density.")
CRASH = diff("    return sorted(items, key=key)", '    raise RuntimeError("evolved crash")')
NO_DIFF = "I have no useful change to suggest."


class A3Test(SearchCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.cases = train_cases(self.problem)
        self.baseline = Candidate(solver=read("greedy.py"), origin="A2", method="greedy", formulation_version=1)

    def prepare(self, **budget):
        ctx = self.ctx(**budget)
        refs = references(self.problem, self.baseline.solver, self.cases, ctx)
        return ctx, refs

    def test_evolution_returns_better_candidates_and_charges_calls(self):
        self.script({"a3": [IMPROVE, CRASH, NO_DIFF]})
        secret = "sk-fora-test-secret-0123456789"
        previous = os.environ.get("FORA_LLM_KEY")
        os.environ["FORA_LLM_KEY"] = secret
        self.addCleanup(self._restore, "FORA_LLM_KEY", previous)
        ctx, refs = self.prepare()
        out = ctx.run_dir / "evolution"
        found = a3_evolution.evolve(self.problem, self.baseline, formulation(), self.cases, refs, ctx,
                                    out_dir=out, iterations=3)
        self.assertEqual(len(found), 1)
        best = found[0]
        self.assertEqual(best.origin, "A3")
        self.assertEqual(best.parent, self.baseline.id)
        self.assertIn('-it["value"] / it["weight"]', best.solver)
        self.assertGreater(best.metrics["train_quality"], best.metrics["baseline_quality"])
        self.assertEqual(ctx.budget.used["a3"], 3)
        rows = [json.loads(line) for line in ctx.record.read_text().splitlines()]
        self.assertEqual([r["role"] for r in rows], ["a3"] * 3)
        self.assertIn("EVOLVE-BLOCK", rows[0]["messages"][0]["content"])  # the phase system message

        result = json.loads((out / "result.json").read_text())
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["calls"], 3)
        self.assertEqual([p["name"] for p in result["phases"]], ["parameters", "components"])
        self.assertEqual(result["phases"][0]["children"], 1)
        crashed = [p for p in result["programs"] if "evolved crash" in p["code"]]
        self.assertEqual(len(crashed), 1)
        self.assertEqual(crashed[0]["metrics"]["combined_score"], 0.0)
        self.assertIn("evolved crash", crashed[0]["artifacts"]["crash_tail"])  # fed back to the model
        self.assertIn("objective 2501 vs reference", rows[1]["messages"][1]["content"])  # evaluation feedback
        self.assertTrue(list((out / "phase1-parameters" / "checkpoints").iterdir()))
        for path in [ctx.record, *out.rglob("*")]:  # the model key is never written anywhere
            if path.is_file():
                self.assertNotIn(secret.encode(), path.read_bytes(), path)

    def test_strategy_level_runs_only_after_the_earlier_levels_plateau(self):
        self.script({"a3": [NO_DIFF] * 4})
        ctx, refs = self.prepare()
        out = ctx.run_dir / "plateau"
        self.assertEqual(a3_evolution.evolve(self.problem, self.baseline, formulation(), self.cases, refs, ctx,
                                             out_dir=out, iterations=4), [])
        phases = json.loads((out / "result.json").read_text())["phases"]
        self.assertEqual([p["name"] for p in phases], ["parameters", "components", "strategy"])
        rows = [json.loads(line) for line in ctx.record.read_text().splitlines()]
        self.assertIn("Level 3 of 3", rows[-1]["messages"][0]["content"])

        self.script({"a3": [NO_DIFF, IMPROVE, NO_DIFF, NO_DIFF]})
        out = ctx.run_dir / "improving"
        found = a3_evolution.evolve(self.problem, self.baseline, formulation(), self.cases, refs, ctx,
                                    out_dir=out, iterations=4)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].metrics["phase"], "components")
        phases = json.loads((out / "result.json").read_text())["phases"]
        self.assertEqual([(p["name"], "skipped" in p) for p in phases],
                         [("parameters", False), ("components", False), ("strategy", True), ("components+", False)])
        self.assertEqual(ctx.budget.used["a3"], 8)

    def test_deadline_returns_the_best_programs_found_so_far(self):
        self.script({"a3": [IMPROVE, NO_DIFF, NO_DIFF]}, delays=[0, 300, 300])
        ctx, refs = self.prepare()
        ctx.budget.deadline = time.time() + 22
        start = time.time()
        found = a3_evolution.evolve(self.problem, self.baseline, formulation(), self.cases, refs, ctx,
                                    out_dir=ctx.run_dir / "evolution", iterations=3)
        self.assertLess(time.time() - start, 35)
        self.assertEqual(len(found), 1)
        self.assertIn('-it["value"] / it["weight"]', found[0].solver)
        self.assertGreaterEqual(ctx.budget.used["a3"], 2)  # the hanging call was made, so it is charged

    def test_hard_timeout_kills_the_worker_and_keeps_evaluated_programs(self):
        self.script({"a3": [IMPROVE, NO_DIFF]}, delays=[0, 300])
        ctx, refs = self.prepare()
        out = ctx.run_dir / "evolution"
        job = a3_evolution.build_job(self.problem, self.baseline, formulation(), self.cases, refs, ctx,
                                     out_dir=out, iterations=2, top=3, max_calls=5)
        job["deadline"] = time.time() + 1000  # the worker would wait: only the parent's timeout stops it
        start = time.time()
        result = evolve_run.run_job(job, ctx, timeout=15)
        self.assertLess(time.time() - start, 30)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["calls"], 2)
        self.assertEqual(ctx.budget.used["a3"], 2)
        picked = a3_evolution.select(result, self.baseline, 3)
        self.assertEqual(len(picked), 1)
        self.assertIn('-it["value"] / it["weight"]', picked[0].solver)

    def test_no_budget_means_no_search(self):
        ctx, refs = self.prepare()
        ctx.budget.calls["a3"] = 0
        found = a3_evolution.evolve(self.problem, self.baseline, formulation(), self.cases, refs, ctx,
                                    out_dir=ctx.run_dir / "evolution", iterations=3)
        self.assertEqual(found, [])
        self.assertFalse((ctx.run_dir / "evolution" / "job.json").exists())

    def test_kill_tree_reaches_detached_grandchildren(self):
        code = ("import subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                "print(child.pid, flush=True)\n"
                "time.sleep(60)\n")
        parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                                  start_new_session=True)
        grandchild = int(parent.stdout.readline())
        parent.stdout.close()
        evolve_run.kill_tree(parent.pid)
        parent.wait(timeout=10)
        for _ in range(100):
            try:
                os.kill(grandchild, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            self.fail("the detached grandchild survived")


if __name__ == "__main__":
    unittest.main()
