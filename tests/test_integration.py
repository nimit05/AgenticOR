"""Regression tests for bugs found when the workflow first ran end to end with real models. Owner: lead."""

import shutil
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from fora import llm
from fora.types import Budget, BudgetExceeded
from tests.support import make_ctx


class DeadlineTests(unittest.TestCase):
    """A slow or hung model endpoint must not hold a problem past its wall-clock budget."""

    def setUp(self):
        folder = Path(tempfile.mkdtemp(prefix="fora-ledger-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        patcher = mock.patch.object(llm, "LEDGER", folder / "usage.jsonl")  # never the real state/usage.jsonl
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        llm.set_responder(None)

    def test_request_timeout_ends_at_the_deadline(self):
        seen = []

        def post(model, messages, reasoning, timeout, **kw):
            seen.append(timeout)
            return "ok", {}

        with mock.patch.object(llm, "_post", side_effect=post):
            llm.chat("a1", [], models=["m"], deadline=time.time() + 100)
            llm.chat("a1", [], models=["m"], deadline=time.time() + 1)
            llm.chat("a1", [], models=["m"])
        self.assertLessEqual(seen[0], 100)
        self.assertEqual(seen[1], llm.MIN_CALL_S)
        self.assertEqual(seen[2], 900)

    def test_no_retry_starts_after_the_deadline(self):
        calls = []

        def post(model, messages, reasoning, timeout, **kw):
            calls.append(model)
            raise urllib.error.URLError("timed out")

        with mock.patch.object(llm, "_post", side_effect=post), mock.patch.object(llm.time, "sleep"):
            with self.assertRaises(llm.LLMError):
                llm.chat("a1", [], models=["m1", "m2"], deadline=time.time() - 1)
        self.assertEqual(calls, [])

    def test_context_turns_a_missed_deadline_into_budget_exceeded(self):
        ctx = make_ctx()
        llm.set_responder(None)
        ctx.budget = Budget({"a1": 5}, deadline=time.time() + 0.2)

        def post(model, messages, reasoning, timeout, **kw):
            time.sleep(0.3)
            raise urllib.error.URLError("timed out")

        with mock.patch.object(llm, "_post", side_effect=post):
            with self.assertRaises(BudgetExceeded):
                ctx.ask("a1", [{"role": "user", "content": "x"}])


if __name__ == "__main__":
    unittest.main()


class EvolveCacheTests(unittest.TestCase):
    def test_a_new_search_job_never_reuses_evaluations_of_an_earlier_job(self):
        from fora import evolve_run, evolve_store

        out = Path(tempfile.mkdtemp(prefix="fora-evolve-"))
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        evolve_store.save_eval(out, "def solve(i, t):\n    return {}\n", {"combined_score": 1.7}, {}, "parameters")
        self.assertIsNotNone(evolve_store.cached_eval(out, "def solve(i, t):\n    return {}\n"))
        ctx = make_ctx()
        seen = []

        class Done:  # a worker that exits at once
            pid = 0

            def __init__(self, *args, **kw):
                seen.append(evolve_store.evals_dir(out).exists())

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        job = {"role": "a3", "out": str(out), "cases": [], "mode": "solver"}
        with mock.patch.object(evolve_run.subprocess, "Popen", Done), \
                mock.patch.object(evolve_store, "summary", return_value={"status": "error", "evaluated": 0}):
            evolve_run.run_job(job, ctx, timeout=30)
        self.assertEqual(seen, [False])  # the stale cache was gone before the worker started
