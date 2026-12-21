"""fora.engine enforces the sandbox memory limit while a capped program runs (RLIMIT_AS is not enforced on macOS;
22 December 2026: both paired runs were killed when the host ran out of memory during candidate runs)."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import engine
from fora.types import Case, MEMORY

GROW = "import time\nblock = bytearray({mb} * 1024 * 1024)\nblock[::4096] = b'x' * len(block[::4096])\ntime.sleep({sleep})\n"


class MemoryCap(unittest.TestCase):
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
        with mock.patch.object(engine, "_group_rss_mb") as sampled:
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


if __name__ == "__main__":
    unittest.main()
