"""Memory readings a runaway process cannot hide, the host guard and one large check at a time (fora.memwatch,
fora.engine; 23 December 2026: three checker runs on oversized Hoffman instances grew to 235 GB of compressed
footprint while their resident size stayed under the 4 GB cap, and the kernel panicked)."""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import engine, memwatch

SUPPORTED = sys.platform == "darwin" or sys.platform.startswith("linux")
HOLD = "import time\nblock = bytearray({mb} * 1024 * 1024)\nblock[::4096] = b'x' * len(block[::4096])\ntime.sleep({sleep})\n"


@unittest.skipUnless(SUPPORTED, "footprint readings exist on macOS and Linux")
class Readings(unittest.TestCase):
    def test_this_process_has_a_footprint(self):
        found = memwatch.footprint_mb(os.getpid())
        self.assertIsNotNone(found)
        self.assertGreater(found, 1)

    def test_a_process_group_is_read_whole(self):
        child = subprocess.Popen([sys.executable, "-c", HOLD.format(mb=120, sleep=5)], start_new_session=True)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        deadline, found = time.time() + 8, None
        while time.time() < deadline:
            found = memwatch.group_footprint_mb(child.pid)
            if found and found > 100:
                break
            time.sleep(0.2)
        self.assertIn(child.pid, memwatch.group_pids(child.pid))
        self.assertGreater(found, 100)

    def test_the_hosts_free_share_is_a_percentage(self):
        free = memwatch.host_free_percent()
        self.assertIsNotNone(free)
        self.assertTrue(0 <= free <= 100)

    def test_a_missing_process_is_unknown_never_zero(self):
        self.assertIsNone(memwatch.footprint_mb(2 ** 22 + 12345))


class Sampler(unittest.TestCase):
    def test_the_cap_reads_the_footprint_first(self):
        with mock.patch.object(memwatch, "group_footprint_mb", return_value=9000.0), \
                mock.patch.object(engine, "_group_rss_mb", return_value=10.0) as rss:
            self.assertEqual(engine._group_memory_mb(123), 9000.0)
        rss.assert_not_called()

    def test_without_a_footprint_the_resident_size_is_read(self):
        with mock.patch.object(memwatch, "group_footprint_mb", return_value=None), \
                mock.patch.object(engine, "_group_rss_mb", return_value=10.0):
            self.assertEqual(engine._group_memory_mb(123), 10.0)


class Guard(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="fora-memwatch-"))
        for name, value in (("MEMORY_POLL_S", 0.2), ("HOST_GUARD_MIN_MB", 40.0)):
            patch = mock.patch.object(engine, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def run_script(self, mb, sleep, cap):
        script = self.dir / "hold.py"
        script.write_text(HOLD.format(mb=mb, sleep=sleep))
        start = time.monotonic()
        run = engine.run_process([sys.executable, str(script)], cwd=self.dir, env={"PATH": "/usr/bin:/bin"},
                                 limit=30.0, log=self.dir / "log.txt", memory_mb=cap)
        return run, time.monotonic() - start

    def test_a_footprint_the_resident_size_hides_is_still_stopped(self):
        # what the cap saw on 23 December: a small resident size, a huge footprint
        with mock.patch.object(memwatch, "group_footprint_mb", return_value=188000.0), \
                mock.patch.object(engine, "_group_rss_mb", return_value=900.0):
            run, took = self.run_script(mb=5, sleep=20, cap=4096)
        self.assertTrue(run["memory_killed"])
        self.assertEqual(run["memory_reason"], "cap")
        self.assertLess(took, 10)

    def test_a_host_low_on_memory_stops_a_large_run_below_its_cap(self):
        with mock.patch.object(memwatch, "host_free_percent", return_value=4.0):
            run, took = self.run_script(mb=80, sleep=20, cap=4096)
        self.assertTrue(run["memory_killed"])
        self.assertTrue(run["memory_reason"].startswith("host"), run["memory_reason"])
        self.assertLess(took, 10)

    def test_a_small_run_is_never_stopped_by_the_host_guard(self):
        with mock.patch.object(memwatch, "host_free_percent", return_value=4.0):
            run, _ = self.run_script(mb=5, sleep=0.8, cap=4096)
        self.assertFalse(run["memory_killed"])
        self.assertEqual(run["code"], 0)

    def test_a_healthy_host_leaves_a_run_under_its_cap_alone(self):
        with mock.patch.object(memwatch, "host_free_percent", return_value=60.0):
            run, _ = self.run_script(mb=80, sleep=0.8, cap=4096)
        self.assertFalse(run["memory_killed"])
        self.assertIsNone(run["memory_reason"])


class HeavyChecks(unittest.TestCase):
    def test_large_instances_are_checked_one_at_a_time_small_ones_never_wait(self):
        folder = Path(tempfile.mkdtemp(prefix="fora-heavy-"))
        big = [folder / f"big{i}.json" for i in range(3)]
        for path in big:
            with open(path, "wb") as handle:
                handle.truncate(engine.HEAVY_CHECK_BYTES)
        small = folder / "small.json"
        small.write_text("{}")
        inside, most, lock = [0], [0], threading.Lock()

        def check(path):
            with engine.heavy_check(path):
                with lock:
                    inside[0] += 1
                    most[0] = max(most[0], inside[0])
                time.sleep(0.2)
                with lock:
                    inside[0] -= 1

        threads = [threading.Thread(target=check, args=(p,)) for p in big]
        [t.start() for t in threads]
        time.sleep(0.05)
        start = time.monotonic()
        with engine.heavy_check(small):
            waited = time.monotonic() - start
        [t.join() for t in threads]
        self.assertEqual(most[0], 1)
        self.assertLess(waited, 0.1)


if __name__ == "__main__":
    unittest.main()
