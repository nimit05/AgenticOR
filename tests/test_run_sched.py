"""fora.run scheduling and interrupts, offline (fake or stand-in coordinators, no model, no Docker). Owner: COORD.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_run_sched.py' -v

Bug 1 (2026-12-20 pilot): `--paired` at concurrency 4 declared every problem's budget at launch, so the problems
queued behind the first two would have started with their track deadline already passed. Now a problem's budget
starts when both its tracks start, and they start together.
Bug 2: Ctrl+C stopped the running baseline phases, then the pipeline launched the improve phases. Now an
interrupt stops everything: no further phase, rescue, cross step or finalize.
"""

import json
import os
import shutil
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import config, coordinator, paired, run
from fora import run as runner
from tests.support import FIXTURES, algo_python

NAMES = ("opus-author", "gpt-author")


def temp_root(test: unittest.TestCase, prefix: str) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    test.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    env = mock.patch.dict(os.environ, {"FORA_REGISTRY": str(tmp / "registry")})  # never the shared registry
    env.start()
    test.addCleanup(env.stop)
    test.addCleanup(run.reset_interrupt)
    return tmp


def data_with(tmp: Path, slugs: list[str]) -> Path:
    """A data folder holding copies of the toy fixture under the given slugs."""
    data = tmp / "data"
    for slug in slugs:
        folder = data / "problems" / slug
        shutil.copytree(FIXTURES / "problems" / "toyknap", folder)
        spec = json.loads((folder / "problem.json").read_text())
        (folder / "problem.json").write_text(json.dumps(spec | {"slug": slug}))
    return data


def paired_settings(tmp: Path, *sets: str):
    settings = config.load(overrides=coordinator.parse_sets(["run.docker=false", *sets]))
    settings.root = tmp
    return settings


def fake_pin(settings, problem, run_dir, *, python, log=print, qualify=True) -> dict:
    """A first run (no eligible incumbent): what pin_incumbent returns without touching a registry."""
    launch = json.loads((run_dir / paired.LAUNCH).read_text())
    pin = {"time": time.time(), "problem": problem.slug, "experiment": config.paired_experiment(settings.paired),
           "sha256": None, "why": "no eligible incumbent (test)", "protocol_digest": launch["protocol_digest"],
           "launch_version": paired.LAUNCH_VERSION}
    paired._write_once(run_dir / paired.PIN, json.dumps(pin).encode())
    return pin


class Occupancy:
    """Counts the children running at once (coordinators and finalize/cross steps)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.now = 0
        self.most = 0

    def __enter__(self):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)

    def __exit__(self, *exc):
        with self.lock:
            self.now -= 1


class GangSchedulingTests(unittest.TestCase):
    """fora.run.pipeline with `group`: a problem's tracks are one gang."""

    def run_gangs(self, durations: dict, concurrency: int, problems: list[str]):
        events, lock, busy, finished = [], threading.Lock(), Occupancy(), []

        def step(unit, phase):
            with busy:
                with lock:
                    events.append((unit, phase, time.monotonic()))
                time.sleep(durations.get(unit, 0.05))
            return 0

        def finish(key):
            with busy:
                finished.append((key, time.monotonic()))
                time.sleep(0.05)
            return 0

        units = [(p, n) for p in problems for n in NAMES]
        with mock.patch.object(run, "_say"):
            codes, done = run.pipeline(units, ["baseline", "improve"], step, concurrency=concurrency,
                                       group=lambda unit: unit[0], finish=finish)
        started = {(u, ph): t for u, ph, t in events}
        return codes, done, started, finished, busy

    def test_the_two_tracks_of_a_problem_start_together(self):
        # Concurrency 3: problem A's tracks take two slots. Under per-track scheduling B's first track took the third
        # slot at once and its second track waited for A's fast track: the tracks of B started 0.5 s apart.
        durations = {("A", "opus-author"): 0.25, ("A", "gpt-author"): 0.6, ("B", "opus-author"): 0.3,
                     ("B", "gpt-author"): 0.3}
        codes, done, started, finished, busy = self.run_gangs(durations, 3, ["A", "B"])
        for problem in ("A", "B"):
            a, b = (started[((problem, n), "baseline")] for n in NAMES)
            self.assertLess(abs(a - b), 0.15, f"{problem}: tracks started {abs(a - b):.2f} s apart")
        # B started only when two slots were free: when A's fast track ended (its 2 phases, 0.5 s)
        self.assertGreater(started[(("B", "opus-author"), "baseline")] - started[(("A", "opus-author"), "baseline")], 0.4)
        self.assertLessEqual(busy.most, 3)
        self.assertEqual(done, {"A": 0, "B": 0})
        self.assertEqual(codes[("B", "gpt-author")], {"baseline": 0, "improve": 0})
        # the finish step runs at once on the last track's slot, after both tracks of its problem
        a_end = started[(("A", "gpt-author"), "improve")] + 0.6
        self.assertLess(abs(dict(finished)["A"] - a_end), 0.2)

    def test_concurrency_below_the_number_of_tracks_runs_them_side_by_side(self):
        codes, done, started, finished, busy = self.run_gangs({}, 1, ["A", "B"])
        for problem in ("A", "B"):
            a, b = (started[((problem, n), "baseline")] for n in NAMES)
            self.assertLess(abs(a - b), 0.15)
        self.assertEqual(busy.most, 2)  # raised to the width of a problem, never more
        self.assertEqual(set(done), {"A", "B"})


class PairedBudgetTests(unittest.TestCase):
    PHASE_S = 0.4  # each fake coordinator phase

    def test_every_problem_gets_its_full_budget_window_at_concurrency_4(self):
        """4 problems at concurrency 4 = 8 (problem, track) jobs, 4 at a time: problems 3 and 4 wait for slots.
        Each problem's budget is declared when its tracks start, so its tracks get the whole window from there."""
        tmp = temp_root(self, "fora-sched-")
        slugs = ["p1", "p2", "p3", "p4"]
        data = data_with(tmp, slugs)
        settings = paired_settings(tmp, "paired.compute_minutes=300", "paired.final_minutes=1")
        launched, finalized, lock, busy = [], [], threading.Lock(), Occupancy()

        def coordinator_run(slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
            with busy:
                at = float(next(s.split("=", 1)[1] for s in sets if s.startswith("run.deadline_at=")))
                with lock:
                    launched.append({"slug": slug, "track": run_id.split("/")[1], "phase": phase,
                                     "time": time.time(), "deadline_at": at, "timeout": timeout})
                time.sleep(self.PHASE_S)
            return 0

        def finalize_run(slug, run_id, **kw):
            with busy:
                with lock:
                    finalized.append((slug, time.time()))
                time.sleep(0.05)
            return 0

        launch_time = time.time()
        with mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(runner, "run_coordinator", coordinator_run), \
                mock.patch.object(paired, "_run_finalize_process", finalize_run), mock.patch.object(runner, "_say"):
            summary = paired.run_all(slugs, root=tmp, settings=settings, python="py", data=str(data), sets=[],
                                     concurrency=4, stamp="S1")
        self.assertEqual([p["slug"] for p in summary["problems"]], slugs)
        self.assertLessEqual(busy.most, 4)
        self.assertEqual(sorted(s for s, _ in finalized), slugs)  # each problem's finalize once, after its tracks
        firsts = {}
        for slug in slugs:
            budget = json.loads((tmp / "runs" / slug / "S1" / "budget.json").read_text())
            mine = [e for e in launched if e["slug"] == slug]
            self.assertEqual(sorted((e["track"], e["phase"]) for e in mine),
                             sorted((n, ph) for n in NAMES for ph in ("baseline", "improve")))
            first = min(e["time"] for e in mine if e["phase"] == "baseline")
            firsts[slug] = first
            window = budget["tracks"][NAMES[0]]["window_s"]
            self.assertGreater(window, 0)
            self.assertLessEqual(budget["declared"], first + 0.001)  # declared before any search (ms rounding) ...
            self.assertGreaterEqual(budget["declared"], first - 0.25)  # ... when the problem's work starts
            # every track gets the whole window from when its problem's work started
            self.assertGreaterEqual(budget["tracks_deadline"] - first, window - 0.25, slug)
            self.assertAlmostEqual(budget["deadline"] - budget["tracks_deadline"], budget["reserve_s"], places=0)
            for e in mine:
                self.assertEqual(e["deadline_at"], budget["tracks_deadline"])
            baselines = [e["time"] for e in mine if e["phase"] == "baseline"]
            self.assertLess(max(baselines) - min(baselines), 0.25, f"{slug}: its tracks started apart")
            done = [t for s, t in finalized if s == slug][0]
            self.assertGreaterEqual(done, max(e["time"] for e in mine) + self.PHASE_S - 0.05)
        # the queued problems really waited (so a launch-time clock would have cost them their window)
        self.assertGreater(min(firsts["p3"], firsts["p4"]) - launch_time, 2 * self.PHASE_S - 0.15)
        self.assertGreater(min(firsts["p3"], firsts["p4"]) - max(firsts["p1"], firsts["p2"]), 2 * self.PHASE_S - 0.15)


class FakeClock:
    """time.time() under the test's control (every module reads it through the time module); thread-safe."""

    def __init__(self, start: float = 1_900_000_000.0):
        self.now = float(start)
        self.lock = threading.Lock()

    def __call__(self) -> float:
        with self.lock:
            return self.now

    def advance(self, seconds: float) -> float:
        with self.lock:
            self.now += float(seconds)
            return self.now

    def patch(self):
        return mock.patch("time.time", side_effect=self)


class PairedClockTests(unittest.TestCase):
    """Implementation plan task 1: the paired plan's absolute deadline is a track's authoritative limit in every phase
    and on resume ([budget] compute_minutes, 100 by default, once clipped every paired track to 100 minutes whatever the
    planner granted: Barnhart 144.4, Hoffman 154.6, Wang 150.6 ...); a standalone run keeps its elapsed-time budget;
    the clock never restarts (a phase that died without closing its clock, a resumed or cancelled paired run)."""

    GRANT_S = 180 * 60.0

    def setUp(self):
        self.root = temp_root(self, "fora-clock-")
        self.clock = FakeClock()
        real = config.load

        def load(path=None, overrides=None, **kw):
            settings = real(path, overrides, **kw)
            settings.root = self.root
            return settings

        patcher = mock.patch.object(coordinator.config, "load", side_effect=load)
        patcher.start()
        self.addCleanup(patcher.stop)

    def left(self, phase: str, *sets: str, run_id: str = "R1/opus-author", data: str | None = None,
             slug: str = "toyknap") -> float:
        """A coordinator process's context for `phase` at the fake clock's time: the seconds it may still use."""
        with self.clock.patch():
            _, ctx = coordinator.build_context(slug, phase, run_id=run_id, data=data or str(FIXTURES),
                                               python=algo_python(), sets=list(sets))
            return ctx.budget.remaining_s()

    def state(self, run_id: str = "R1/opus-author") -> dict:
        return coordinator.load_state(self.root / "runs" / "toyknap" / run_id)

    def close_phase(self, spent_s: float, run_id: str = "R1/opus-author") -> None:
        """What _Run.end() leaves after a phase that ran `spent_s` seconds."""
        state = self.state(run_id)
        state["clock"] = {**state["clock"], "spent_s": float(state["clock"].get("spent_s") or 0.0) + spent_s,
                          "phase_started": None}
        coordinator.save_state(self.root / "runs" / "toyknap" / run_id, state)

    def test_a_180_minute_grant_gives_180_minutes_at_launch_and_140_after_40_elapsed(self):
        at = self.clock.now + self.GRANT_S
        sets = (f"run.deadline_at={at}",)
        self.assertAlmostEqual(self.left("baseline", *sets), 180 * 60.0, places=3)  # was 100 min: [budget] clipped it
        state = self.state()
        self.assertEqual((state["clock"]["mode"], state["clock"]["deadline"], state["clock"]["deadline_at"]),
                         ("paired", at, at))
        self.close_phase(30 * 60.0)  # the baseline phase ran 30 minutes ...
        self.clock.advance(40 * 60.0)  # ... and the improve phase starts 10 minutes later (a pause counts: one deadline)
        self.assertAlmostEqual(self.left("improve", *sets), 140 * 60.0, places=3)
        # the planner's grant is the limit both ways: an explicit [budget] override neither shortens nor extends it
        self.assertAlmostEqual(self.left("improve", *sets, "budget.compute_minutes=300"), 140 * 60.0, places=3)
        self.assertAlmostEqual(self.left("improve", *sets, "budget.compute_minutes=30"), 140 * 60.0, places=3)
        self.clock.advance(150 * 60.0)  # past the deadline: nothing left, never a fresh window
        self.assertLessEqual(self.left("improve", *sets), 0.0)

    def test_a_standalone_run_keeps_its_elapsed_time_budget_across_phases(self):
        sets = ("budget.compute_minutes=180",)
        self.assertAlmostEqual(self.left("baseline", *sets, run_id="S1"), 180 * 60.0, places=3)
        self.assertEqual(self.state("S1")["clock"]["mode"], "standalone")
        self.close_phase(30 * 60.0, run_id="S1")
        self.clock.advance(40 * 60.0)  # a 10-minute pause between the phases is not spent
        self.assertAlmostEqual(self.left("improve", *sets, run_id="S1"), 150 * 60.0, places=3)

    def test_a_phase_that_died_without_closing_its_clock_is_counted_on_resume(self):
        # standalone: the baseline process started at T0, last recorded an event 30 minutes later and died (no end());
        # 15 minutes later the phase is resumed: the 30 minutes are spent, the downtime is not, the clock not restarted
        sets = ("budget.compute_minutes=180",)
        self.left("baseline", *sets, run_id="S1")
        state = self.state("S1")
        t0 = self.clock.now
        state["clock"]["phase_started"] = t0
        state["history"] = [{"time": t0, "phase": "baseline", "stage": "baseline", "event": "start"},
                            {"time": t0 + 1800.0, "phase": "baseline", "stage": "A2", "event": "built"}]
        coordinator.save_state(self.root / "runs" / "toyknap" / "S1", state)
        self.clock.advance(45 * 60.0)
        self.assertAlmostEqual(self.left("baseline", *sets, run_id="S1"), 150 * 60.0, places=3)
        clock = self.state("S1")["clock"]
        self.assertIsNone(clock["phase_started"])
        self.assertEqual(clock["spent_s"], 1800.0)
        self.assertEqual(clock["recovered"][-1]["seconds"], 1800.0)
        # a paired track resumed the same way: its deadline is absolute (45 minutes gone of the 180)
        at = t0 + self.GRANT_S
        self.assertAlmostEqual(self.left("improve", f"run.deadline_at={at}", run_id="R1/gpt-author"), 135 * 60.0,
                               places=3)

    def test_a_queued_problem_and_a_cancelled_then_resumed_run_keep_their_declared_deadline(self):
        """Queue: p2 waits for p1's slots; its 180-minute grant starts when its tracks start. Cancellation: Ctrl+C in
        p2's improve phase; resumed 20 minutes later (fora.run --paired --run-id), p2 keeps budget.json and its
        deadline: 140 minutes left after 40 elapsed, never a re-declared budget."""
        slugs = ["p1", "p2"]
        data = data_with(self.root, slugs)
        settings = paired_settings(self.root, "paired.compute_minutes=210", "paired.final_minutes=20",
                                   "fallback.reserve_minutes=10")  # no eligible incumbent: 20 + 10 min reserved
        launched, lock = [], threading.Lock()

        def coordinator_run(slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
            at = float(next(s.split("=", 1)[1] for s in sets if s.startswith("run.deadline_at=")))
            track = run_id.split("/")[1]
            with lock:
                launched.append({"slug": slug, "track": track, "phase": phase, "now": self.clock(), "deadline_at": at,
                                 "run": len(runs)})
            if track == NAMES[0]:  # one track per problem moves the clock: 20 minutes per phase
                if (slug, phase, len(runs)) == ("p2", "improve", 1):
                    runner.interrupt()  # Ctrl+C while p2 improves
                    return 130
                self.clock.advance(20 * 60.0)
            return 0

        runs: list[str] = []

        def run_all(names: list[str], **kw):
            runs.append("run")
            return paired.run_all(names, root=self.root, settings=settings, python="py", data=str(data), sets=[],
                                  concurrency=2, stamp="S1", **kw)

        def estimate(settings, problem, *, contenders=5, measured=None, regressions=0, historical=0):
            return {"seconds": 60.0, "contenders": contenders, "historical": historical}

        with self.clock.patch(), mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(paired, "final_estimate", side_effect=estimate), \
                mock.patch.object(runner, "run_coordinator", coordinator_run), \
                mock.patch.object(paired, "_run_finalize_process", lambda slug, *a, **k: 0), \
                mock.patch.object(runner, "_say"):
            with self.assertRaises(runner.Interrupted):
                run_all(slugs)
            budgets = {s: json.loads((self.root / "runs" / s / "S1" / "budget.json").read_text()) for s in slugs}
            for slug, budget in budgets.items():
                self.assertEqual(budget["tracks_window_s"], self.GRANT_S, slug)
            first = {s: min(e["now"] for e in launched if e["slug"] == s and e["run"] == 1) for s in slugs}
            self.assertGreaterEqual(first["p2"] - first["p1"], 40 * 60.0)  # queued behind p1's two phases ...
            for slug in slugs:  # ... yet each problem's tracks get the whole grant from their own start
                self.assertAlmostEqual(budgets[slug]["tracks_deadline"] - first[slug], self.GRANT_S, places=0)
            runner.reset_interrupt()
            self.clock.advance(20 * 60.0)  # the pause before the resume
            run_all(["p2"], run_id="S1")
        resumed = [e for e in launched if e["run"] == 2]
        self.assertTrue(resumed)
        self.assertEqual(json.loads((self.root / "runs" / "p2" / "S1" / "budget.json").read_text()), budgets["p2"])
        for e in resumed:
            self.assertEqual(e["deadline_at"], budgets["p2"]["tracks_deadline"])  # never re-declared
        start = min(e["now"] for e in resumed)
        self.assertAlmostEqual(start - first["p2"], 40 * 60.0, places=0)
        self.assertAlmostEqual(budgets["p2"]["tracks_deadline"] - start, 140 * 60.0, places=0)
        self.assertAlmostEqual(self.left("improve", f"run.deadline_at={budgets['p2']['tracks_deadline']}",
                                         run_id="S1/opus-author", data=str(data), slug="p2") + (self.clock.now - start),
                               140 * 60.0, places=0)


class Stand_in:
    """Coordinator processes replaced by a script that records its state as running and hangs; every real
    process it starts is kept, so the test can check none survives."""

    def __init__(self, test: unittest.TestCase, runs_dir: Path):
        self.runs_dir = runs_dir
        self.script = runs_dir.parent / "hang.py"
        self.script.parent.mkdir(parents=True, exist_ok=True)
        self.script.write_text("import time\nprint('started', flush=True)\ntime.sleep(120)\n")
        self.commands: list[list[str]] = []
        self.processes = []
        original = run.subprocess.Popen

        def popen(command, *args, **kw):
            if "fora.coordinator" not in command:
                return original(command, *args, **kw)  # ps for the process tree, docker, ...
            self.commands.append(list(command))
            slug = command[command.index("fora.coordinator") + 1]
            run_id = command[command.index("--run-id") + 1]
            phase = command[command.index("--phase") + 1]
            folder = runs_dir / slug / run_id
            state = coordinator.load_state(folder) or coordinator.new_state(slug, run_id)
            state.update(phase=phase, status="running")
            state["clock"] = {**state.get("clock", {}), "phase_started": time.time()}
            coordinator.save_state(folder, state)
            process = original([algo_python(), str(self.script)], *args, **kw)
            self.processes.append(process)
            return process

        for patcher in (mock.patch.object(run.subprocess, "Popen", side_effect=popen),
                        mock.patch("fora.docker_gate.cleanup", return_value=[])):
            patcher.start()
            test.addCleanup(patcher.stop)
        test.addCleanup(self.reap)
        handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.default_int_handler)  # Ctrl+C as KeyboardInterrupt, whatever the runner
        test.addCleanup(signal.signal, signal.SIGINT, handler)

    def phases(self) -> list[tuple[str, str]]:
        return [(c[c.index("fora.coordinator") + 1], c[c.index("--phase") + 1]) for c in self.commands]

    def ctrl_c_when(self, running: int) -> threading.Thread:
        """SIGINT to this process (what Ctrl+C sends fora.run) once `running` coordinators are live."""
        def wait_then_signal():
            for _ in range(400):
                if len(run._live) >= running:
                    break
                time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGINT)

        thread = threading.Thread(target=wait_then_signal, daemon=True)
        thread.start()
        return thread

    def survivors(self) -> list[int]:
        return [p.pid for p in self.processes if p.poll() is None]

    def reap(self) -> None:
        for p in self.processes:
            if p.poll() is None:
                p.kill()
                p.wait()


class InterruptTests(unittest.TestCase):
    def assert_interrupted(self, folder: Path, phase: str) -> None:
        state = json.loads((folder / "state.json").read_text())
        self.assertEqual(state["status"], run.INTERRUPTED)
        self.assertNotEqual(state["status"], run.RESCUE_PENDING)
        self.assertEqual(state["interruptions"][-1]["phase"], phase)
        self.assertTrue(state["interruptions"][-1]["started"])
        self.assertEqual(state["interruptions"][-1]["status_before"], "running")
        self.assertIn("interrupted", state["interruptions"][-1]["why"])
        self.assertIsNone(state["clock"]["phase_started"])
        self.assertEqual(state["history"][-1]["stage"], "interrupt")

    def test_sigint_in_the_baseline_phase_launches_no_improve_and_no_rescue(self):
        tmp = temp_root(self, "fora-int-")
        runs_dir = tmp / "runs"
        fake = Stand_in(self, runs_dir)
        settings = config.load(overrides={"fallback": {"reserve_minutes": 3}})
        signaller = fake.ctrl_c_when(2)
        start = time.time()
        with self.assertRaises(KeyboardInterrupt):
            run.run_pipeline(["baseline", "improve"], ["alpha", "beta", "gamma"], root=tmp, runs_dir=runs_dir,
                             run_ids={s: "r1" for s in ("alpha", "beta", "gamma")}, python="py", data=None, sets=[],
                             concurrency=2, settings=settings)
        signaller.join(5)
        self.assertLess(time.time() - start, 60)
        self.assertEqual(sorted(fake.phases()), [("alpha", "baseline"), ("beta", "baseline")])  # no improve, no rescue
        self.assertEqual(fake.survivors(), [])
        self.assertFalse(run._live)
        for slug in ("alpha", "beta"):
            self.assert_interrupted(runs_dir / slug / "r1", "baseline")
        self.assertFalse((runs_dir / "gamma" / "r1" / "state.json").exists())  # queued: never started
        self.assertTrue(run.interrupted())
        time.sleep(0.3)  # nothing is launched late either
        self.assertEqual(len(fake.commands), 2)
        with self.assertRaises(run.Interrupted):  # a launch after the interrupt never starts a process
            run.run_phase("alpha", "rescue", root=tmp, runs_dir=runs_dir, run_id="r1", python="py", data=None,
                          sets=[], settings=settings)
        self.assertEqual(len(fake.commands), 2)

    def test_sigint_in_a_paired_run_stops_both_tracks_and_launches_nothing_further(self):
        tmp = temp_root(self, "fora-int-paired-")
        slugs = ["p1", "p2", "p3"]
        data = data_with(tmp, slugs)
        settings = paired_settings(tmp, "paired.compute_minutes=300", "paired.final_minutes=1")
        fake = Stand_in(self, settings.runs_dir)
        finalized = []
        signaller = fake.ctrl_c_when(4)
        with mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(paired, "_run_finalize_process", lambda slug, *a, **k: finalized.append(slug) or 0):
            with self.assertRaises(KeyboardInterrupt):
                paired.run_all(slugs, root=tmp, settings=settings, python="py", data=str(data), sets=[],
                               concurrency=4, stamp="S1")
        signaller.join(5)
        self.assertEqual(sorted(fake.phases()), sorted([("p1", "baseline")] * 2 + [("p2", "baseline")] * 2))
        self.assertEqual(finalized, [])  # no finalize
        self.assertEqual(fake.survivors(), [])
        for slug in ("p1", "p2"):
            for name in NAMES:
                self.assert_interrupted(settings.runs_dir / slug / "S1" / name, "baseline")
        self.assertFalse((settings.runs_dir / "p3" / "S1" / "budget.json").exists())  # queued: its clock never started
        self.assertFalse(list(settings.runs_dir.glob("summary-*")))

    def test_a_watchdog_kill_during_an_interrupt_starts_no_rescue(self):
        """The rescue path after a watchdog kill stays (decision 3), but not once fora.run is interrupted."""
        tmp = temp_root(self, "fora-int-rescue-")
        folder = tmp / "alpha" / "r1"
        coordinator.save_state(folder, coordinator.new_state("alpha", "r1") | {"status": "running"})
        settings = config.load(overrides={"fallback": {"reserve_minutes": 3}})
        calls = []

        def fake(slug, phase, **kw):
            calls.append(phase)
            run._mark_killed(folder, phase, 60.0)  # the watchdog fired ...
            run.interrupt()  # ... and the user pressed Ctrl+C
            return -9

        with mock.patch.object(run, "run_coordinator", side_effect=fake):
            run.run_phase("alpha", "baseline", root=tmp, runs_dir=tmp, run_id="r1", python="py", data=None,
                          sets=[], settings=settings)
        self.assertEqual(calls, ["baseline"])  # no rescue phase

    def test_fora_run_exits_non_zero_after_an_interrupt(self):
        temp_root(self, "fora-int-main-")
        handler = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, handler)
        with mock.patch.object(run, "run_pipeline", side_effect=KeyboardInterrupt), \
                mock.patch.object(run, "stop_all") as stopped:
            with self.assertRaises(SystemExit) as exit_:
                run.main(["toyknap", "--python", "py", "--data", str(FIXTURES), "--run-id", "never-written"])
        self.assertEqual(exit_.exception.code, run.INTERRUPTED_EXIT)
        stopped.assert_called()
        self.assertTrue(run.interrupted())


if __name__ == "__main__":
    unittest.main()
