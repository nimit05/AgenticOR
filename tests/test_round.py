"""The round of a combined run (fora.round): the clock between the waves, the waves themselves, and run_all under an
interrupt, a crash or a resume. Offline: no coordinator process, a scratch registry."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import combined, config, coordinator, paired, preflight, registry, run
from fora import round as rounds
from tests.support import FIXTURES
from tests.test_run_sched import Occupancy, data_with, fake_pin, paired_settings, temp_root

TEAM = combined.TEAM


def settings(**values):
    return config.load(overrides={"combined": {"enabled": True, **values}})


class ClockTests(unittest.TestCase):
    """One problem: declared at 1000, tracks until 1600, final step until 2000."""

    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.dir / rounds.DISPATCH).write_text("{}")
        self.budget = {"declared": 1000.0, "tracks_deadline": 1600.0, "deadline": 2000.0,
                       "round": {"coverage_first": True, "ends_at": None}}

    def at(self, now: float):
        return mock.patch.object(rounds.time, "time", return_value=now)

    def deadlines(self, now: float) -> tuple:
        with self.at(now):
            found = rounds.clock(self.dir, self.budget)
        return found["tracks_deadline"], found["deadline"]

    def wait(self, start: float, end: float) -> None:
        with self.at(start):
            rounds.pause(self.dir, self.budget)
        with self.at(end):
            rounds.resume(self.dir, self.budget)

    def test_waiting_moves_both_deadlines_by_exactly_the_pause(self):
        self.assertEqual(self.deadlines(1100), (1600, 2000))
        with self.at(1200):
            rounds.pause(self.dir, self.budget)
        self.assertEqual(self.deadlines(1500), (1900, 2300))  # as if its next step started now: 400 s of window left
        with self.at(1700):
            rounds.resume(self.dir, self.budget)
        self.assertEqual(self.deadlines(1701), (2100, 2500))
        self.assertEqual(self.deadlines(9999), (2100, 2500))  # running: fixed

    def test_a_second_pause_or_resume_gains_nothing(self):
        self.wait(1200, 1300)
        before = [(self.dir / n).read_bytes() for n in (rounds.PAUSE, rounds.RESUME)]
        self.wait(1400, 1900)
        self.assertEqual([(self.dir / n).read_bytes() for n in (rounds.PAUSE, rounds.RESUME)], before)
        self.assertEqual(self.deadlines(2000), (1700, 2100))

    def test_no_pause_beyond_the_end_of_the_round(self):
        self.budget["round"]["ends_at"] = 2100.0
        self.wait(1200, 1700)
        self.assertEqual(self.deadlines(1700), (1700, 2100))  # the reserve of the final step stays 400 s

    def test_a_paired_budget_reads_no_record(self):
        self.wait(1200, 1700)
        del self.budget["round"]
        self.assertEqual(self.deadlines(1800), (1600, 2000))
        self.assertEqual(rounds.problems(self.dir, self.budget), [])
        self.assertFalse(rounds.baseline_over(self.dir, self.budget))

    def test_a_held_budget_is_never_paused(self):
        self.budget["hold"] = {"why": "too little time"}
        self.wait(1200, 1700)
        self.assertFalse((self.dir / rounds.PAUSE).exists())

    def test_a_changed_record_moves_no_deadline_and_is_reported(self):
        self.wait(1200, 1700)
        good = json.loads((self.dir / rounds.PAUSE).read_text())
        for text in ("{", json.dumps(good | {"at": 500}), json.dumps(good | {"binds": "0" * 64}),
                     json.dumps(good | {"at": float("nan")})):
            with self.subTest(text):
                (self.dir / rounds.PAUSE).unlink()
                (self.dir / rounds.PAUSE).write_text(text)
                self.assertTrue(rounds.problems(self.dir, self.budget))
                self.assertEqual(self.deadlines(1800), (1600, 2000))
        (self.dir / rounds.PAUSE).unlink()
        self.assertTrue(rounds.problems(self.dir, self.budget))  # a resume without its pause

    def test_the_grant_ends_with_the_round(self):
        self.assertEqual(rounds.grant_s(settings(), 10, 1000.0), 600.0)
        self.assertEqual(rounds.grant_s(settings(round_ends_at=1300.0), 10, 1000.0), 300.0)
        self.assertEqual(rounds.grant_s(settings(round_ends_at=900.0), 10, 1000.0), 0.0)
        self.assertEqual(rounds.grant_s(config.load(), 10, 1000.0), 600.0)

    def test_the_rounds_end_is_no_rule_of_the_experiment(self):
        self.assertEqual(combined.experiment(settings()), combined.experiment(settings(round_ends_at=1300.0)))


class WavesTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(run.reset_interrupt)
        self.enterContext(mock.patch.object(run, "_say"))

    def test_every_baseline_starts_before_any_improve_and_no_slot_idles(self):
        busy, events, slow = Occupancy(), [], {"a": 0.3}

        def baseline(slug):
            with busy:
                events.append(("baseline", slug))
                time.sleep(slow.get(slug, 0.05))
            return slug != "d"

        def improve(slug):
            with busy:
                events.append(("improve", slug))
                time.sleep(0.05)

        rounds.waves(list("abcd"), baseline, improve, concurrency=2)
        self.assertEqual([k for k, _ in events[:4]], ["baseline"] * 4)
        self.assertEqual({s for k, s in events if k == "improve"}, set("abc"))  # d was skipped
        self.assertEqual(events[4], ("improve", "b"))  # the first to end goes on; nothing waits for the slow one
        self.assertEqual(busy.most, 2)

    def test_a_crashing_baseline_does_not_block_the_others(self):
        improved = []

        def baseline(slug):
            if slug == "a":
                raise OSError("disk")
            return True

        with self.assertRaises(OSError):
            rounds.waves(["a", "b"], baseline, improved.append, concurrency=1)
        self.assertEqual(improved, ["b"])

    def test_an_interrupt_starts_no_improve_phase(self):
        improved = []

        def baseline(slug):
            run.interrupt()
            return True

        with self.assertRaises(run.Interrupted):
            rounds.waves(["a", "b", "c"], baseline, improved.append, concurrency=1)
        self.assertEqual(improved, [])

    def test_problems_without_a_solver_come_first(self):
        self.assertEqual(rounds.coverage_order(["a", "b", "c", "d"], {"a", "c"}.__contains__), ["b", "d", "a", "c"])

    def test_the_estimate_follows_the_waves(self):
        self.assertEqual(rounds.estimate(10, concurrency=10, baseline_min=100, improve_min=440)["round"], 540)
        found = rounds.estimate(4, concurrency=2, baseline_min=10, improve_min=20)
        self.assertEqual(found, {"baselines_started": 10, "baselines_ended": 20, "round": 60})


class RunAllTests(unittest.TestCase):
    SLUGS = ["p1", "p2", "p3"]

    def setUp(self):
        self.tmp = temp_root(self, "fora-round-")
        self.data = data_with(self.tmp, self.SLUGS)
        self.events, self.lock = [], threading.Lock()
        self.on_phase = lambda slug, phase: 0
        self.enterContext(mock.patch.object(run, "_say"))

    def phase(self, slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
        deadline = next(float(s.split("=", 1)[1]) for s in sets if s.startswith("run.deadline_at="))
        with self.lock:
            self.events.append((phase, slug, deadline - time.time()))
        self.assertTrue(run_id.endswith("/" + TEAM))
        time.sleep(0.05)
        return self.on_phase(slug, phase)

    def launch(self, *sets, concurrency=1, resume=False, slugs=None):
        def pin(*args, **kw):
            found = fake_pin(*args, **kw)
            path = args[2] / paired.PIN
            path.chmod(0o644)
            path.write_text(json.dumps(found | {"experiment": combined.experiment(args[0])}))
            return json.loads(path.read_text())

        chosen = paired_settings(self.tmp, "combined.enabled=true", *sets)

        def final(slug, *args, **kw):
            with self.lock:
                self.events.append(("finalize", slug, kw["timeout"]))
            return 0

        with mock.patch.object(paired, "pin_incumbent", side_effect=pin), \
                mock.patch.object(run, "run_coordinator", self.phase), \
                mock.patch.object(paired, "_run_finalize_process", final):
            return paired.run_all(slugs or self.SLUGS, root=self.tmp, settings=chosen, python="py", data=str(self.data),
                                  sets=[], concurrency=concurrency, stamp="S1", run_id="S1" if resume else None)

    def folder(self, slug="p1") -> Path:
        return self.tmp / "runs" / slug / "S1"

    def order(self):
        return [(k, s) for k, s, _ in self.events]

    def test_every_problem_gets_its_baseline_first_and_keeps_its_window(self):
        summary = self.launch()
        self.assertEqual(self.order()[:3], [("baseline", s) for s in self.SLUGS])
        self.assertEqual(self.order()[3:], [(k, s) for s in self.SLUGS for k in ("improve", "finalize")])
        left = {(k, s): v for k, s, v in self.events}
        for slug in self.SLUGS:  # its own baseline phase (0.05 s) was spent, the wait for the others was not
            self.assertLess(left["baseline", slug] - left["improve", slug], 0.12)
            self.assertGreater(left["baseline", slug] - left["improve", slug], 0.04)
        self.assertEqual({p["state"] for p in summary["combined"]["problems"]}, {"unresolved"})
        self.assertEqual(summary["combined"]["mean_Q"], 0.0)

    def test_without_coverage_first_each_problem_runs_through(self):
        self.launch("combined.coverage_first=false")
        self.assertEqual(self.order()[:3], [("baseline", "p1"), ("improve", "p1"), ("finalize", "p1")])
        self.assertFalse((self.folder() / rounds.PAUSE).exists())

    def test_an_interrupt_in_the_first_wave_is_resumed_without_a_second_baseline(self):
        def stop(slug, phase):
            if slug == "p2":
                run.interrupt()
            return 0

        self.on_phase = stop
        with self.assertRaises(run.Interrupted):
            self.launch()
        self.assertEqual(self.order(), [("baseline", "p1"), ("baseline", "p2")])
        self.assertTrue((self.folder("p1") / rounds.PAUSE).exists())
        self.assertFalse((self.folder("p2") / rounds.PAUSE).exists())  # interrupted, not finished: its clock runs
        run.reset_interrupt()
        self.events.clear()
        self.on_phase = lambda slug, phase: 0
        self.launch(resume=True)
        self.assertEqual([s for k, s in self.order() if k == "baseline"], ["p2", "p3"])
        self.assertEqual([s for k, s in self.order() if k == "finalize"], self.SLUGS)

    def test_an_interrupt_in_the_second_wave_restarts_no_clock(self):
        def stop(slug, phase):
            if phase == "improve":
                run.interrupt()
            return 0

        self.on_phase = stop
        with self.assertRaises(run.Interrupted):
            self.launch(slugs=["p1"])
        self.assertEqual(self.order(), [("baseline", "p1"), ("improve", "p1")])
        budget = json.loads((self.folder() / paired.BUDGET).read_text())
        before = rounds.clock(self.folder(), budget)
        run.reset_interrupt()
        self.on_phase = lambda slug, phase: 0
        time.sleep(0.1)
        self.launch(slugs=["p1"], resume=True)
        self.assertEqual(self.order()[2:], [("improve", "p1"), ("finalize", "p1")])
        self.assertEqual(rounds.clock(self.folder(), budget), before)

    def test_a_crash_before_the_pause_record_runs_the_baseline_phase_again(self):
        with mock.patch.object(rounds, "pause", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.launch(slugs=["p1"])
        self.events.clear()
        self.launch(slugs=["p1"], resume=True)
        self.assertEqual(self.order(), [("baseline", "p1"), ("improve", "p1"), ("finalize", "p1")])

    def test_a_held_budget_starts_no_phase_and_is_finalized(self):
        self.launch("paired.compute_minutes=30", slugs=["p1"])
        self.assertEqual(self.order(), [("finalize", "p1")])

    def test_a_round_that_ended_still_finalizes_every_problem(self):
        self.launch(f"combined.round_ends_at={time.time() - 5:.0f}")
        self.assertEqual(self.order(), [("finalize", s) for s in self.SLUGS])

    def test_a_resume_decides_a_settled_problem_only_once(self):
        self.launch(slugs=["p1", "p2"])
        self.events.clear()
        with mock.patch.object(paired, "settled", lambda st, problem, folder: problem.slug == "p1"):
            self.launch(slugs=["p1", "p2"], resume=True)
        self.assertEqual([s for k, s in self.order() if k == "finalize"], ["p2"])

    def test_the_watchdog_leaves_the_chain_its_whole_reserve(self):
        self.launch("fallback.reserve_minutes=30", "paired.compute_minutes=30", slugs=["p1"])  # held: finalize alone
        budget = json.loads((self.folder() / paired.BUDGET).read_text())
        left = budget["deadline"] - time.time() + 1800 + run.WATCHDOG_SLACK_S
        self.assertAlmostEqual(self.events[-1][2], left, delta=30)
        self.events.clear()
        ends = time.time() + 1800
        self.launch("fallback.reserve_minutes=30", f"combined.round_ends_at={ends:.0f}", slugs=["p2"])
        self.assertAlmostEqual(self.events[-1][2], 1800 + run.WATCHDOG_SLACK_S, delta=30)  # never past the round

    def test_a_run_is_resumed_in_its_own_mode_only(self):
        self.launch(slugs=["p1"])
        self.events.clear()
        other = paired_settings(self.tmp)
        with mock.patch.object(run, "run_coordinator", self.phase), \
                mock.patch.object(paired, "_run_finalize_process", side_effect=AssertionError):
            paired.run_all(["p1"], root=self.tmp, settings=other, python="py", data=str(self.data), sets=[],
                           concurrency=2, stamp="S2", run_id="S1")
        self.assertEqual(self.events, [])

    def test_discovery_matches_accepted_nominees_to_clean_references_only(self):
        folder = self.folder("p1")
        (folder / "team").mkdir(parents=True, exist_ok=True)
        data = {"baseline": {"id": "a"}, "paired": {"nominees": [{"sha256": "a"}, {"sha256": "b"}]}}
        path = folder / "team/state.json"
        path.write_text(json.dumps(data))
        self.assertIsNone(rounds.discovery(folder, {}))  # historical runs have no independence claim
        data["paired"]["independent"] = True
        path.write_text(json.dumps(data))
        row = {"name": "T/fresh", "sha256": "a", "Q": 1.2, "V": 1.1, "A": 1.3, "unmeasured": 0, "blockers": []}
        control = row | {"name": "control", "sha256": "c", "Q": 1.1, "V": 1.2}
        final = {"head_to_head": [row, control, row | {"sha256": "b", "Q": 2, "blockers": ["failed"]},
                                  row | {"name": "hist/d", "sha256": "d", "Q": 3, "unmeasured": 1}]}
        own = rounds.discovery(folder, final)
        self.assertEqual(own["delta"], {"Q": 0.1, "V": -0.1, "A": 0})
        self.assertTrue(own["baseline"])
        self.assertIsNone(rounds.discovery(folder, {"fallback": {"ranking": [row, control]}})["delta"])

    def test_the_report_separates_eligible_fallback_and_unmeasured(self):
        s = paired_settings(self.tmp, "combined.enabled=true")
        problems = {p.slug: p for p in preflight.problem.load_all(self.data)}
        views = {"p1": {"incumbent": "a" * 64, "fallback": None}, "p2": {"incumbent": None, "fallback": "b" * 64},
                 "p3": {"incumbent": "c" * 64, "fallback": None}}
        slug_of = {registry.key_id(registry.key_of(p, s)): slug for slug, p in problems.items()}
        for slug, record in (("p1", {"head_to_head": [{"sha256": "a" * 64, "Q": 1.2}]}),
                             ("p2", {"fallback": {"ranking": [{"sha256": "b" * 64, "Q": 0.6}]}})):
            (self.folder(slug) / "final").mkdir(parents=True)
            (self.folder(slug) / "final" / "paired.json").write_text(json.dumps(record))
        with mock.patch.object(registry, "view", lambda st, key: views[slug_of[registry.key_id(key)]]), \
                mock.patch.object(coordinator, "release_review_status",
                                  lambda st, key, sha: "cross-reviewed" if sha == "a" * 64 else None):
            found = rounds.report(s, problems, {slug: "S1" for slug in problems})
        self.assertEqual([p["state"] for p in found["problems"]], ["eligible", "fallback", "eligible"])
        self.assertAlmostEqual(found["mean_Q"], 0.9)
        self.assertEqual(found["unmeasured"], ["p3"])
        self.assertIn("cross-reviewed", rounds.report_lines(found)[0])
        self.assertIn("local estimate", rounds.report_lines(found)[-1])


class LaunchOptionTests(unittest.TestCase):
    def test_round_minutes_needs_the_combined_mode(self):
        with self.assertRaises(SystemExit):
            run._main(["--paired", "--round-minutes", "60"])

    def launch(self, *argv) -> tuple[dict, str]:
        """What fora.run hands to the runner, and what it said."""
        said = []
        with mock.patch.object(paired, "run_all") as run_all, mock.patch.object(run, "_say", said.append):
            run._main(["toyknap", "--python", "py", "--data", str(FIXTURES), *argv])
        return run_all.call_args.kwargs, " ".join(said)

    def test_the_rehearsed_launch_is_the_launch(self):
        found, said = self.launch("--combined", *preflight._options(540))
        self.assertEqual(found["sets"], [*preflight.profile(540, team=True), "combined.independent=true"])  # no history
        self.assertIn("540 min per problem, 2 problem(s) at once, advanced strategies on", said)
        for mode, jobs in preflight.CONCURRENCY.items():  # two problems at once in either mode
            self.assertEqual(self.launch(f"--{mode}")[0]["concurrency"], jobs)
        self.assertEqual(self.launch("--combined", "--concurrency", "5")[0]["concurrency"], 5)

    def test_a_combined_launch_names_the_strategies_it_leaves_out(self):
        self.assertIn("OFF: alns, relaxation, hybrid", self.launch("--combined")[1])
        self.assertEqual(self.launch("--paired")[1], "")

    def test_a_named_run_gets_its_round_end_and_a_resume_keeps_it(self):
        def asked(*args):
            with mock.patch.object(paired, "run_all") as run_all, \
                    mock.patch.object(run.problem_loader, "load_all", return_value=[mock.Mock(slug="p1")]):
                run._main(["p1", "--combined", "--mode", "improvement", "--python", "py", "--run-id", "R1", *args])
            return run_all.call_args.kwargs["settings"]

        first, later = asked("--round-minutes", "60"), asked("--round-minutes", "600")
        ends = combined.policy(first).round_ends_at
        self.assertAlmostEqual(ends, time.time() + 3600, delta=60)
        frozen = {"configuration": config.configuration(first.extra["sections"])}
        for resumed in (later, asked()):  # the frozen protocol decides, whatever the resume asks
            self.assertEqual(combined.policy(paired._launch_settings(resumed, frozen)).round_ends_at, ends)

    def test_a_schedule_with_an_early_improve_phase_is_refused(self):
        self.assertTrue(preflight.schedule(["a", "b"], 540, 1)["baselines_first"])
        with mock.patch.object(rounds, "waves", lambda slugs, baseline, improve, concurrency: [
                (baseline(s), improve(s)) for s in slugs]), self.assertRaises(ValueError):
            preflight.schedule(["a", "b"], 540, 1)


if __name__ == "__main__":
    unittest.main()
