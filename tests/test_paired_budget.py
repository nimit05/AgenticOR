"""Issue 13: the comparison reserve can consume the entire run (fora/paired.py declare_budget, finalize, run_all),
offline: a scratch registry under a temporary root, fake coordinators, the mocked agents of tests.test_paired.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_budget.py' -v

Before dispatch the plan counts the feasible starting points per track (no eligible incumbent or a suspended pin:
fresh only) and the eligible control (never a suspended pin, a non-editable one only when it qualified), protects
[paired] dev_min_minutes and, without an eligible control, the [fallback] reserve; the historical batch is reduced by a
deterministic rotation (deferred hashes recorded in the registry's deferred.json and taken first next time), then the
reserved nominee slots down to one per author track; a plan that still does not fit is an explicit budget hold: no
track starts, and the guaranteed chain designates a solver when nothing is eligible.
"""

import json
import shutil
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, dispositions, engine, paired, registry
from fora import run as runner
from fora.types import HOST_SLEPT, OK, VALIDATION, Report, RunResult
from tests.support import algo_python, toy_problem
from tests.test_paired import NAMES, Paired, tagged
from tests.test_paired_archived import archive
from tests.test_run_sched import data_with, fake_pin, paired_settings, temp_root

STOCKSIM_WINDOWS = {5: 80.5, 6: 60.9, 7: 41.2, 8: 21.6, 9: 1.9, 10: -17.7}  # minutes, the present estimator


class Scratch:
    """A scratch registry (no mocked agents): the StockSim shape of runs/stocksim2026/20261221-072414/budget.json (a
    200-minute budget, one public case with a 60 s limit, no recorded public seconds, Docker on, no regression case)."""

    def __init__(self, test: unittest.TestCase, *sets: str):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-budget-"))
        test.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.settings = config.load(overrides=coordinator.parse_sets(["run.literature=false", *sets]))
        self.settings.root = self.tmp
        toy = toy_problem()
        self.problem = replace(toy, public=(replace(toy.public[0], time_limit=60),))
        self.key = registry.key_of(self.problem, self.settings)
        self.n = 0

    def record(self, tag: str) -> str:
        text = engine.compose(tagged(tag))
        registry.save_record(self.settings, self.key, text.encode(), info={"origin": "A2", "run": "old/run"})
        return registry.sha256(text)

    def incumbent(self, tag: str = "inc") -> str:
        sha = self.record(tag)
        view = registry.view(self.settings, self.key)
        registry.publish(self.settings, self.key, sha, expected=view["token"], why="seeded")
        return sha

    def eligible(self, tag: str) -> str:
        sha = self.record(tag)
        registry.add_eligible(self.settings, self.key, sha, why="seeded")
        return sha

    def archived(self, tag: str) -> str:
        text = engine.compose(tagged(tag))
        registry.import_candidate(self.settings, self.key, text.encode(), provenance={"source": f"archive {tag}"})
        return registry.sha256(text)

    def pin(self, sha: str | None, **extra) -> dict:
        return {"sha256": sha, "experiment": config.paired_experiment(self.settings.paired), "editable": bool(sha),
                "qualified": True if sha else None} | extra

    def declare(self, pin: dict, run: str = "R1") -> dict:
        self.n += 1
        return paired.declare_budget(self.settings, self.problem, pin, self.tmp / "runs" / self.problem.slug / run)


def minutes(seconds: float) -> float:
    return round(seconds / 60.0, 1)


class StockSimReplay(unittest.TestCase):
    """The acceptance test: the 200-minute StockSim plan with 5 to 10 contenders."""

    def stocksim(self) -> tuple[Scratch, str, list[str]]:
        s = Scratch(self)
        historical = [s.eligible(f"old{i}") for i in range(3)] + [s.archived(f"arch{i}") for i in range(2)]
        inc = s.incumbent("inc")
        return s, inc, historical

    def test_the_present_estimator_is_replayed(self):
        s = Scratch(self)
        for contenders, left in STOCKSIM_WINDOWS.items():
            estimate = paired.final_estimate(s.settings, s.problem, contenders=contenders, measured=None,
                                             regressions=0, historical=contenders - 5)
            self.assertEqual(minutes(12000 - max(1200.0, estimate["seconds"])), left, contenders)
        self.assertEqual(paired.final_estimate(s.settings, s.problem, contenders=10)["seconds"], 13061.2)

    def test_a_60_minute_minimum_admits_six_contenders_with_one_historical_solver(self):
        s, inc, historical = self.stocksim()
        budget = s.declare(s.pin(inc))
        self.assertIsNone(budget["hold"])
        self.assertEqual({k: budget["contenders"][k] for k in ("nominees", "control", "historical", "total")},
                         {"nominees": 4, "control": 1, "historical": 1, "total": 6})
        steps = {step["contenders"]: minutes(step["window_s"]) for step in budget["plan"]["steps"]}
        self.assertEqual(steps, {k: v for k, v in STOCKSIM_WINDOWS.items() if k >= 6})  # reduced from 10 to 6
        self.assertEqual(budget["plan"]["dev_min_s"], 3600.0)
        self.assertEqual(budget["plan"]["fallback_reserve_s"], 0.0)  # an eligible control: the chain is not needed
        for name in NAMES:  # both tracks get the same window, at least the minimum
            self.assertEqual(minutes(budget["tracks"][name]["window_s"]), 60.9)
            self.assertEqual(budget["tracks"][name]["starting_points"], ["incumbent", "fresh"])
        self.assertAlmostEqual(budget["deadline"] - budget["tracks_deadline"], budget["reserve_s"], places=0)
        self.assertGreaterEqual(budget["tracks_deadline"] - budget["declared"], 3600.0 - 1)
        admitted = budget["contenders"]["historical_hashes"]
        self.assertEqual(len(admitted), 1)
        deferred = [d["sha256"] for d in budget["plan"]["deferred"]]
        self.assertEqual(sorted(admitted + deferred), sorted(historical))
        record = paired.deferred_record(s.settings, s.key)  # carried forward in the registry, per key
        self.assertTrue((registry.home(s.settings, s.key) / paired.DEFERRED).is_file())
        self.assertEqual(sorted(d["sha256"] for d in record["deferred"]), sorted(deferred))
        for entry in record["deferred"]:
            self.assertEqual(entry["run"], f"{s.problem.slug}/R1")
            self.assertTrue(entry["reason"] and entry["time"])

    def test_the_rotation_carries_deferred_hashes_forward_until_every_one_was_compared(self):
        s, inc, historical = self.stocksim()
        seen = []
        for run in range(5):
            budget = s.declare(s.pin(inc), run=f"R{run}")
            admitted = budget["contenders"]["historical_hashes"]
            self.assertEqual(len(admitted), 1)
            if run:  # the longest-deferred hash comes first
                self.assertIn(admitted[0], previous_deferred)
            previous_deferred = [d["sha256"] for d in budget["plan"]["deferred"]]
            paired.note_rotation(s.settings, s.key, run=f"{s.problem.slug}/R{run}", compared=admitted)
            seen += admitted
        self.assertEqual(sorted(seen), sorted(historical))  # each once, in five runs
        record = paired.deferred_record(s.settings, s.key)
        self.assertEqual(sorted(record["compared"]), sorted(historical))
        again = s.declare(s.pin(inc), run="R5")["contenders"]["historical_hashes"]
        self.assertEqual(again, seen[:1])  # then the least recently compared again

    def test_the_rotation_is_deterministic(self):
        first, second = self.stocksim(), self.stocksim()
        self.assertEqual(first[2], second[2])
        a = first[0].declare(first[0].pin(first[1]))["contenders"]["historical_hashes"]
        b = second[0].declare(second[0].pin(second[1]))["contenders"]["historical_hashes"]
        self.assertEqual(a, b)


class ControlsAndStartingPoints(unittest.TestCase):
    """Absent, non-editable and suspended controls: the nominee lines and the control are counted as they will run."""

    def test_no_incumbent_reserves_the_fresh_starts_only_and_the_fallback_reserve(self):
        s = Scratch(self)
        budget = s.declare(s.pin(None))  # Cordeau: no eligible incumbent
        self.assertEqual((budget["contenders"]["nominees"], budget["contenders"]["control"]), (2, 0))
        for name in NAMES:
            self.assertEqual(budget["tracks"][name]["starting_points"], ["fresh"])
        self.assertEqual(budget["plan"]["fallback_reserve_s"], 600.0)  # [fallback] reserve_minutes, kept apart
        estimate = paired.final_estimate(s.settings, s.problem, contenders=2)
        self.assertAlmostEqual(budget["reserve_s"], max(1200.0, estimate["seconds"]) + 600.0, places=0)

    def test_a_suspended_pin_is_no_control_and_no_starting_point(self):
        s = Scratch(self)
        inc = s.incumbent()
        for pin in (s.pin(inc, suspended=True, qualified=False), s.pin(inc)):
            if not pin.get("suspended"):  # suspended in the registry after the pin was written
                registry.suspend(s.settings, s.key, inc, why="confirmed failure (test)")
            budget = s.declare(pin, run=f"R{s.n}")
            self.assertEqual(budget["contenders"]["control"], 0)
            self.assertEqual(budget["contenders"]["nominees"], 2)
            self.assertEqual(budget["tracks"][NAMES[0]]["starting_points"], ["fresh"])
            self.assertEqual(budget["plan"]["fallback_reserve_s"], 600.0)
            self.assertIn("suspended", budget["plan"]["control"]["why"])

    def test_a_non_editable_control_is_a_replay_control_with_a_migration_line_only_when_migration_is_on(self):
        s = Scratch(self)
        inc = s.incumbent()
        budget = s.declare(s.pin(inc, editable=False, qualified=True))
        self.assertEqual((budget["contenders"]["control"], budget["contenders"]["nominees"]), (1, 4))  # A2 may migrate
        self.assertEqual(budget["plan"]["fallback_reserve_s"], 0.0)
        off = Scratch(self, "paired.migrate=false")
        inc = off.incumbent()
        budget = off.declare(off.pin(inc, editable=False, qualified=True))
        self.assertEqual((budget["contenders"]["control"], budget["contenders"]["nominees"]), (1, 2))
        self.assertEqual(budget["tracks"][NAMES[0]]["starting_points"], ["fresh"])
        unqualified = off.declare(off.pin(inc, editable=False, qualified=False), run="R2")
        self.assertEqual(unqualified["contenders"]["control"], 0)  # not a replay control: the chain's reserve applies
        self.assertEqual(unqualified["plan"]["fallback_reserve_s"], 600.0)

    def test_the_tracks_do_not_develop_the_copy_of_a_suspended_pin(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.blocked = {"inc": {"tiny_instance"}}  # the pinned bytes fail a public case at qualification: suspended
        record = h.run()
        self.assertTrue(h.pin["suspended"])
        self.assertEqual(h.budget["contenders"]["nominees"], 2)
        for name in NAMES:
            line = h.state(name)["paired"]["lines"]["incumbent"]
            self.assertIsNone(line.get("parent"))
            self.assertIn("suspended", line["why"])
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["G/fresh", "O/fresh"])
        self.assertIsNone(record["control"])


def flat_estimate(per_contender: float):
    """paired.final_estimate with a flat cost per contender (the plan's arithmetic made exact)."""
    def estimate(settings, problem, *, contenders=5, measured=None, regressions=0, historical=0):
        return {"seconds": per_contender * contenders, "contenders": contenders, "historical": historical}
    return mock.patch.object(paired, "final_estimate", side_effect=estimate)


class BudgetHold(unittest.TestCase):
    """Even the minimum plan (the control and one nominee per author track) cannot fit: an explicit hold."""

    def test_the_nominee_slots_shrink_to_one_per_track_before_a_hold(self):
        s = Scratch(self, "paired.compute_minutes=100")
        inc = s.incumbent()
        with flat_estimate(600.0):  # 6000 - 600 x contenders >= 3600: four contenders at most
            budget = s.declare(s.pin(inc))
        self.assertIsNone(budget["hold"])
        self.assertEqual((budget["contenders"]["nominees"], budget["contenders"]["control"]), (3, 1))
        self.assertEqual(budget["plan"]["nominee_lines"], 4)  # the tracks still develop both starting points
        with flat_estimate(1000.0):  # three contenders need 3000 s: 3000 s left, below the 3600 s minimum
            held = s.declare(s.pin(inc), run="R2")
        self.assertTrue(held["hold"])
        self.assertIn("minimum", held["hold"]["why"])
        self.assertEqual(held["hold"]["minimum_plan"]["contenders"], 3)  # the control and one nominee per track
        for name in NAMES:
            self.assertEqual(held["tracks"][name]["window_s"], 0.0)
        self.assertLessEqual(held["tracks_deadline"], held["declared"] + 0.001)  # no window at all

    def test_a_held_first_run_starts_no_track_and_the_guaranteed_chain_designates_a_solver(self):
        h = Paired(self, sets=["paired.compute_minutes=30"])  # 30 min < the 60-minute development minimum
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        self.assertTrue(budget["hold"])
        self.assertFalse(budget["hold"]["eligible_incumbent"])
        rescued = []
        with mock.patch.object(coordinator, "rescue_phase",
                               side_effect=lambda problem, ctx: rescued.append(ctx) or {"status": "fallback"}):
            record = paired.finalize(h.problem, h.run_dir, python=algo_python(), sets=h.sets, log=lambda m: None,
                                     root=h.tmp)
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertIn("budget hold", record["decision"]["why"])
        self.assertEqual(record["contenders"], [])
        self.assertEqual(len(rescued), 1)  # decision 3: the chain at the problem level (the shared registry)
        self.assertEqual(rescued[0].run_dir, h.run_dir / "final")
        self.assertFalse(getattr(rescued[0].settings, "track", None))
        self.assertFalse((h.run_dir / NAMES[0]).exists())  # no track folder: nothing started
        state = coordinator.load_state(h.run_dir / "final")
        self.assertEqual(state["budget_hold"]["why"], budget["hold"]["why"])

    def test_a_held_run_with_an_eligible_incumbent_keeps_it_and_runs_no_chain(self):
        h = Paired(self, sets=["paired.compute_minutes=30"])
        inc = h.seed_incumbent("inc")
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        self.assertTrue(budget["hold"])
        with mock.patch.object(coordinator, "rescue_phase") as rescue:
            record = paired.finalize(h.problem, h.run_dir, python=algo_python(), sets=h.sets, log=lambda m: None,
                                     root=h.tmp)
        rescue.assert_not_called()
        self.assertEqual(record["decision"]["kept"], pin["version"])
        self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["incumbent"], inc)


class Dispatch(unittest.TestCase):
    """fora.run --paired: both tracks start with enough time or neither starts; an expired phase is never launched."""

    def run_all(self, *sets: str, phase_s: float = 0.0):
        tmp = temp_root(self, "fora-budget-run-")
        data = data_with(tmp, ["p1"])
        settings = paired_settings(tmp, *sets)
        launched, finalized, lock = [], [], threading.Lock()

        def coordinator_run(slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
            with lock:
                launched.append({"track": run_id.split("/")[1], "phase": phase, "time": time.time(),
                                 "deadline_at": float(next(s.split("=", 1)[1] for s in sets
                                                           if s.startswith("run.deadline_at=")))})
            time.sleep(phase_s)
            return 0

        with mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(runner, "run_coordinator", coordinator_run), \
                mock.patch.object(paired, "_run_finalize_process", lambda slug, *a, **k: finalized.append(slug) or 0), \
                mock.patch.object(runner, "_say"):
            summary = paired.run_all(["p1"], root=tmp, settings=settings, python="py", data=str(data), sets=[],
                                     concurrency=2, stamp="S1")
        budget = json.loads((tmp / "runs" / "p1" / "S1" / "budget.json").read_text())
        return summary, budget, launched, finalized

    def test_both_tracks_start_with_at_least_the_development_minimum(self):
        summary, budget, launched, finalized = self.run_all("paired.compute_minutes=200")
        self.assertIsNone(budget["hold"])
        self.assertEqual(sorted((e["track"], e["phase"]) for e in launched),
                         sorted((n, p) for n in NAMES for p in ("baseline", "improve")))
        first = min(e["time"] for e in launched)
        for e in launched:
            self.assertEqual(e["deadline_at"], budget["tracks_deadline"])
            self.assertGreaterEqual(e["deadline_at"] - first, budget["plan"]["dev_min_s"] - 1)
        self.assertEqual(finalized, ["p1"])

    def test_neither_track_starts_under_a_budget_hold(self):
        summary, budget, launched, finalized = self.run_all("paired.compute_minutes=30")
        self.assertTrue(budget["hold"])
        self.assertEqual(launched, [])  # no track, no phase
        self.assertEqual(finalized, ["p1"])  # finalize records the hold and runs the guaranteed chain
        self.assertEqual(summary["problems"][0]["exit"]["budget"], "hold")

    def test_an_expired_phase_is_never_launched(self):
        with flat_estimate(30.0):  # no control: 30 s x 2 nominees; with a 1 s window over a 0.6 s minimum
            summary, budget, launched, finalized = self.run_all(
                "paired.compute_minutes=1.0167", "paired.final_minutes=0", "paired.dev_min_minutes=0.01",
                "fallback.reserve_minutes=0", phase_s=1.5)
        self.assertIsNone(budget["hold"])
        self.assertEqual(sorted((e["track"], e["phase"]) for e in launched), sorted((n, "baseline") for n in NAMES))
        exits = summary["problems"][0]["exit"]
        self.assertEqual({exits[f"{n}:improve"] for n in NAMES}, {"expired"})


class FinalizeFollowsThePlan(unittest.TestCase):
    """The common comparison runs the historical batch the plan admitted; the rest is deferred, never run, and
    carried forward in the registry."""

    def test_only_the_admitted_historical_batch_runs_and_the_rest_is_carried_forward(self):
        h = Paired(self)
        old = [h.seed_incumbent(f"old{i}") for i in range(3)]  # each published, then superseded: three eligible
        h.seed_incumbent("inc")
        with flat_estimate(1300.0):  # 12000 - 1300 x (5 + k) >= 3600: one historical version
            record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        admitted = budget["contenders"]["historical_hashes"]
        self.assertEqual(len(admitted), 1)
        ran = [n for n in record["contenders"] if n.startswith("hist/")]
        self.assertEqual(ran, [f"hist/{admitted[0][:12]}"])
        deferred = {x["sha256"] for x in record["historical"] if x.get("deferred")}
        self.assertEqual(deferred, set(old) - set(admitted))
        self.assertFalse(any((h.run_dir / "final" / "runs" / f"hist-{sha[:12]}").exists() for sha in deferred))
        key = registry.key_of(h.problem, h.base)
        stored = paired.deferred_record(h.base, key)
        self.assertEqual({d["sha256"] for d in stored["deferred"]}, deferred)
        self.assertIn(admitted[0], stored["compared"])  # compared: it goes to the back of the rotation


class HeldComparisonsCompareNobody(unittest.TestCase):
    """Review P1 (21 December): a common comparison that holds before measuring anything (too few referenced
    validation cases) stamped every admitted historical hash "compared", so the rotation never offered it again. Only
    the contenders the decision actually measured are stamped; the others are carried forward as deferred."""

    def test_a_comparison_held_for_too_few_validation_cases_defers_its_historical_contenders(self):
        h = Paired(self, sets=["selection.min_ordinary=50"])  # more referenced ordinary cases than the suites hold
        old = h.seed_incumbent("old0")  # published, then superseded: an eligible historical version
        h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        paired.note_rotation(h.base, key, run="toyknap/R0", compared=[old])  # measured by an earlier comparison
        arch = archive(h, "arch0")  # awaiting qualification, never compared
        record = h.run()
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertIn("insufficient independent cases", record["outcome"]["why"])
        entrants = {f"hist/{old[:12]}", f"arch/{arch[:12]}"}
        self.assertLessEqual(entrants, set(record["contenders"]))  # both were admitted, and nothing was measured
        stored = paired.deferred_record(h.base, key)
        self.assertEqual(stored["compared"][old]["run"], "toyknap/R0")  # its earlier comparison stamp stays
        self.assertNotIn(arch, stored["compared"])
        waiting = {d["sha256"]: d for d in stored["deferred"]}
        self.assertEqual(set(waiting), {old, arch})
        for sha in (old, arch):
            self.assertIn("not measured", waiting[sha]["reason"])
            self.assertIn("insufficient validation cases", waiting[sha]["reason"])
        self.assertEqual(record["rotation"]["compared"], [])
        self.assertEqual(paired.rotation_order(stored, [old, arch]), [arch, old])  # taken first by the next plan
        with flat_estimate(1300.0):  # the next run's plan admits one historical version: the deferred archive
            budget = paired.declare_budget(h.base, h.problem, h.pin, h.tmp / "runs" / h.problem.slug / "R2")
        self.assertEqual(budget["contenders"]["historical_hashes"], [arch])
        rows = {r["sha256"]: r for r in dispositions.collect(h.base, evidence=[h.tmp])}
        self.assertEqual(rows[arch]["disposition"], "deferred", rows[arch]["why"])  # never "compared" by this hold

    def test_only_measured_contenders_are_stamped(self):
        s = Scratch(self)
        a, b = s.eligible("a"), s.eligible("b")
        historical = {"hist/a": {"sha256": a}, "hist/b": {"sha256": b}}

        def row(status: str) -> RunResult:
            return RunResult(case="v0", kind=VALIDATION, status=status, message="", objective=None, claimed=None,
                             seconds=1.0, limit=5)

        decision = {"outcome": "hold", "plan": {"hold": None}, "runs": {"hist/a": [Report([row(OK)])],
                                                                       "hist/b": [Report([row(HOST_SLEPT)])]},
                    "observed": {"hist/a": [Report([row(OK)])], "hist/b": [Report([row(HOST_SLEPT)])]}}
        out = paired.rotate_after(s.settings, s.key, "toyknap/R1", historical, ["hist/a", "hist/b"], ran=True,
                                  reductions=[], unplanned={}, decision=decision)
        self.assertEqual(out["compared"], [a])
        self.assertEqual([d["sha256"] for d in out["deferred"]], [b])
        self.assertIn("not measured", out["deferred"][0]["reason"])
        stored = paired.deferred_record(s.settings, s.key)
        self.assertEqual((list(stored["compared"]), [d["sha256"] for d in stored["deferred"]]), ([a], [b]))


if __name__ == "__main__":
    unittest.main()
