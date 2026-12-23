"""Issue 13: the comparison reserve can consume the entire run (fora/paired.py declare_budget, finalize, run_all),
offline: a scratch registry under a temporary root, fake coordinators, the mocked agents of tests.test_paired.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_budget.py' -v

Before dispatch the plan counts the feasible starting points per track (no eligible incumbent or a suspended pin:
fresh only) and the eligible control (never a suspended pin, a non-editable one only when it qualified), protects
[paired] dev_min_minutes and, without an eligible control, the [fallback] reserve; the historical batch is reduced by a
deterministic rotation (deferred hashes recorded in the registry's deferred.json and taken first next time), then the
reserved nominee slots down to one per author track; a plan that still does not fit is an explicit budget hold: no
track starts, and the guaranteed chain designates a solver when nothing is eligible.

Review of 22 December: the reserve is calibrated from the problem's measured finalize steps (paired.json timing, or an
older record's whole final step), the safety factor x the measured time, never above the pessimistic model; the time
check uses the same calibration and its declared reduction stays the safety net; deferred historical versions are
admitted at finalize from unused slots and spare time, in rotation order; a suspended pin's reference run is counted.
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

from fora import config, coordinator, dispositions, engine, paired, registry, selection, track_lines
from fora import run as runner
from fora.types import (HOST_SLEPT, OK, STRESS, TINY, TRAIN, VALIDATION, Budget, BudgetExceeded, Candidate, Case,
                        Context, Kit, Report, RunResult)
from tests.support import FIXTURES, algo_python, toy_problem
from tests.test_paired import ASTRA, NAMES, Paired, tagged
from tests.test_paired_archived import archive, row_of
from tests.test_paired_protocol import finalize_with, six_solvers
from tests.test_run_sched import data_with, fake_pin, paired_settings, temp_root

STOCKSIM_WINDOWS = {5: 80.5, 6: 60.9, 7: 41.2, 8: 21.6, 9: 1.9, 10: -17.7}  # minutes, the present estimator
# The tests of this module pin the comparison arithmetic (reserve, rotation, admission, hold) of the development minimum
# alone, as at 5fb0fb2; the planned track work (fora.track_lines.WORK_RULE, [paired] plan_work) has its own tests below
# (PlannedWork, ReplayOfTheFourEligibleIncumbents).
ARITHMETIC = "paired.plan_work=false"


class Scratch:
    """A scratch registry (no mocked agents): the StockSim shape of runs/stocksim2026/20261221-072414/budget.json (a
    200-minute budget, one public case with a 60 s limit, no recorded public seconds, Docker on, no regression case)."""

    def __init__(self, test: unittest.TestCase, *sets: str):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-budget-"))
        test.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.settings = config.load(overrides=coordinator.parse_sets(["run.literature=false", ARITHMETIC, *sets]))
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

    def archived(self, tag: str, *, authors: tuple = (ASTRA,)) -> str:
        """An archived candidate awaiting qualification, its authorship recorded at import; `authors` empty: unknown
        (plan task 9: diagnostic-only, it never takes a reserved slot)."""
        text = engine.compose(tagged(tag))
        provenance = {"source": f"archive {tag}"}
        if authors:
            provenance["authorship"] = registry._authorship(list(authors), [f"archive {tag}: its call records"])
        registry.import_candidate(self.settings, self.key, text.encode(), provenance=provenance)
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

    def stocksim(self, *sets: str) -> tuple[Scratch, str, list[str]]:
        s = Scratch(self, *sets)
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
        s, inc, historical = self.stocksim("paired.plan_historical=5")  # no cap: the development minimum reduces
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
        previous_deferred = []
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
        h = Paired(self, sets=[ARITHMETIC])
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
        h = Paired(self, sets=[ARITHMETIC, "paired.compute_minutes=30"])  # 30 min < the 60-minute development minimum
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
        h = Paired(self, sets=[ARITHMETIC, "paired.compute_minutes=30"])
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
                "paired.search_min_minutes=0", "fallback.reserve_minutes=0", phase_s=1.5)  # no protected window floor
        self.assertIsNone(budget["hold"])
        self.assertEqual(sorted((e["track"], e["phase"]) for e in launched), sorted((n, "baseline") for n in NAMES))
        exits = summary["problems"][0]["exit"]
        self.assertEqual({exits[f"{n}:improve"] for n in NAMES}, {"expired"})


class FinalizeFollowsThePlan(unittest.TestCase):
    """The common comparison runs the historical batch the plan admitted; without spare time at finalize the rest is
    deferred, never run, and carried forward in the registry (with spare time: AdmissionAtFinalize)."""

    def test_without_spare_time_only_the_planned_batch_runs_and_the_rest_is_carried_forward(self):
        # small protected windows (fora.track_lines): both lines of each track nominate, as the plan assumes
        h = Paired(self, sets=[ARITHMETIC, "paired.search_min_minutes=1", "data.adversary.minutes=1"])
        old = [h.seed_incumbent(f"old{i}") for i in range(3)]  # each published, then superseded: three eligible
        h.seed_incumbent("inc")
        patches = finalize_with(h, 450.0)  # 100 s per contender: the four planned ones fit, a fifth does not
        with flat_estimate(1300.0), patches[0], patches[1]:  # 12000 - 1300 x (5 + k) >= 3600: one historical version
            record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        admitted = budget["contenders"]["historical_hashes"]
        self.assertEqual(len(admitted), 1)
        self.assertEqual((len(record["contenders"]), record["reductions"]), (4, []))  # control, 2 nominees, 1 old
        ran = [n for n in record["contenders"] if n.startswith("hist/")]
        self.assertEqual(ran, [f"hist/{admitted[0][:12]}"])
        deferred = {x["sha256"] for x in record["historical"] if x.get("deferred")}
        self.assertEqual(deferred, set(old) - set(admitted))
        self.assertFalse(any((h.run_dir / "final" / "runs" / f"hist-{sha[:12]}").exists() for sha in deferred))
        check = record["time_check"]
        self.assertEqual(check["admitted"], [])
        first = budget["plan"]["deferred"][0]["sha256"]  # the rotation's first deferred hash was tried, and stopped it
        self.assertEqual(check["admission"]["stopped"]["sha256"], first)
        self.assertEqual(check["admission"]["stopped"]["need_s"], 500.0)
        self.assertEqual(check["admission"]["slots"]["nominees_reserved"], 4)  # two slots unused, no time to spare
        self.assertEqual(check["admission"]["slots"]["nominees_shortlisted"], 2)
        key = registry.key_of(h.problem, h.base)
        stored = paired.deferred_record(h.base, key)
        self.assertEqual({d["sha256"] for d in stored["deferred"]}, deferred)
        for entry in stored["deferred"]:
            self.assertIn("not admitted at finalize", entry["reason"])
        self.assertIn(admitted[0], stored["compared"])  # compared: it goes to the back of the rotation


class HeldComparisonsCompareNobody(unittest.TestCase):
    """Review P1 (21 December): a common comparison that holds before measuring anything (too few referenced
    validation cases) stamped every admitted historical hash "compared", so the rotation never offered it again. Only
    the contenders the decision actually measured are stamped; the others are carried forward as deferred."""

    def test_a_comparison_held_for_too_few_validation_cases_defers_its_historical_contenders(self):
        h = Paired(self, sets=[ARITHMETIC, "selection.min_ordinary=50"])  # more referenced ordinary cases than the suites hold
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


# ------------------------------------------------------------------------------------- calibration (22 December)


def sibling(s_or_h, run: str, record: dict, *, protocol: dict | None = None, slug: str | None = None) -> Path:
    """A past run of the same problem beside the next one: <tmp>/runs/<slug>/<run>/final/paired.json (+ protocol)."""
    slug = slug or s_or_h.problem.slug
    folder = s_or_h.tmp / "runs" / slug / run
    (folder / "final").mkdir(parents=True, exist_ok=True)
    (folder / "final" / "paired.json").write_text(json.dumps(record))
    if protocol is not None:
        (folder / "protocol.json").write_text(json.dumps(protocol))
    return folder


def timed(s, *, measured: int = 2, case_runs: int = 26, comparison_s: float = 700.0, setup_s: float = 100.0,
          c5_s: float | None = None, workers: int = 2, docker: bool = True, key_id: str | None = None,
          limits: dict | None = None, when: float = 1000.0) -> dict:
    """A paired.json written by this code (a "timing" block, paired.timing_record)."""
    return {"time": when, "contenders": ["control", "O/fresh"][:measured] or ["x"],
            "timing": {"version": paired.TIMING_VERSION, "key_id": key_id or registry.key_id(s.key),
                       "limits": ({c.name: int(c.time_limit) for c in s.problem.public} if limits is None
                                  else limits),
                       "workers": workers, "docker": docker, "contenders": measured, "measured": measured,
                       "case_runs": case_runs, "setup_s": setup_s, "comparison_s": comparison_s, "after_s": 5.0,
                       "c5": c5_s is not None, "c5_s": c5_s}}


def legacy(s, *, used: float = 857.2, contenders: int = 2, scored=(4, 2), gates: int = 10, held: bool = False,
           measured: bool = True, key_id: str | None = None, when: float = 900.0) -> tuple[dict, dict]:
    """A paired.json of 22 December (no "timing" block) and its protocol.json: the shape of
    runs/nagy2015/20261222-045427 (2 contenders, 4 + 2 scored cases, 10 gates, 2 sealed repeat cases, 857.2 s)."""
    record = {"time": when, "contenders": ["control", "O/fresh", "G/fresh", "O/incumbent", "arch/x"][:contenders],
              "time_check": {"held": held, "need_s": 2375.0},
              "head_to_head": [{"name": n, "Q": 1.07 if measured else None} for n in range(contenders)],
              "evidence": {"cases": {"scored": {"validation": scored[0], "adversarial_validation": scored[1]},
                                     "gates": gates}},
              "policy": {"repeats": 1, "repeat_cases": ["2 sealed case(s)"]},
              "budget": {"final_used_s": used}}
    protocol = {"problem": {"key_id": key_id or registry.key_id(s.key)},
                "limits": {"time_limits": {c.name: int(c.time_limit) for c in s.problem.public}, "workers": 2,
                           "docker": True}}
    return record, protocol


class CalibratedReserve(unittest.TestCase):
    """Review of 22 December: the reserve (7496-8349 s of 12000 s) was ten times what the final steps used (711-1143
    s), so A3/A4 never ran. With measured finalize steps of the same problem, key and limits the reserve is the
    safety factor x the measured time, never above the pessimistic model; without, the model as before."""

    def test_without_history_the_pessimistic_model_stands_and_the_window_is_exposed(self):
        s = Scratch(self)
        inc = s.incumbent()
        budget = s.declare(s.pin(inc))
        self.assertFalse(budget["calibration"]["used"])
        self.assertIn("no measured finalize step", budget["calibration"]["why"])
        self.assertNotIn("pessimistic_s", budget["estimate"])
        self.assertEqual(minutes(budget["tracks_window_s"]), 80.5)  # STOCKSIM_WINDOWS[5]: unchanged
        self.assertEqual(budget["tracks_window_s"], budget["tracks"][NAMES[0]]["window_s"])
        self.assertAlmostEqual(budget["tracks_window_s"] + budget["reserve_s"], 12000.0, places=0)
        self.assertTrue(budget["admission_rule"])  # declared at launch, with the rest of the plan

    def test_a_measured_finalize_step_calibrates_the_reserve_and_is_recorded(self):
        s = Scratch(self, "paired.plan_historical=5")  # no cap here: every version the calibrated reserve can hold
        historical = [s.eligible(f"old{i}") for i in range(3)] + [s.archived(f"arch{i}") for i in range(2)]
        inc = s.incumbent()
        sibling(s, "R0", timed(s, comparison_s=700.0, case_runs=26, measured=2, setup_s=100.0))
        budget = s.declare(s.pin(inc))
        cal = budget["calibration"]
        self.assertTrue(cal["used"], cal)
        self.assertEqual((cal["factor"], cal["case_runs"], cal["setup_s"], cal["c5_s"]), (1.5, 26, 100.0, None))
        self.assertAlmostEqual(cal["per_case_run_s"], 700.0 / (2 * 26), places=3)
        self.assertEqual(cal["per_contender_s"], 350.0)
        self.assertEqual([(r["run"], r["contenders"], r["per_contender_s"]) for r in cal["sources"]],
                         [(f"{s.problem.slug}/R0", 2, 350.0)])
        # Ten contenders (4 nominees, the control, all 5 historical): 1.5 x (100 + 10 x 350) + the model's C5 (980 s,
        # never measured) + the 300 s review allowance = 6680 s, below the model's 13061 s: every version is admitted.
        self.assertEqual(budget["contenders"]["total"], 10)
        self.assertEqual(sorted(budget["contenders"]["historical_hashes"]), sorted(historical))
        self.assertAlmostEqual(budget["reserve_s"], 6680.0, places=0)
        self.assertEqual(budget["estimate"]["pessimistic_s"], 13061.2)
        self.assertAlmostEqual(budget["tracks_window_s"], 12000.0 - 6680.0, places=0)
        self.assertEqual(budget["plan"]["steps"][0]["pessimistic_s"], 13061.2)

    def test_the_default_plan_reserves_one_historical_version_and_gives_the_rest_to_the_tracks(self):
        s = Scratch(self)  # [paired] plan_historical = 1
        historical = [s.eligible(f"old{i}") for i in range(3)] + [s.archived(f"arch{i}") for i in range(2)]
        inc = s.incumbent()
        sibling(s, "R0", timed(s, comparison_s=700.0, case_runs=26, measured=2, setup_s=100.0))
        budget = s.declare(s.pin(inc))
        # Six contenders (4 nominees, the control, the rotation's first version): 1.5 x (100 + 6 x 350) + 980 + 300.
        self.assertEqual((budget["contenders"]["total"], budget["contenders"]["historical"]), (6, 1))
        self.assertEqual(budget["plan"]["historical_cap"], 1)
        self.assertEqual([step["historical"] for step in budget["plan"]["steps"]], [1])  # never a larger batch
        self.assertAlmostEqual(budget["reserve_s"], 4580.0, places=0)
        self.assertAlmostEqual(budget["tracks_window_s"], 12000.0 - 4580.0, places=0)
        deferred = [d["sha256"] for d in budget["plan"]["deferred"]]
        self.assertEqual(sorted(budget["contenders"]["historical_hashes"] + deferred), sorted(historical))
        for d in budget["plan"]["deferred"]:
            self.assertIn("plan_historical", d["reason"])
            self.assertIn("admissible at finalize", d["reason"])

    def test_an_older_record_counts_its_whole_final_step(self):
        s = Scratch(self)
        inc = s.incumbent()
        record, protocol = legacy(s)  # nagy2015/20261222-045427: 857.2 s, 2 contenders, 16 cases + 2 repeats
        sibling(s, "20261222-045427", record, protocol=protocol)
        cal = s.declare(s.pin(inc))["calibration"]
        self.assertTrue(cal["used"], cal)
        self.assertEqual(cal["case_runs"], 18)
        self.assertEqual(cal["per_contender_s"], 428.6)
        self.assertIn("whole final step", cal["sources"][0]["source"])

    def test_steps_of_another_key_other_limits_or_without_a_measurement_are_skipped(self):
        s = Scratch(self)
        inc = s.incumbent()
        record, protocol = legacy(s, key_id="0" * 16)
        sibling(s, "A-key", record, protocol=protocol)
        sibling(s, "B-limits", timed(s, limits={"tiny_instance": 5}))
        record, protocol = legacy(s, held=True)
        sibling(s, "C-held", record, protocol=protocol)
        record, protocol = legacy(s, used=0.2, measured=False)  # barnhart 20261221-211051: nothing measured
        sibling(s, "D-unmeasured", record, protocol=protocol)
        sibling(s, "E-unmeasured", timed(s, measured=0, comparison_s=0.0))
        budget = s.declare(s.pin(inc))
        cal = budget["calibration"]
        self.assertFalse(cal["used"])
        reasons = {row["run"].split("/")[-1]: row["why"] for row in cal["skipped"]}
        self.assertIn("another registry key", reasons["A-key"])
        self.assertIn("other time limits", reasons["B-limits"])
        for run in ("C-held", "D-unmeasured", "E-unmeasured"):
            self.assertIn("measured no contender", reasons[run])
        self.assertEqual(minutes(budget["tracks_window_s"]), 80.5)  # the pessimistic model, as without history

    def test_the_most_recent_steps_count_the_largest_wins_and_the_model_is_the_ceiling(self):
        s = Scratch(self, "paired.calibration_runs=2")
        inc = s.incumbent()
        sibling(s, "P1", timed(s, comparison_s=400.0, when=1000.0))
        sibling(s, "P2", timed(s, comparison_s=800.0, case_runs=20, when=2000.0))
        sibling(s, "P3", timed(s, comparison_s=99999.0, when=10.0))  # the oldest: beyond calibration_runs
        cal = s.declare(s.pin(inc))["calibration"]
        self.assertEqual([r["run"].split("/")[-1] for r in cal["sources"]], ["P2", "P1"])
        self.assertAlmostEqual(cal["per_case_run_s"], 800.0 / 40, places=3)  # the largest of 400/52 and 800/40
        self.assertEqual(cal["case_runs"], 26)  # the largest case-run count
        huge = Scratch(self)
        inc = huge.incumbent()
        sibling(huge, "P1", timed(huge, comparison_s=99999.0))
        budget = huge.declare(huge.pin(inc))
        self.assertTrue(budget["calibration"]["used"])
        self.assertEqual(budget["estimate"]["seconds"], budget["estimate"]["pessimistic_s"])  # never above the model

    def test_a_measured_c5_replaces_the_model_and_the_factor_is_at_least_one(self):
        s = Scratch(self, "paired.calibration_factor=0.5")
        inc = s.incumbent()
        sibling(s, "P1", timed(s, comparison_s=520.0, case_runs=26, setup_s=0.0, c5_s=400.0))
        budget = s.declare(s.pin(inc))
        self.assertEqual(budget["calibration"]["factor"], 1.0)  # clamped: a factor below 1 is never applied
        self.assertEqual(budget["calibration"]["c5_s"], 400.0)
        self.assertEqual(budget["reserve_s"], 1.0 * (5 * 260.0 + 400.0))  # five contenders x 260 s + the measured C5
        other = Scratch(self, "run.docker=false")  # a C5 measured with Docker does not stand for one without
        inc = other.incumbent()
        sibling(other, "P1", timed(other, c5_s=400.0, docker=True, workers=1))
        cal = other.declare(other.pin(inc))["calibration"]
        self.assertIsNone(cal["c5_s"])
        self.assertEqual(cal["per_contender_s"], 175.0)  # 700 s on 1 worker, now 2: half of 350 per contender

    def test_calibration_can_be_switched_off(self):
        s = Scratch(self, "paired.calibration_runs=0")
        inc = s.incumbent()
        sibling(s, "P1", timed(s))
        budget = s.declare(s.pin(inc))
        self.assertFalse(budget["calibration"]["used"])
        self.assertIn("calibration off", budget["calibration"]["why"])


def calibrated_finalize(h: Paired, seconds_left: float, ran: set | None = None):
    """Patch paired.finalize: the deadline is `seconds_left` away when finalize starts; final_need is NOT mocked (the
    calibrated time check runs as in production). `ran` collects the contenders that ran a case."""
    return finalize_with(h, seconds_left, ran)[0]


class CalibratedTimeCheck(unittest.TestCase):
    """Finalize measures its own time (paired.json timing), the next plan calibrates from it, and the time check uses
    the launch's calibration: the declared reduction stays the safety net when the calibrated reserve turns out
    short."""

    def test_finalize_records_its_timing_and_the_next_plan_calibrates_from_it(self):
        h = Paired(self, sets=[ARITHMETIC])
        h.seed_incumbent("inc")
        record = h.run()
        timing = record["timing"]
        key = registry.key_of(h.problem, h.base)
        self.assertEqual((timing["version"], timing["key_id"], timing["workers"]), (1, registry.key_id(key), 2))
        self.assertEqual(timing["measured"], len(record["contenders"]))
        self.assertEqual(timing["case_runs"], record["time_check"]["case_runs"])
        self.assertGreater(timing["comparison_s"], 0.0)
        self.assertGreaterEqual(timing["setup_s"], 0.0)
        self.assertFalse(record["time_check"]["calibrated"])  # the first run had no history
        budget = paired.declare_budget(h.base, h.problem, h.pin, h.tmp / "runs" / h.problem.slug / "R2")
        cal = budget["calibration"]
        self.assertTrue(cal["used"], cal)
        self.assertEqual([r["run"] for r in cal["sources"]], [f"{h.problem.slug}/R1"])
        self.assertEqual(cal["sources"][0]["comparison_s"], timing["comparison_s"])
        self.assertLessEqual(budget["estimate"]["seconds"], budget["estimate"]["pessimistic_s"])

    def run_short(self, seconds_left: float | None, per_case_run_s: float = 0.5) -> tuple[Paired, dict, set, dict]:
        """six_solvers (the control, four nominees, one historical version) planned with a calibration of
        `per_case_run_s` (and a measured 20 s C5, Docker off), finalized with `seconds_left` (None: as planned)."""
        h, shas = six_solvers(self, ARITHMETIC)
        s = type("S", (), {"problem": h.problem, "key": registry.key_of(h.problem, h.base), "tmp": h.tmp})
        sibling(s, "R0", timed(s, measured=1, case_runs=10, comparison_s=10 * per_case_run_s, setup_s=0.0,
                               c5_s=20.0, docker=False))
        ran: set = set()
        if seconds_left is None:
            record = h.run()
        else:
            with calibrated_finalize(h, seconds_left, ran):
                record = h.run()
        return h, record, ran, shas

    def test_the_calibrated_need_admits_the_whole_shortlist_the_pessimistic_one_would_cut(self):
        h, record, ran, shas = self.run_short(None)
        check = record["time_check"]
        self.assertTrue(check["calibrated"])
        self.assertEqual(len(record["contenders"]), 6)
        runs = check["case_runs"]
        self.assertAlmostEqual(check["need_s"], 1.5 * 6 * 0.5 * runs + 1.5 * 20.0, places=0)  # the calibrated rule
        self.assertLess(check["need_s"], check["pessimistic_need_s"])

    def test_when_the_calibrated_reserve_is_short_the_declared_reduction_still_applies_before_validation(self):
        h, record, _, _ = self.run_short(None)  # the same fixture with time: its case runs per contender
        runs = record["time_check"]["case_runs"]
        need = {n: 1.5 * n * 0.5 * runs + 30.0 for n in range(1, 7)}  # calibrated: 1.5 x n x 0.5 s x runs + 1.5 x 20 s
        h, record, ran, shas = self.run_short(need[3] + 0.9 * (need[4] - need[3]))  # three fit, four do not
        check = record["time_check"]
        self.assertTrue(check["calibrated"])
        self.assertFalse(check["held"])
        self.assertEqual(len(record["contenders"]), 3, record["reductions"])  # the control, one nominee, the old one
        self.assertIn("control", record["contenders"])
        self.assertIn(f"hist/{shas['old'][:12]}", record["contenders"])
        self.assertEqual(len(record["reductions"]), 3)  # three nominees left, the smallest development gain first
        self.assertLessEqual(check["need_s"], check["left_s"])
        self.assertEqual(check["admitted"], [])  # a reduced shortlist has no spare time to give
        self.assertEqual(ran, {c.replace("/", "-") for c in record["contenders"]})  # dropped ones never ran
        h, record, ran, shas = self.run_short(need[2] - 5.0)  # not even the control and one challenger: held
        self.assertTrue(record["time_check"]["held"])
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertEqual(ran, set())


class SuspendedPinReference(unittest.TestCase):
    """A pinned incumbent suspended during the run is measured as a non-competing reference on the scored cases (the
    finalize branch); its one extra run, with the same repeats and retries, is counted in the time check's need."""

    def test_final_need_counts_one_scored_cases_run_with_repeats_and_retries(self):
        s = Scratch(self)  # one public case, 60 s limit: a case costs 65 s in the model
        policy = selection.Policy.from_settings(s.settings)
        args = dict(seconds={}, settings=s.settings, problem=s.problem, cases=20, repeat_cases=2, regressions=0,
                    policy=policy, workers=2)
        base = paired.final_need(["a", "b"], **args)
        with_reference = paired.final_need(["a", "b"], **args, reference_cases=14)
        runs = 14 * 65.0 / 2 + policy.repeats * 2 * 65.0 / 2
        self.assertAlmostEqual(with_reference - base, runs * (1 + paired.RETRY_SHARE * policy.retries), places=3)
        cal = {"used": True, "factor": 1.5, "per_case_run_s": 2.0, "case_runs": 22, "setup_s": 0.0, "c5_s": 10.0}
        base = paired.final_need(["a", "b"], **args, calibration=cal)
        with_reference = paired.final_need(["a", "b"], **args, calibration=cal, reference_cases=14)
        self.assertAlmostEqual(base, 1.5 * 2.0 * 2 * (20 + policy.repeats * 2) + 1.5 * 10.0, places=0)
        self.assertAlmostEqual(with_reference - base, 1.5 * 2.0 * (14 + policy.repeats * 2), places=0)

    def test_the_time_check_counts_the_reference_when_the_planned_control_was_suspended_during_the_run(self):
        h = Paired(self, sets=[ARITHMETIC])
        inc = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        calls = []
        original = paired.final_need

        def spy(labels, **kw):
            calls.append(kw.get("reference_cases"))
            return original(labels, **kw)

        with mock.patch.object(paired, "final_need", side_effect=spy):
            record = h.run(before_tracks=lambda: registry.suspend(h.base, key, inc, why="confirmed failure (test)"))
        self.assertEqual(h.budget["plan"]["control"]["count"], 1)  # planned as the control at launch
        self.assertIsNone(record["control"])  # no longer eligible at finalize
        scored = sum(record["evidence"]["cases"]["scored"].values())
        reference = record["time_check"]["reference"]
        self.assertEqual((reference["counted"], reference["cases"], reference["sha256"]), (True, scored, inc))
        self.assertTrue(calls and set(calls) == {scored})  # every need of the time check counts it
        plain = Paired(self, sets=[ARITHMETIC])  # an eligible control: no reference
        plain.seed_incumbent("inc")
        record = plain.run()
        self.assertEqual((record["time_check"]["reference"]["counted"], record["time_check"]["reference"]["cases"]),
                         (False, 0))


class ReferenceCostAndAvailability(unittest.TestCase):
    """Implementation plan task 1: one calibrated cost model admits and runs the suspended reference; a pin suspended
    at its qualification counts too; a reference that cannot run is recorded with why and its comparison marked
    unavailable; it never takes C5's time and never gates publication."""

    def test_one_calibrated_cost_model_for_admitting_and_running_the_reference(self):
        s = Scratch(self)  # one public case, 60 s limit
        policy = selection.Policy.from_settings(s.settings)
        cal = {"used": True, "factor": 1.5, "per_case_run_s": 2.0, "case_runs": 22, "setup_s": 0.0, "c5_s": 10.0}
        args = dict(seconds={}, settings=s.settings, problem=s.problem, cases=20, repeat_cases=2, regressions=0,
                    policy=policy, workers=2, calibration=cal)
        counted = paired.final_need(["a", "b"], **args, reference_cases=14) - paired.final_need(["a", "b"], **args)
        cost = paired.reference_seconds(s.settings, s.problem, measured=None, scored=14, repeat_cases=2, regressions=0,
                                        policy=policy, workers=2, calibration=cal)
        self.assertAlmostEqual(cost["reference_s"], counted, places=1)  # what the time check admitted is what runs
        self.assertAlmostEqual(cost["reference_s"], 1.5 * 2.0 * (14 + policy.repeats * 2), places=1)
        self.assertEqual(cost["c5_s"], 15.0)  # the measured C5 x the factor: the C5 the time check keeps
        self.assertTrue(cost["calibrated"])
        plain = paired.reference_seconds(s.settings, s.problem, measured=None, scored=14, repeat_cases=2,
                                         regressions=0, policy=policy, workers=2)
        self.assertFalse(plain["calibrated"])
        self.assertGreater(plain["reference_s"], cost["reference_s"])  # the pessimistic model, without measurements

    def test_a_pin_suspended_at_its_qualification_is_counted_and_measured_as_the_reference(self):
        h = Paired(self, sets=[ARITHMETIC])
        inc = h.seed_incumbent("inc")
        h.blocked = {"inc": {"tiny_instance"}}  # the pinned bytes fail a public case at qualification: suspended
        record = h.run()
        self.assertTrue(h.pin["suspended"])
        self.assertEqual(h.budget["plan"]["control"]["count"], 0)  # never planned as the control
        scored = sum(record["evidence"]["cases"]["scored"].values())
        counted = record["time_check"]["reference"]
        self.assertEqual((counted["counted"], counted["cases"], counted["sha256"]), (True, scored, inc))
        self.assertGreater(counted["seconds"]["reference_s"], 0.0)
        self.assertEqual(record["reference"]["comparison"], "measured")
        self.assertIsNone(record["reference"].get("skipped"))

    def run_unavailable(self, why: str) -> dict:
        h = Paired(self, sets=[ARITHMETIC])
        inc = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        original = paired.finalize

        def broken(problem, run_dir, **kw):
            pinned = run_dir / paired.PINNED / "solve.py"
            pinned.chmod(0o644)
            pinned.write_text(pinned.read_text() + "\n# changed after the pin\n")
            return original(problem, run_dir, **kw)

        patches = [mock.patch.object(paired, "finalize", side_effect=broken)] if why == "bytes" else \
            [mock.patch.object(paired, "reference_seconds", return_value={"reference_s": 1e9, "c5_s": 0.0,
                                                                          "calibrated": False})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        return h.run(before_tracks=lambda: registry.suspend(h.base, key, inc, why="confirmed failure (test)"))

    def test_a_reference_that_cannot_run_is_recorded_unavailable_and_never_gates_publication(self):
        for why, text in (("time", "insufficient time"), ("bytes", "pinned bytes")):
            with self.subTest(why):
                record = self.run_unavailable(why)
                reference = record["reference"]
                self.assertEqual(reference["comparison"], "unavailable", reference)
                self.assertIn(text, reference["skipped"])
                self.assertEqual(record["decision"]["reference"]["comparison"], "unavailable")
                self.assertIn(text, record["decision"]["reference"]["skipped"])
                # never a gate: the comparison's winner is still published (the no-incumbent rule) or designated
                self.assertTrue(record["decision"].get("released") or (record.get("fallback") or {}).get("tier"),
                                record["decision"])

    def test_a_reference_too_expensive_at_admission_cannot_trim_or_hold_nominees(self):
        h = Paired(self, sets=[ARITHMETIC])
        inc = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        expensive = {"reference_s": 1e9, "c5_s": 300.0, "calibrated": False}
        with mock.patch.object(paired, "reference_cost", return_value=expensive), \
                mock.patch.object(paired, "reference_seconds", return_value=expensive):
            record = h.run(before_tracks=lambda: registry.suspend(h.base, key, inc, why="confirmed failure (test)"))
        self.assertTrue(record["contenders"])
        self.assertFalse(record["time_check"]["held"])
        self.assertFalse(record["time_check"]["reference"]["counted"])
        self.assertEqual(record["reductions"], [])
        self.assertEqual(record["reference"]["comparison"], "unavailable")

    def test_a_slow_diagnostic_stops_at_the_c5_reserve_even_during_retries(self):
        h = Paired(self, sets=[ARITHMETIC])
        inc = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        cutoffs = []

        def evaluate(*args, **kwargs):
            if "/final/runs/reference/" in str(kwargs.get("keep")):
                cutoffs.append(kwargs["deadline"])
                raise BudgetExceeded("reference cutoff reached")
            return h.evaluate(*args, **kwargs)

        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            record = h.run(before_tracks=lambda: registry.suspend(h.base, key, inc, why="confirmed failure (test)"))
        check = record["time_check"]
        ref = record["reference"]
        self.assertEqual(cutoffs, [h.budget["deadline"] - check["fallback_reserve_s"] - ref["seconds"]["c5_s"]])
        self.assertEqual((ref["comparison"], ref["evidence"]), ("unavailable", selection.INSUFFICIENT))
        self.assertIn("interrupted", ref["skipped"])
        self.assertTrue(record["decision"].get("released") or (record.get("fallback") or {}).get("tier"))


class AdmissionAtFinalize(unittest.TestCase):
    """Reviewer P0 (22 December): Nagy's comparison needed 2375 s with 7374 s left, yet both deferred historical
    versions stayed out because the plan fixed before dispatch admitted none. The unused slots and spare time now go to
    the deferred versions before validation opens, in rotation order, while the comparison with each still fits."""

    def test_with_spare_time_the_deferred_versions_join_in_rotation_order_and_are_stamped_compared(self):
        h = Paired(self, sets=[ARITHMETIC])
        old = [h.seed_incumbent(f"old{i}") for i in range(3)]
        h.seed_incumbent("inc")
        with flat_estimate(1300.0):  # the plan admits one of three; finalize has hours left (the real final_need)
            record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        planned = budget["contenders"]["historical_hashes"]
        deferred = [d["sha256"] for d in budget["plan"]["deferred"]]
        self.assertEqual((len(planned), len(deferred)), (1, 2))
        check = record["time_check"]
        self.assertEqual([a["sha256"] for a in check["admitted"]], deferred)  # rotation order, every one fits
        self.assertEqual(check["admission"]["order"], [f"hist/{sha[:12]}" for sha in deferred])
        self.assertEqual(check["admission_rule"], budget["admission_rule"])
        self.assertGreater(check["admission"]["spare_s"], 0)
        names = [f"hist/{sha[:12]}" for sha in old]
        self.assertEqual(sorted(n for n in record["contenders"] if n.startswith("hist/")), sorted(names))
        for a in check["admitted"]:
            self.assertLessEqual(a["need_s"], a["left_s"])
        rows = {r["sha256"]: r for r in record["historical"] if r.get("sha256") in old}
        for sha in deferred:
            self.assertNotIn("deferred", rows[sha])
            self.assertIn("admission rule", rows[sha]["admitted"])
            self.assertEqual(rows[sha]["name"], f"hist/{sha[:12]}")
        self.assertTrue(all(row["Q"] is not None for row in record["head_to_head"]))  # measured like the others
        stored = paired.deferred_record(h.base, registry.key_of(h.problem, h.base))
        self.assertEqual(stored["deferred"], [])
        self.assertEqual(sorted(stored["compared"]), sorted(old))
        self.assertEqual(sorted(record["rotation"]["compared"]), sorted(old))
        decision = [d for d in coordinator.load_state(h.run_dir / "final")["decisions"] if d["kind"] == "paired"][-1]
        self.assertEqual(sorted(decision["historical"]), sorted(old))

    def test_the_launch_batch_is_capped_and_finalize_admits_the_rest_from_spare_time(self):
        h = Paired(self, sets=[ARITHMETIC])  # [paired] plan_historical = 1; the real cost model (no flat estimate): all three would fit
        old = [h.seed_incumbent(f"old{i}") for i in range(3)]
        h.seed_incumbent("inc")
        record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        self.assertEqual((budget["contenders"]["historical"], budget["plan"]["historical_cap"]), (1, 1))
        uncapped = paired.plan_budget(12000.0, tracks=list(NAMES), lines=budget["plan"]["lines"], control=1,
                                      historical=old, estimate=lambda n, k: {"seconds": 10.0 * n}, final_s=1200.0,
                                      dev_min_s=3600.0, fallback_s=0.0)
        self.assertEqual(uncapped["chosen"]["historical"], 3)  # without the cap the plan would have reserved all three
        deferred = [d["sha256"] for d in budget["plan"]["deferred"]]
        self.assertEqual(len(deferred), 2)
        check = record["time_check"]
        self.assertEqual([a["sha256"] for a in check["admitted"]], deferred)  # finalize admits them, in rotation order
        self.assertEqual(sorted(n for n in record["contenders"] if n.startswith("hist/")),
                         sorted(f"hist/{sha[:12]}" for sha in old))
        stored = paired.deferred_record(h.base, registry.key_of(h.problem, h.base))
        self.assertEqual((stored["deferred"], sorted(stored["compared"])), ([], sorted(old)))

    def test_admissions_stop_at_the_first_version_that_does_not_fit(self):
        # small protected windows (fora.track_lines): both lines of each track nominate, as the plan assumes
        h = Paired(self, sets=[ARITHMETIC, "paired.search_min_minutes=1", "data.adversary.minutes=1"])
        [h.seed_incumbent(f"old{i}") for i in range(3)]
        h.seed_incumbent("inc")
        patches = finalize_with(h, 550.0)  # 100 s per contender: four planned + one admitted = 500 s; six do not fit
        with flat_estimate(1300.0), patches[0], patches[1]:
            record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        first, second = [d["sha256"] for d in budget["plan"]["deferred"]]
        check = record["time_check"]
        self.assertEqual([a["sha256"] for a in check["admitted"]], [first])
        self.assertEqual(check["admission"]["stopped"]["sha256"], second)
        self.assertEqual(len(record["contenders"]), 5)
        stored = paired.deferred_record(h.base, registry.key_of(h.problem, h.base))
        self.assertEqual([d["sha256"] for d in stored["deferred"]], [second])
        self.assertIn(first, stored["compared"])

    def test_an_admitted_archived_candidate_is_qualified_and_can_win_like_a_planned_one(self):
        h = Paired(self, sets=[ARITHMETIC])
        h.seed_incumbent("inc")
        sha = archive(h, "qwin")
        h.values = {"qwin": 12.0}  # better than every other contender
        with flat_estimate(1600.0):  # 12000 - 1600 x 6 < 3600: the plan defers the archived candidate
            record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        self.assertEqual(budget["contenders"]["historical_hashes"], [])
        name = f"arch/{sha[:12]}"
        self.assertEqual([a["name"] for a in record["time_check"]["admitted"]], [name])
        self.assertEqual(record["time_check"]["admitted"][0]["kind"], "archived")
        self.assertEqual(row_of(record, sha)["outcome"], "qualified", row_of(record, sha)["why"])
        self.assertFalse([r for r in record["archived"] if r.get("outcome") == "deferred"])
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", name))
        self.assertEqual(record["decision"]["released"], name)  # C5 on the exact bytes and republication
        self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["incumbent"], sha)

    def test_a_budget_declared_before_the_rule_admits_nothing(self):
        h = Paired(self, sets=[ARITHMETIC])
        [h.seed_incumbent(f"old{i}") for i in range(3)]
        h.seed_incumbent("inc")
        # Declare the old policy at launch. Editing a dispatched budget now invalidates its evidence.
        with flat_estimate(1300.0), mock.patch.object(paired, "ADMISSION_RULE", None):
            record = h.run()
        self.assertEqual(record["time_check"]["admitted"], [])
        self.assertIn("declares no admission rule", record["time_check"]["admission"]["why"])
        self.assertEqual(sum(1 for n in record["contenders"] if n.startswith("hist/")), 1)


if __name__ == "__main__":
    unittest.main()


WORK = "paired.plan_work=true"


def observed_run(s, run: str, *, prepare_s: float, build_s: float | None, key_id: str | None = None,
                 start: float = 1_800_000_000.0) -> None:
    """An earlier paired run of the problem: pin.json under `key_id` (default: the scratch key) and both tracks'
    baseline histories (start, A1's formulation `prepare_s` later, the C2 freeze `build_s` after that)."""
    folder = s.tmp / "runs" / s.problem.slug / run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / paired.PIN).write_text(json.dumps({"key_id": key_id or registry.key_id(s.key)}))
    for k, name in enumerate(NAMES):
        history = [{"time": start, "phase": "baseline", "stage": "baseline", "event": "start"},
                   {"time": start + prepare_s - 60 * k, "phase": "baseline", "stage": "A1", "event": "formulation"}]
        if build_s is not None:
            history.append({"time": start + prepare_s - 60 * k + build_s, "phase": "baseline", "stage": "C2",
                            "event": "baseline frozen"})
        (folder / name).mkdir(exist_ok=True)
        (folder / name / "state.json").write_text(json.dumps({"history": history}))


class PlannedWork(unittest.TestCase):
    """Implementation plan task 1: the plan counts the tracks' actual work before dispatch (fora.track_lines.WORK_RULE)
    and reduces the optional history and variants before any required work; a reduced plan is explicit."""

    def stocksim(self, *sets: str) -> tuple[Scratch, str, list[str]]:
        s = Scratch(self, WORK, *sets)
        historical = [s.eligible(f"old{i}") for i in range(3)]
        return s, s.incumbent("inc"), historical

    def test_history_then_variants_then_the_secondary_fresh_line_are_reduced_never_the_control(self):
        s, inc, historical = self.stocksim("paired.plan_historical=5")
        budget = s.declare(s.pin(inc))
        work = budget["work"]
        # the StockSim shape: one public case (60 s), 3 + 2 scale TRAIN, 4 tiny (10 s), 2 sealed stress cases
        self.assertEqual(work["sources"]["cases"], {"dev": 10, "train": 5, "sealed": 2, "checks": 0})
        self.assertEqual([(t["level"], minutes(t["minimum_s"]), t["fits"]) for t in work["levels"]],
                         [("full", 171.8, False), ("variants", 141.3, False), ("incumbent", 68.2, True)])
        self.assertIsNone(budget["hold"])
        self.assertEqual(work["level"], "incumbent")
        self.assertEqual(budget["plan"]["work_level"], "incumbent")
        self.assertEqual(budget["plan"]["dev_min_s"], work["minimum_s"])
        # the comparison was reduced first: no historical version (the 5fb0fb2 rule reserved one: 60.9 min window)
        self.assertEqual({k: budget["contenders"][k] for k in ("nominees", "control", "historical")},
                         {"nominees": 4, "control": 1, "historical": 0})
        self.assertEqual(minutes(budget["tracks_window_s"]), 80.5)
        self.assertGreaterEqual(budget["tracks_window_s"], work["minimum_s"])
        lines = work["lines"]
        self.assertTrue(lines["incumbent"]["reserved"])
        self.assertEqual((lines["incumbent"]["variants"], lines["incumbent"]["search_min_s"]), (2, 900.0))
        self.assertFalse(lines["fresh"]["reserved"])
        self.assertIn("not reserved", lines["fresh"]["why"])
        self.assertTrue(any(r.startswith("fresh: not reserved") for r in work["reduced"]))
        self.assertTrue(any("2 of 5 variants" in r for r in work["reduced"]))
        self.assertEqual(work["variants_cap"], 2)
        for name in NAMES:  # both author directions get the same window and the same reserved lines
            self.assertEqual(budget["tracks"][name]["window_s"], budget["tracks_window_s"])
            self.assertEqual(budget["tracks"][name]["reserved_lines"], ["incumbent"])
            self.assertEqual(budget["tracks"][name]["starting_points"], ["incumbent", "fresh"])
        off = Scratch(self, "paired.plan_historical=5")  # the development minimum alone: one historical version
        for i in range(3):
            off.eligible(f"old{i}")
        old = off.declare(off.pin(off.incumbent("inc")))
        self.assertEqual((old["work"]["level"], old["contenders"]["historical"], minutes(old["tracks_window_s"])),
                         ("off", 1, 60.9))

    def test_with_room_the_full_work_of_both_lines_is_reserved(self):
        s, inc, _ = self.stocksim("paired.compute_minutes=400")
        budget = s.declare(s.pin(inc))
        work = budget["work"]
        self.assertEqual(work["level"], "full")
        self.assertEqual(work["reduced"], [])
        self.assertIsNone(work["variants_cap"])
        self.assertTrue(all(row["reserved"] for row in work["lines"].values()))
        self.assertEqual(work["lines"]["fresh"]["variants"], 5)  # B, two finalists, C and HC (A4 may apply)
        self.assertEqual(work["shared"]["build_s"], 1800.0)  # [paired] build_minutes: nothing observed
        self.assertEqual(work["sources"]["prepare"], "[paired] prepare_minutes")
        self.assertGreaterEqual(budget["tracks_window_s"], work["minimum_s"])
        self.assertEqual(budget["contenders"]["historical"], 1)  # the comparison was not reduced for it

    def test_observed_preparation_and_build_replace_the_allowances(self):
        s, inc, _ = self.stocksim("paired.compute_minutes=400")
        observed_run(s, "R0", prepare_s=1303.3, build_s=2483.9)  # Nagy, 22 December (opus-author)
        observed_run(s, "R00", prepare_s=1636.8, build_s=None)  # a track that never froze a baseline: preparation only
        observed_run(s, "Rx", prepare_s=9999.0, build_s=9999.0, key_id="another-key")  # another registry key: ignored
        budget = s.declare(s.pin(inc))
        work = budget["work"]
        self.assertEqual((work["observed"]["prepare_s"], work["observed"]["build_s"]), (1636.8, 2483.9))
        self.assertEqual(sorted({r["run"] for r in work["observed"]["sources"]}),
                         [f"{s.problem.slug}/R0", f"{s.problem.slug}/R00"])
        self.assertEqual((work["shared"]["prepare_s"], work["shared"]["build_s"]), (1636.8, 2483.9))
        self.assertEqual((work["sources"]["prepare"], work["sources"]["build"]), ("observed", "observed"))
        rows = paired.observe_track_work(Scratch(self, "paired.calibration_runs=1").settings, s.problem,
                                         s.tmp / "runs" / s.problem.slug / "R1", key=s.key)
        self.assertEqual(len({r["run"] for r in rows["sources"]}), 1)  # [paired] calibration_runs: the most recent

    def test_a_first_run_whose_work_does_not_fit_is_short_never_held(self):
        s = Scratch(self, WORK, "paired.compute_minutes=135")  # 64.4 min for the tracks; the work needs 98 at least
        budget = s.declare(s.pin(None))
        work = budget["work"]
        self.assertIsNone(budget["hold"])  # the development minimum (60 min) still fits: the 5fb0fb2 hold rule
        self.assertEqual(work["level"], "short")
        self.assertEqual([t["level"] for t in work["levels"]], ["full", "variants"])  # no incumbent line to protect
        self.assertTrue(work["reduced"][-1].startswith("short: the planned work"))
        self.assertEqual(budget["plan"]["dev_min_s"], 3600.0)
        held = Scratch(self, WORK, "paired.compute_minutes=30").declare(s.pin(None), run="R2")
        self.assertTrue(held["hold"])  # below the development minimum: the hold, as before


REPLAY = json.loads((FIXTURES / "paired_replay_20261222.json").read_text())


class ReplayOfTheFourEligibleIncumbents(unittest.TestCase):
    """Implementation plan task 1 acceptance: both tracks of the four eligible incumbents of 22 December with two extra
    scale cases (tests/fixtures/paired_replay_20261222.json). The previous calculation kept 108-117 minutes before the
    fresh construction against the 100 minutes every track had; now every track gets its planner window, and every
    admitted line gets its recorded opportunity (its claim with a guaranteed protected window) or an explicit reason."""

    EXPECTED_KEEP = {("barnhart2000", "opus-author"): 111.7, ("barnhart2000", "gpt-author"): 111.7,
                     ("bodur2017", "opus-author"): 108.4, ("bodur2017", "gpt-author"): 117.1,
                     ("fischetti1998", "opus-author"): 108.4, ("fischetti1998", "gpt-author"): 117.1,
                     ("nagy2015", "opus-author"): 108.4, ("nagy2015", "gpt-author"): 117.1}
    EXPECTED_LEVEL = {"barnhart2000": "full", "bodur2017": "incumbent", "fischetti1998": "incumbent",
                      "nagy2015": "incumbent"}

    def scratch(self, slug: str, spec: dict) -> tuple[Scratch, str, Path]:
        s = Scratch(self, WORK)
        toy = toy_problem()
        s.problem = replace(toy, slug=slug, public=tuple(
            replace(toy.public[k % len(toy.public)], name=f"public-{k}", time_limit=limit)
            for k, limit in enumerate(spec["public"])))
        s.key = registry.key_of(s.problem, s.settings)
        cand = Candidate(solver=tagged("inc"), origin="A2", method="m1")
        text = engine.compose(cand.solver)
        seconds = spec["incumbent_public_seconds"]
        registry.save_record(s.settings, s.key, text.encode(), info={
            "origin": "A2", "run": "old/run", **({"scores": {"public_seconds": {"public-0": seconds}}} if seconds else {})})
        sha = registry.sha256(text)
        registry.publish(s.settings, s.key, sha, expected=registry.view(s.settings, s.key)["token"], why="seeded")
        path = s.tmp / "pinned-candidate.json"
        path.write_text(json.dumps(cand.to_dict()))
        folder = s.tmp / "runs" / slug / "R0"  # the run of 22 December: its observed preparation and build
        for name, track in spec["tracks"].items():
            (folder / name).mkdir(parents=True, exist_ok=True)
            history = [{"time": 1.0e9, "phase": "baseline", "stage": "baseline", "event": "start"},
                       {"time": 1.0e9 + track["prepare_s"], "phase": "baseline", "stage": "A1", "event": "formulation"}]
            if track["build_s"] is not None:
                history.append({"time": 1.0e9 + track["prepare_s"] + track["build_s"], "phase": "baseline",
                                "stage": "C2", "event": "baseline frozen"})
            (folder / name / "state.json").write_text(json.dumps({"history": history}))
        (folder / paired.PIN).write_text(json.dumps({"key_id": registry.key_id(s.key)}))
        return s, sha, path

    def track(self, s: Scratch, name: str, spec: dict, candidate: Path, sha: str, *, seconds: float,
              work: dict | None) -> coordinator._Run:
        """The track's coordinator at its C0 (the shared preparation done), `seconds` before its deadline."""
        settings = config.load(overrides=coordinator.parse_sets(["run.literature=false"]), track=name)
        settings.root = s.tmp
        folder = s.tmp / "runs" / s.problem.slug / "R1" / name
        folder.mkdir(parents=True, exist_ok=True)
        ctx = Context(run_dir=folder, settings=settings, python=algo_python(),
                      budget=Budget(dict(settings.budget["calls"]), time.time() + seconds), memory=None,
                      log=lambda m: None, workers=2)
        run = coordinator._Run(s.problem, ctx, state=coordinator.new_state(s.problem.slug, "R1"))
        path = s.problem.public[0].path
        top = max(spec["public"])
        run.kit = Kit(invariants=[], verifier="", regression=[],
                      tiny=[Case(f"tiny-{k}", path, x, TINY) for k, x in enumerate(spec["tracks"][name]["tiny"])],
                      stress=[Case(f"stress-{k}", path, x, STRESS) for k, x in enumerate(spec["tracks"][name]["stress"])])
        run.st["cases"] = {TRAIN: [Case(f"train-{k}", path, top, TRAIN).to_dict() for k in range(REPLAY["train"])]}
        run.pin = {"sha256": sha, "editable": True, "candidate": str(candidate)}
        run._work = work or {}
        return run

    def test_every_admitted_line_gets_its_recorded_opportunity_or_an_explicit_reason(self):
        cap = 60.0 * REPLAY["coordinator_maximum_minutes"]
        for slug, spec in REPLAY["problems"].items():
            with self.subTest(slug):
                s, sha, candidate = self.scratch(slug, spec)
                window = 60.0 * spec["planner_minutes"]
                # the previous calculation (5fb0fb2): every track ended within 100 minutes; the build boundary kept more
                for name in NAMES:
                    run = self.track(s, name, spec, candidate, sha, seconds=cap, work=None)
                    before = run.build_boundary("C0")
                    self.assertEqual(minutes(before["keep_s"]), self.EXPECTED_KEEP[(slug, name)])
                    self.assertLess(before["build_s"], 0.0)  # no time at all before the fresh construction
                # now: the plan counts the work; the tracks get the planner's window (the comparison as replayed)
                with mock.patch.object(paired, "final_estimate", side_effect=lambda settings, problem, *, contenders=5,
                                       measured=None, regressions=0, historical=0: {
                                           "seconds": 12000.0 - window, "contenders": contenders,
                                           "historical": historical}):
                    budget = s.declare(s.pin(sha, candidate=str(candidate)))
                work = budget["work"]
                self.assertIsNone(budget["hold"])
                self.assertAlmostEqual(budget["tracks_window_s"], window, places=0)
                self.assertEqual(work["level"], self.EXPECTED_LEVEL[slug], work["levels"])
                self.assertGreaterEqual(window, work["minimum_s"])
                self.assertEqual(work["sources"]["prepare"], "observed")
                for tag in ("incumbent", "fresh"):  # each admitted line: reserved, or an explicit reason
                    row = work["lines"][tag]
                    self.assertTrue(row["reserved"] or (row["why"] and "not reserved" in row["why"]), (slug, tag))
                self.assertTrue(work["lines"]["incumbent"]["reserved"])
                for name in NAMES:
                    prepared = spec["tracks"][name]["prepare_s"]
                    run = self.track(s, name, spec, candidate, sha, seconds=window - prepared, work=work)
                    build = run.build_boundary("C0")  # C0 starts after the observed preparation
                    parts = build["parts"]
                    fresh_reserved = work["lines"]["fresh"]["reserved"]
                    self.assertEqual(build["plan"]["fresh_reserved"], fresh_reserved)
                    if fresh_reserved:  # its build gets at least the planned (observed) build time before its boundary
                        self.assertGreaterEqual(build["build_s"], work["shared"]["build_s"], (slug, name))
                    else:  # it builds only on what the incumbent line leaves, and says so when it stops
                        run.schedule["build"] = build
                        why = run.boundary_stop(BudgetExceeded("the boundary"))
                        self.assertIn("did not reserve it (work level incumbent", why)
                    # the incumbent line's turn after the improve phase's shared steps, the fresh line built or not:
                    # its whole protected window is granted, and a built fresh line's claim is held with its own
                    left = min(build["keep_s"], window - prepared) - parts["shared_s"] - parts["references_s"]
                    later = [{"tag": "fresh", "claim_s": parts["fresh_claim_s"] - parts["search_min_s"], "share": 0.3}] \
                        if fresh_reserved and build["build_s"] > 0 else []
                    turn = track_lines.window(left, reserve=parts["incumbent_reserve_s"], search_min_s=900.0,
                                              share=0.7 if later else 1.0, later=later)
                    self.assertTrue(turn["guaranteed"], (slug, name, turn))
                    self.assertEqual(turn["protected_s"], 900.0)
                    for hold in turn["later"]:
                        self.assertTrue(hold["guaranteed"], (slug, name, hold))

    def test_fast_public_observation_is_honoured_at_the_pre_reference_boundary(self):
        spec = REPLAY["problems"]["barnhart2000"]
        s, sha, candidate = self.scratch("barnhart2000", spec)
        for hybrid in (False, True):
            with self.subTest(hybrid=hybrid):
                run = self.track(s, NAMES[0], spec, candidate, sha, seconds=0.0, work=None)
                switches = dict(plan=hybrid, alns=hybrid, relaxation=hybrid, hybrid=hybrid)
                settings = config.load(overrides={"strategy": switches})
                settings.root = s.tmp
                run.ctx.settings = settings
                run.strategy, run.strategy_on = switches, hybrid
                # Unknown edit boundaries at launch and C0. Both lines may require all enabled variants.
                run.pin.pop("candidate")
                run._work = work = paired.track_work(
                    settings, s.problem, run.pin, {"lines": ["incumbent", "fresh"]}, measured=1.0,
                    regressions=0, observed={"prepare_s": 900, "build_s": 600}, level="full")
                with mock.patch.object(time, "time", return_value=1000.0):
                    run.ctx.budget.deadline = 1000 + work["minimum_s"] - 900
                    boundary = run.build_boundary("C0")
                self.assertEqual(boundary["build_s"], 600.0)
                for tag in ("incumbent", "fresh"):
                    self.assertEqual(boundary["parts"][tag + "_reserve_s"], work["lines"][tag]["reserve_s"])


# ------------------------------------------------------------------- plan task 9: routes of historical versions


def ledger_naming(root: Path, slug: str, sha: str, *, model: str = ASTRA) -> None:
    """Original evidence under a worktree root: a ledger version naming these bytes with the run whose call record
    shows the model that wrote them (fora.dispositions recovers authorship from it)."""
    ledger = root / "state" / "releases" / slug / "ledger.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"slug": slug, "versions": [
        {"version": "v1", "sha256": sha, "run": f"{slug}/R0", "candidate": "c0", "reviews": []}]}))
    (root / "runs" / slug / "R0").mkdir(parents=True, exist_ok=True)
    (root / "runs" / slug / "R0" / "calls.jsonl").write_text(json.dumps(
        {"time": 1.0, "role": "a2", "model": model, "answered": model}) + "\n")


class HistoricalRoutes(unittest.TestCase):
    """Plan task 9, bullet 1: before the plan reserves anything, every historical version gets ONE route (eligible,
    qualified, awaiting, diagnostic-only, ineligible; fora.dispositions.route). Missing authorship is recovered from
    original evidence first; an archived candidate whose authors stay unknown is diagnostic-only: it never takes a
    scarce reserved slot, waits with its reason and is admitted at finalize after every other waiting version."""

    def test_an_unknown_author_never_takes_the_reserved_slot_and_waits_with_its_reason(self):
        s = Scratch(self)
        anon = s.archived("anon", authors=())  # imported first: the longest-waiting one
        old = s.eligible("old")
        inc = s.incumbent()
        paired.note_rotation(s.settings, s.key, run="toyknap/R0", compared=[old])  # by rotation anon would come first
        budget = s.declare(s.pin(inc))
        self.assertEqual(budget["contenders"]["historical_hashes"], [old])
        self.assertEqual(budget["plan"]["routes"], {anon: "diagnostic-only", old: "eligible"})
        reasons = {d["sha256"]: d["reason"] for d in budget["plan"]["deferred"]}
        self.assertIn("diagnostic-only", reasons[anon])
        self.assertIn("authorship", reasons[anon])
        stored = {d["sha256"]: d for d in paired.deferred_record(s.settings, s.key)["deferred"]}
        self.assertIn("diagnostic-only", stored[anon]["reason"])  # carried forward with its reason
        self.assertEqual(budget["plan"]["recovered"][0]["status"], "unknown")  # searched first, nothing found
        alone = Scratch(self)  # alone it still takes no slot
        only = alone.archived("anon", authors=())
        budget = alone.declare(alone.pin(alone.incumbent()))
        self.assertEqual((budget["contenders"]["historical"], budget["contenders"]["historical_hashes"]), (0, []))
        self.assertEqual([d["sha256"] for d in budget["plan"]["deferred"]], [only])

    def test_missing_authorship_is_recovered_from_original_evidence_before_the_slot(self):
        s = Scratch(self)
        sha = s.archived("lost", authors=())
        ledger_naming(s.tmp, s.problem.slug, sha)
        inc = s.incumbent()
        view0 = registry.view(s.settings, s.key)
        budget = s.declare(s.pin(inc))
        self.assertEqual(budget["contenders"]["historical_hashes"], [sha])
        self.assertEqual(budget["plan"]["routes"][sha], "awaiting")
        found = budget["plan"]["recovered"][0]
        self.assertEqual((found["sha256"], found["status"], found["models"]), (sha, "recovered", [ASTRA]))
        self.assertEqual(registry.authorship(s.settings, s.key, sha)["models"], [ASTRA])  # an attachment
        self.assertEqual(registry.record(s.settings, s.key, sha)["info"]["authorship"]["status"], "unknown")
        view = registry.view(s.settings, s.key)  # an authorship record changes no standing
        for field in ("generation", "token", "incumbent", "eligible", "suspended", "awaiting", "qualified"):
            self.assertEqual(view[field], view0[field], field)
        off = Scratch(self, "paired.recover_authors=false")  # the switch: nothing attached, it waits
        sha2 = off.archived("lost", authors=())
        ledger_naming(off.tmp, off.problem.slug, sha2)
        budget = off.declare(off.pin(off.incumbent()))
        self.assertEqual((budget["contenders"]["historical_hashes"], budget["plan"]["routes"][sha2]),
                         ([], "diagnostic-only"))
        self.assertEqual(registry.authorship(off.settings, off.key, sha2)["status"], "unknown")

    def test_an_unreadable_archive_is_ineligible_and_never_offered(self):
        s = Scratch(self)
        bad = s.archived("bad")
        good = s.archived("good")
        stored = registry.record_dir(s.settings, s.key, bad) / "solve.py"
        stored.chmod(0o644)
        stored.write_text("# damaged\n")
        budget = s.declare(s.pin(s.incumbent()))
        self.assertEqual(budget["plan"]["routes"], {bad: "ineligible", good: "awaiting"})
        self.assertEqual(budget["contenders"]["historical_hashes"], [good])
        self.assertIn("ineligible", {d["sha256"]: d["reason"] for d in budget["plan"]["deferred"]}[bad])

    def test_at_finalize_a_diagnostic_only_version_is_admitted_after_every_other_waiting_one(self):
        h = Paired(self, sets=[ARITHMETIC])
        anon = archive(h, "anon", authors=())
        old = [h.seed_incumbent(f"old{i}") for i in range(2)]
        h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        paired.note_rotation(h.base, key, run="toyknap/R0", compared=old)  # by rotation anon would come first
        with flat_estimate(1300.0):  # the plan reserves one version; finalize has hours to spare
            record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        self.assertEqual(budget["plan"]["routes"][anon], "diagnostic-only")
        self.assertEqual(len(budget["contenders"]["historical_hashes"]), 1)
        self.assertNotIn(anon, budget["contenders"]["historical_hashes"])
        order = record["time_check"]["admission"]["order"]
        self.assertEqual(order[-1], f"arch/{anon[:12]}")  # after every qualifiable waiting version
        self.assertEqual(len(order), 2)
        self.assertEqual(row_of(record, anon)["outcome"], "measured only")  # measured, never qualified
        self.assertIn(anon, registry.view(h.base, key)["awaiting"])

    def test_a_duplicate_measured_under_another_name_is_stamped_compared(self):
        s = Scratch(self)
        a, dup = s.eligible("a"), s.archived("dup")
        historical = {"hist/a": {"sha256": a}}

        def row(status: str) -> RunResult:
            return RunResult(case="v0", kind=VALIDATION, status=status, message="", objective=None, claimed=None,
                             seconds=1.0, limit=5)

        reports = {"hist/a": [Report([row(OK)])], "O/fresh": [Report([row(OK)])]}
        decision = {"outcome": "keep", "plan": {"hold": None}, "runs": reports, "observed": reports}
        out = paired.rotate_after(s.settings, s.key, "toyknap/R1", historical, ["hist/a", "O/fresh"], ran=True,
                                  reductions=[], unplanned={}, decision=decision, duplicates={dup: "O/fresh"})
        self.assertEqual(out["compared"], [a, dup])  # its bytes were measured as the nominee's
        self.assertEqual(sorted(paired.deferred_record(s.settings, s.key)["compared"]), sorted([a, dup]))
        unmeasured = paired.rotate_after(s.settings, s.key, "toyknap/R2", {}, [], ran=True, reductions=[],
                                         unplanned={}, decision={"runs": {}, "observed": {}},
                                         duplicates={dup: "G/fresh"})
        self.assertEqual(unmeasured["compared"], [])  # a contender that measured nothing stamps nothing


# --------------------------------------------- plan task 9: a fair route back for a reproducibly repaired release


def repaired_release(s: Scratch, tag: str = "big", *, also_infeasible: bool = False) -> tuple[str, str]:
    """A RELEASE (published, then suspended) whose only recorded failure is an answer over the 16 MiB limit under the
    spaced legacy-2 loader, and its recomposition with the compact loader (registry.requalify_loader): (original, new).
    `also_infeasible`: a second, infeasible failure too (no longer solely the framework's serialization)."""
    cand = Candidate(solver=tagged(tag), origin="A2", method="m1")
    text = engine.compose(cand.solver, None, loader="legacy-2")
    seed = s.tmp / "seed" / tag
    seed.mkdir(parents=True, exist_ok=True)
    (seed / "candidate.json").write_text(json.dumps(cand.to_dict()))
    registry.save_record(s.settings, s.key, text.encode(), parent={"candidate.json": seed / "candidate.json"},
                         info={"origin": "A2", "candidate": cand.id, "run": "old/run",
                               "authorship": registry._authorship(["claude-opus-5-5"], ["its review binding"])})
    sha = registry.sha256(text)
    registry.publish(s.settings, s.key, sha, expected=registry.view(s.settings, s.key)["token"], why="released")
    witnesses = []
    for k, status in enumerate(["too_large", *(["infeasible"] if also_infeasible else [])]):
        data = json.loads(Path(s.problem.public[-1].path).read_text())
        path = s.tmp / "cases" / f"{tag}-{k}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(data, capacity=data["capacity"] + 11 + k)))
        witnesses.append(Case(f"adv-{tag}-{k}", str(path), 5, "regression", expected={"feasible": True}).to_dict()
                         | {"failure": {"status": status, "output": {"bytes": 20709117 if status == "too_large" else 9}}})
    registry.suspend(s.settings, s.key, sha, why="a confirmed failure", witnesses=witnesses, actor="test")
    rows = {r["sha256"]: r for r in registry.requalify_loader(s.settings, s.key)}
    return sha, rows[sha]["new_sha256"]


class RepairedReleaseSlot(unittest.TestCase):
    """Plan task 9, bullet 2 and its acceptance: a one-slot rotation with five histories, a duplicate, an unknown
    author and a repaired prior release. The repaired release (a previous incumbent that failed solely on the
    framework's serialization, recomposed reproducibly) takes a PREDECLARED slot first; the rotation keeps its own slot
    for the others, covers each of them in turn, repeatably; the unknown author never takes a slot."""

    def backlog(self, *sets: str) -> tuple[Scratch, dict]:
        s = Scratch(self, *sets)
        big, new = repaired_release(s)
        h = {"big": big, "new": new}
        h |= {f"old{i}": s.eligible(f"old{i}") for i in range(3)}
        h |= {f"arch{i}": s.archived(f"arch{i}") for i in range(2)}
        again = registry.import_candidate(s.settings, s.key, engine.compose(tagged("arch0")).encode(), provenance={
            "source": "another archive", "authorship": registry._authorship([ASTRA], ["its call records"])})
        self.assertEqual(again["disposition"], "duplicate")  # the same bytes from a second source: one entry
        h["anon"] = s.archived("anon", authors=())
        h["inc"] = s.incumbent()
        twin = registry.import_candidate(s.settings, s.key, engine.compose(tagged("inc")).encode(),
                                         provenance={"source": "a copy of the incumbent"})
        self.assertEqual(twin["status"], "incumbent")  # a duplicate of the control is never a historical version
        return s, h

    def test_the_repaired_release_takes_its_slot_first_and_the_rotation_covers_every_other_version(self):
        s, h = self.backlog()
        five = {h[k] for k in ("old0", "old1", "old2", "arch0", "arch1")}
        check = registry.repaired_release(s.settings, s.key, h["new"])
        self.assertTrue(check["repaired"], check["why"])
        self.assertEqual((check["original"], check["released"]["action"]), (h["big"], "publish"))
        batches, view0 = [], registry.view(s.settings, s.key)
        with flat_estimate(1000.0):  # room for two historical versions: the repaired slot and the rotation's one
            for run in range(6):
                budget = s.declare(s.pin(h["inc"]), run=f"R{run}")
                batch = budget["contenders"]["historical_hashes"]
                plan = budget["plan"]
                self.assertEqual(sorted(plan["routes"]), sorted(five | {h["new"], h["anon"]}))  # each once
                self.assertEqual(plan["routes"][h["anon"]], "diagnostic-only")
                self.assertNotIn(h["anon"], batch)
                self.assertIn("diagnostic-only", {d["sha256"]: d["reason"] for d in plan["deferred"]}[h["anon"]])
                if run == 0:
                    self.assertEqual(plan["repaired"]["hashes"], [h["new"]])
                    self.assertEqual(batch[0], h["new"])  # the predeclared slot, before the rotation's
                    self.assertEqual(len(batch), 2)
                    self.assertEqual(plan["repaired"]["evidence"][h["new"]]["original"], h["big"])
                else:  # compared once: from then on it rotates like the others
                    self.assertEqual(plan["repaired"]["hashes"], [])
                    self.assertEqual(len(batch), 1)
                paired.note_rotation(s.settings, s.key, run=f"toyknap/R{run}", compared=batch)
                batches.append(batch)
        seen = [sha for batch in batches[:5] for sha in batch]
        self.assertEqual(sorted(seen), sorted(five | {h["new"]}))  # eventual coverage: each once in five runs
        self.assertEqual(batches[5], [h["new"]])  # then the least recently compared again
        view = registry.view(s.settings, s.key)  # planning changed no standing
        for field in ("generation", "token", "incumbent", "eligible", "suspended", "awaiting", "qualified"):
            self.assertEqual(view[field], view0[field], field)
        self.assertIn(h["big"], view["suspended"])
        self.assertNotIn(h["new"], view["eligible"])  # a recomposition alone never restores eligibility
        rows = {r["sha256"]: r for r in dispositions.collect(s.settings, evidence=[s.tmp])}
        self.assertEqual({k: rows[h[k]]["route"] for k in ("new", "arch0", "arch1", "anon")},
                         {"new": "awaiting", "arch0": "awaiting", "arch1": "awaiting", "anon": "diagnostic-only"})
        self.assertEqual(dispositions.route(s.settings, s.key, h["big"])["route"], "suspended")  # the original release
        other, h2 = self.backlog()  # repeatable: the same registry gives the same first plan
        with flat_estimate(1000.0):
            self.assertEqual(other.declare(other.pin(h2["inc"]))["contenders"]["historical_hashes"], batches[0])

    def test_when_one_historical_version_fits_the_repaired_release_keeps_it_and_the_rotation_waits(self):
        s, h = self.backlog()
        with flat_estimate(1300.0):  # 12000 - 1300 x (5 + k) >= 3600: one historical version
            budget = s.declare(s.pin(h["inc"]))
        self.assertEqual(budget["contenders"]["historical_hashes"], [h["new"]])
        self.assertEqual(budget["plan"]["repaired"]["slots"], 1)
        self.assertEqual(budget["plan"]["historical_cap"], 1)  # the rotation's own cap is unchanged
        reasons = {d["sha256"]: d["reason"] for d in budget["plan"]["deferred"]}
        self.assertIn("plan_historical", reasons[h["old2"]])  # the rotation's first waits, admissible at finalize

    def test_only_a_reproducible_repair_of_a_release_that_failed_solely_on_serialization_is_prioritized(self):
        s = Scratch(self)
        _, mixed = repaired_release(s, "mixed", also_infeasible=True)
        found = registry.repaired_release(s.settings, s.key, mixed)  # recomposed, but an infeasible failure as well
        self.assertFalse(found["repaired"])
        self.assertIn("did not fail solely", found["why"])
        legacy = "def generate_cuts(instance):\n    return []\n\n" + tagged("legacy").rstrip()
        from fora import wrappers

        text = legacy + wrappers.STARTER_DATA_LOADER
        registry.import_candidate(s.settings, s.key, text.encode(), provenance={
            "source": "an archive", "authorship": registry._authorship([ASTRA], ["its call records"])})
        sha = registry.sha256(text)
        data = json.loads(Path(s.problem.public[-1].path).read_text())
        path = s.tmp / "cases" / "legacy.json"
        path.write_text(json.dumps(dict(data, capacity=data["capacity"] + 99)))
        registry.suspend(s.settings, s.key, sha, why="too large", actor="test", witnesses=[
            Case("adv-legacy", str(path), 5, "regression", expected={"feasible": True}).to_dict()
            | {"failure": {"status": "too_large", "output": {"bytes": 20709117}}}])
        new = {r["sha256"]: r for r in registry.requalify_loader(s.settings, s.key)}[sha]["new_sha256"]
        found = registry.repaired_release(s.settings, s.key, new)
        self.assertFalse(found["repaired"])  # recomposed exactly, but its original was never a release
        self.assertIn("never released", found["why"])
        self.assertFalse(registry.repaired_release(s.settings, s.key, sha)["repaired"])  # not a recomposition
        budget = s.declare(s.pin(s.incumbent()))
        self.assertEqual((budget["plan"]["repaired"]["hashes"], budget["plan"]["routes"][new]), ([], "awaiting"))
