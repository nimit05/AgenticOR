"""The line schedule of a paired track (fora/track_lines.py; fora.coordinator._Run._paired_body, develop_line,
fresh_build_boundary, repair_fresh), offline: the pure rule, then whole tracks on the toy fixture with the mocked
agents of tests/test_paired.py.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_lines.py' -v

Measured 22 December 2026: on nearly every line A3 and A4 got 0 s (negative recorded windows) because the fresh build
and the checks took the track's window. The rule: the usable incumbent line is primary and works first; every line
with a usable parent keeps a protected search window; the fresh build stops at the boundary that keeps both claims.
"""

import json
import time
import unittest
from unittest import mock

from fora import config, coordinator, track_lines
from fora.types import BudgetExceeded, Candidate
from tests.test_paired import NAMES, Paired


class RuleTests(unittest.TestCase):
    """The pure rule (fora.track_lines)."""

    def test_settings_have_defaults_and_are_clamped(self):
        self.assertEqual(track_lines.params({}), {"search_min_s": 900.0, "fresh_share": 0.3,
                                                  "version": track_lines.VERSION})
        self.assertEqual(track_lines.params({"search_min_minutes": -3, "fresh_share": 7})["search_min_s"], 0.0)
        self.assertEqual(track_lines.params({"fresh_share": 7})["fresh_share"], 1.0)
        self.assertEqual(track_lines.params({"search_min_minutes": "x", "fresh_share": None}),
                         track_lines.params({}))
        settings = config.load()  # fora.toml declares the defaults the code uses
        self.assertEqual(track_lines.params(settings.paired), track_lines.params({}))

    def test_the_incumbent_line_is_primary_whenever_it_is_active(self):
        self.assertEqual(track_lines.primary(["incumbent", "fresh"]), "incumbent")
        self.assertEqual(track_lines.primary(["fresh"]), "fresh")
        self.assertIsNone(track_lines.primary([]))
        self.assertEqual(track_lines.shares(["incumbent", "fresh"], 0.3), {"incumbent": 0.7, "fresh": 0.3})
        self.assertEqual(track_lines.shares(["fresh"], 0.3), {"fresh": 1.0})  # a line alone takes everything
        self.assertEqual(track_lines.shares(["incumbent"], 0.3), {"incumbent": 1.0})

    def test_iterations_and_calls_follow_the_shares(self):
        both = ["incumbent", "fresh"]
        self.assertEqual([track_lines.split_count(16, t, both, 0.3) for t in both], [12, 4])
        self.assertEqual([track_lines.split_count(10, t, both, 0.3) for t in both], [7, 3])
        self.assertEqual([track_lines.split_count(1, t, both, 0.0) for t in both], [1, 1])  # at least one each
        self.assertEqual(track_lines.split_count(16, "fresh", ["fresh"], 0.3), 16)
        self.assertEqual(track_lines.split_count(0, "incumbent", both, 0.3), 0)
        weights = track_lines.shares(both, 0.3)
        self.assertEqual(track_lines.portion_now(40, "incumbent", both, weights), 28)  # the fresh line keeps 12
        self.assertEqual(track_lines.portion_now(37, "fresh", ["fresh"], weights), 37)  # the last line: all that is left

    def test_the_primary_window_comes_first_and_later_claims_are_held_when_they_fit(self):
        fresh = [{"tag": "fresh", "claim_s": 1400.0, "share": 0.3}]
        plan = track_lines.window(6000.0, reserve=1200.0, search_min_s=900.0, share=0.7, later=fresh)
        # 4800 s after the reserve: 900 protected, 1400 + 900 held for the fresh line, 1600 split 0.7 / 0.3
        self.assertEqual((plan["protected_s"], plan["extra_s"], plan["window_s"]), (900.0, 1600.0, 2020.0))
        self.assertEqual((plan["later"][0]["held_s"], plan["later"][0]["protected_s"]), (2300.0, 900.0))
        self.assertEqual(plan["short_s"], 0.0)
        # tight: the fresh line's claim does not fit after the primary's protected window: nothing is held for it,
        # and the primary line keeps everything (its references and nomination never ate its own window)
        plan = track_lines.window(2600.0, reserve=1200.0, search_min_s=900.0, share=0.7, later=fresh)
        self.assertEqual(plan["window_s"], 1400.0)
        self.assertEqual(plan["later"][0]["held_s"], 0.0)
        self.assertIn("nothing held", plan["later"][0]["why"])
        # the last line takes everything left after its reserve
        self.assertEqual(track_lines.window(3000.0, reserve=500.0, search_min_s=900.0, share=0.3)["window_s"], 2500.0)
        # no time at all: a zero window, never a negative one, and the missing protection is reported
        spent = track_lines.window(100.0, reserve=500.0, search_min_s=900.0, share=1.0)
        self.assertEqual((spent["window_s"], spent["spare_s"], spent["short_s"]), (0.0, -400.0, 900.0))

    def test_claims_the_build_boundary_and_the_planner_hook(self):
        own = track_lines.claim(references_s=100, reserve_s=400, search_min_s=900, check_s=50)
        self.assertEqual(own, 1450.0)
        self.assertEqual(track_lines.build_keep(shared_s=1500, incumbent_claim_s=1400, fresh_claim_s=own), 4350.0)
        self.assertEqual(track_lines.protected_minimum_s({}, ["incumbent", "fresh"]), 1800.0)
        self.assertEqual(track_lines.protected_minimum_s({"search_min_minutes": 5}, ["fresh"]), 300.0)


class TrackTests(unittest.TestCase):
    """Whole tracks: the boundary, the order of work, the protected window and the records."""

    TIGHT = ["paired.compute_minutes=60", "paired.final_minutes=1", "paired.dev_min_minutes=30"]

    def test_a_tight_window_skips_the_fresh_build_and_the_incumbent_line_searches(self):
        """About 42 min for the tracks, while the incumbent line's claim, the fresh line's own and the shared steps
        need about 70: the fresh build stops at its boundary before C0, no in-track chain runs, and the incumbent
        line, alone, searches with at least its protected window (today: 0 s and a negative recorded window)."""
        h = Paired(self, sets=self.TIGHT)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        record = h.run()
        self.assertFalse([o for o in h.order if o[0] in ("build", "review_formulation")])  # no A2 build, no C0
        for name in NAMES:
            state = h.state(name)
            build = state["paired"]["schedule"]["build"]
            self.assertTrue(build["stopped"])
            self.assertEqual(build["before"], "C0")  # the pinned copy has its own formulation: C0 is bounded too
            self.assertGreater(build["keep_s"], build["left_s"])
            self.assertTrue(any("stopped at the boundary" in u for u in state["unresolved"]))
            events = [(e["stage"], e["event"]) for e in state["history"]]
            self.assertIn(("schedule", "fresh build bounded"), events)
            self.assertIn(("fallback", "not run"), events)  # the pinned eligible incumbent is the problem's solver
            self.assertNotIn(("fallback", "start"), events)
            self.assertNotIn(("search", "skipped"), events)
            lines = state["paired"]["lines"]
            inc, fresh = lines["incumbent"]["budget"], lines["fresh"]["budget"]
            self.assertEqual((inc["role"], inc["share"]), ("primary", 1.0))
            self.assertEqual(inc["protected_s"], 900.0)
            self.assertGreaterEqual(inc["window_s"], inc["protected_s"])
            self.assertEqual((inc["iterations"]["a3"], inc["calls_share"]["a3"]), (16, 40))  # alone: everything
            self.assertIsNone(fresh["window_s"])
            self.assertIn("stopped at the boundary", fresh["ended"])
            self.assertTrue(fresh["build_boundary"]["stopped"])
            self.assertEqual(state["paired"]["schedule"]["primary"], "incumbent")
            self.assertIn(("evolve", name, "inc"), {o[:3] for o in h.order})
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["G/incumbent", "O/incumbent"])
        accounting = record["budget"]["tracks"]["opus-author"]  # visible in paired.json
        self.assertEqual(accounting["line_budgets"]["incumbent"]["protected_s"], 900.0)
        self.assertTrue(accounting["schedule"]["build"]["stopped"])
        self.assertIn("incumbent-first", accounting["schedule"]["rule"])

    def test_the_fresh_build_resumes_when_the_incumbent_copy_proves_unusable(self):
        """The fresh build stopped for an expected incumbent line; the copy then fails its blocking check (an A6 defeat):
        the fresh line becomes primary and its build resumes in the improve phase, so the track still has a line."""
        h = Paired(self, sets=self.TIGHT)
        h.seed_incumbent("inc")
        h.values = {"opus-author-m1-h": 11.0}
        original = coordinator._Run.check_incumbent_line

        def failing(run, line):
            original(run, line)
            line.update(parent=None, why=f"{line['why']}; the incumbent copy fails blocking regression cases: not evolved")

        with mock.patch.object(coordinator._Run, "check_incumbent_line", failing):
            record = h.run()
        for name in NAMES:
            state = h.state(name)
            schedule = state["paired"]["schedule"]
            self.assertTrue(schedule["build"]["stopped"] and schedule["build"]["lifted"])
            self.assertEqual(schedule["primary"], "fresh")
            self.assertIn(("schedule", "fresh build resumed"), [(e["stage"], e["event"]) for e in state["history"]])
            builds = [o for o in h.order if o[0] == "build" and o[1] == name]
            self.assertEqual(len(builds), 1)  # built once, in the improve phase
            fresh = state["paired"]["lines"]["fresh"]
            self.assertIn("resumed", fresh["why"])
            self.assertEqual((fresh["budget"]["role"], fresh["budget"]["share"]), ("primary", 1.0))
            self.assertIn(("evolve", name, f"{name}-m1"), {o[:3] for o in h.order})
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["G/fresh", "O/fresh"])

    def test_with_room_both_lines_run_the_incumbent_first_with_its_share(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        h.run()
        for name in NAMES:
            state = h.state(name)
            build = state["paired"]["schedule"]["build"]
            self.assertFalse(build["stopped"])  # the fresh baseline was verified before its boundary: handed off
            self.assertGreater(build["build_s"], 0)
            lines = state["paired"]["lines"]
            inc, fresh = lines["incumbent"]["budget"], lines["fresh"]["budget"]
            self.assertEqual((inc["role"], fresh["role"]), ("primary", "secondary"))
            self.assertEqual(inc["held_for_later"][0]["tag"], "fresh")
            self.assertEqual(inc["held_for_later"][0]["protected_s"], 900.0)  # the fresh line's window is held too
            self.assertGreaterEqual(fresh["protected_s"], 900.0)
            evolved = [o for o in h.order if o[0] == "evolve" and o[1] == name]
            self.assertEqual([o[2] for o in evolved], ["inc", f"{name}-m1"])  # incumbent first
            # A3/A4 iterations 0.7 / 0.3 each (16 -> 12 / 4, 10 -> 7 / 3); A4 is not applicable, so A3 gets both
            self.assertEqual([o[3] for o in evolved], [12 + 7, 4 + 3])
            windows = [e["why"] for e in state["history"] if (e["stage"], e["event"]) == ("schedule", "line window")]
            self.assertTrue(windows[0].startswith("incumbent (primary, share 0.7)"))
            self.assertTrue(windows[1].startswith("fresh (secondary, share 0.3)"))

    def test_a_first_run_builds_the_fresh_line_unbounded_as_its_primary_path(self):
        h = Paired(self, sets=self.TIGHT)
        h.values = {"opus-author-m1-h": 11.0}
        record = h.run()
        for name in NAMES:
            state = h.state(name)
            schedule = state["paired"]["schedule"]
            self.assertNotIn("build", schedule)  # no incumbent line to protect: the build runs as before
            self.assertEqual(schedule["primary"], "fresh")
            fresh = state["paired"]["lines"]["fresh"]["budget"]
            self.assertEqual((fresh["role"], fresh["share"]), ("primary", 1.0))
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["G/fresh", "O/fresh"])

    def test_an_unusable_incumbent_copy_leaves_the_fresh_line_primary(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        original = coordinator._Run.check_incumbent_line

        def failing(run, line):  # the copy fails a blocking regression case: not evolved
            original(run, line)
            line.update(parent=None, why=f"{line['why']}; the incumbent copy fails blocking regression cases: not evolved")

        with mock.patch.object(coordinator._Run, "check_incumbent_line", failing):
            h.run()
        for name in NAMES:
            schedule = h.state(name)["paired"]["schedule"]
            self.assertEqual(schedule["primary"], "fresh")
            self.assertIn("no usable incumbent parent", schedule["why"])
            lines = h.state(name)["paired"]["lines"]
            self.assertEqual((lines["fresh"]["budget"]["role"], lines["fresh"]["budget"]["share"]), ("primary", 1.0))
            self.assertIn("fails blocking regression cases", lines["incumbent"]["budget"]["ended"])

    def test_the_settings_are_fixed_at_the_first_phase(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.pin, h.budget = coordinator_prepare(h)
        coordinator.baseline_phase(h.problem, h.ctx("opus-author"))
        h.sets.append("paired.search_min_minutes=2")  # an edit between the phases changes nothing in this run
        coordinator.improve_phase(h.problem, h.ctx("opus-author"))
        state = h.state("opus-author")
        self.assertEqual(state["paired"]["schedule"]["settings"]["search_min_s"], 900.0)
        self.assertEqual(state["paired"]["lines"]["incumbent"]["budget"]["search_min_s"], 900.0)


def coordinator_prepare(h: Paired):
    from fora import paired
    from tests.support import algo_python

    return paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.h = Paired(self)
        self.h.seed_incumbent("inc")
        self.h.pin, self.h.budget = coordinator_prepare(self.h)
        self.run = coordinator._Run(self.h.problem, self.h.ctx("opus-author"))

    def test_the_secondary_fresh_repair_stops_where_its_claim_begins(self):
        run = self.run
        run.ctx.budget.deadline = time.time() + 1000.0
        parent = Candidate(solver="x", origin="A2", method="m1")
        seen = []

        def repair(cand):
            seen.append(run.ctx.budget.remaining_s())
            raise BudgetExceeded("repair check: 10 s left before the release reserve, 60 s needed")

        fresh = {"tag": "fresh", "parent": parent, "why": "this track's baseline"}
        with mock.patch.object(run, "repair_failures", side_effect=repair):
            run.repair_fresh(fresh, keep=600.0)
        self.assertLess(seen[0], 401.0)  # it ran with 600 s kept for the fresh line's own claim
        self.assertIsNone(fresh["parent"])  # the line ends without a parent
        self.assertIn("does not fit before its boundary", fresh["why"])
        self.assertGreater(run.ctx.budget.remaining_s(), 990.0)  # the deadline is restored

    def test_a_stage_refused_before_the_boundary_is_a_boundary_stop_but_a_call_cap_is_not(self):
        run = self.run
        run.schedule["build"] = {"boundary": time.time() + 500.0, "keep_s": 4000.0, "stopped": False}
        self.assertIsNone(run.boundary_stop(BudgetExceeded("a2: 16 model calls used")))
        self.assertFalse(run.schedule["build"]["stopped"])
        why = run.boundary_stop(BudgetExceeded("C2: 400 s left before the release reserve, 700 s needed"))
        self.assertIn("ends without a parent", why)
        self.assertTrue(run.schedule["build"]["stopped"])  # the improve phase may resume it (resume_fresh_build)

    def test_a_primary_fresh_repair_keeps_its_old_behaviour(self):
        run = self.run
        run.ctx.budget.deadline = time.time() + 1000.0
        fresh = {"tag": "fresh", "parent": Candidate(solver="x", origin="A2", method="m1"), "why": "baseline"}
        with mock.patch.object(run, "repair_failures", side_effect=BudgetExceeded("deadline")):
            with self.assertRaises(BudgetExceeded):  # the deadline itself: the track stops, as before
                run.repair_fresh(fresh)


if __name__ == "__main__":
    unittest.main()
