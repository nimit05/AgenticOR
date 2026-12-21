"""Checks where two issue branches meet (the five-fx-* merge of 21 December 2026)."""
import json
import unittest
from unittest import mock

from fora import coordinator, dispositions, registry


class ReviewStatusFollowsThePublication(unittest.TestCase):
    """Issue 23 reads the review status of the release that authorized the bytes; issue 17 keeps that release's
    evidence in a separate publication record when identical bytes are republished."""

    def test_the_authorizing_publication_wins_over_the_original_record(self):
        original = {"info": {"provenance": {"review_status": "same-family"}}}
        latest = {"id": "p2", "info": {"provenance": {"review_status": "independent"}}}
        with mock.patch.object(registry, "record", return_value=original), \
                mock.patch.object(registry, "publication", return_value=latest):
            self.assertEqual(coordinator.release_review_status({}, {}, "a" * 64), "independent")

    def test_without_a_publication_record_the_original_record_decides(self):
        original = {"info": {"provenance": {"review_status": "same-family"}}}
        with mock.patch.object(registry, "record", return_value=original), \
                mock.patch.object(registry, "publication", return_value=None):
            self.assertEqual(coordinator.release_review_status({}, {}, "a" * 64), "same-family")
        with mock.patch.object(registry, "record", return_value={}), \
                mock.patch.object(registry, "publication", return_value=None):
            self.assertIsNone(coordinator.release_review_status({}, {}, "a" * 64))


class DeferralsReachTheDispositions(unittest.TestCase):
    """Issue 13 writes deferred.json (fora.paired.note_rotation); issue 03 reads it (dispositions.read_deferred)."""

    def test_the_budgets_record_format_is_read(self):
        sha = "b" * 64
        record = {"deferred": [{"sha256": sha, "reason": "left out by the budget plan", "run": "toy/20261221-1",
                                "time": "2026-12-21T10:00:00", "since": "2026-12-21T10:00:00", "serial": 1,
                                "first_serial": 1}],
                  "compared": {}}
        found = dispositions.read_deferred(json.loads(json.dumps(record)))
        self.assertIn(sha, found)
        self.assertEqual(found[sha].get("run"), "toy/20261221-1")


class PairedTrackReservesNoC5Time(unittest.TestCase):
    """A paired track defers C5 to the common comparison's winner and the budget plan reserved C5 and the comparison
    before the tracks' window (issue 13): the track's own development deadline must not subtract
    final_testing_minutes again (found by the 21 December smoke run: a 12.7 min window was spent at once)."""

    def run_for(self, run: dict):
        from tests.support import make_ctx
        from tests.test_coord_flow import toy_problem
        ctx = make_ctx(None, overrides={"budget": {"final_testing_minutes": 15}, "run": run})
        ctx.budget.deadline = 10_000.0
        r = coordinator._Run(toy_problem(), ctx)
        r.st["incumbent"] = {"id": "c1"}  # no rescue spare: only the C5 reserve is under test
        r.dev_deadline()
        return r, ctx.budget.deadline

    def test_a_paired_track_keeps_its_whole_window_for_development(self):
        r, deadline = self.run_for({"literature": False, "docker": False, "paired": "/tmp/pin.json"})
        self.assertEqual(r.reserve, 0.0)
        self.assertEqual(deadline, 10_000.0)

    def test_the_single_track_run_and_the_paired_final_still_reserve_c5(self):
        for run in ({"literature": False, "docker": False},
                    {"literature": False, "docker": False, "paired": "/tmp/pin.json", "paired_final": True}):
            with self.subTest(run=run):
                r, deadline = self.run_for(run)
                self.assertEqual(r.reserve, 900.0)
                self.assertEqual(deadline, 10_000.0 - 900.0)


if __name__ == "__main__":
    unittest.main()
