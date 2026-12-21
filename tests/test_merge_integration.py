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


if __name__ == "__main__":
    unittest.main()
