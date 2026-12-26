"""Regression checks for the frozen A5 scoring confirmation."""
import contextlib
import io
import json
import unittest
from unittest import mock

from benchmarks import quality_confirmation as runner
from benchmarks.quality_draw import PROBLEMS, knobs
from fora.types import ADV_VALIDATION, VALIDATION


class ConfirmationTests(unittest.TestCase):
    def test_budget_and_cohort_are_fixed(self):
        self.assertEqual(len(PROBLEMS), 8)
        self.assertEqual(sum(len(row["sources"]) for row in PROBLEMS.values()), 34)
        for slug in PROBLEMS:
            self.assertEqual(len(knobs(slug, VALIDATION)), 4)
            self.assertEqual(len(knobs(slug, ADV_VALIDATION)), 2)
        sizes = [k["dimensions"]["customers[]"] for k in knobs("nagy2015", VALIDATION)]
        self.assertEqual(sizes, [90, 145, 199, 275])

    def test_changed_manifest_is_refused_before_scoring(self):
        with mock.patch.object(runner.audit, "digest", return_value="changed"), \
                self.assertRaisesRegex(ValueError, "manifest changed"):
            runner.compare()

    @unittest.skipUnless((runner.NEW / "comparison.json").is_file(), "Private confirmation panel unavailable")
    def test_recorded_results_reproduce_without_solver_calls(self):
        reference = json.loads(runner.REFERENCE.read_text())
        with mock.patch.object(runner, "write") as save, \
                mock.patch.object(runner.engine, "evaluate", side_effect=AssertionError("unexpected evaluation")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.compare(), 0)
        reference.pop("frozen_sha256")
        self.assertEqual(save.call_args.args[1], reference)
        totals = reference["totals"]
        self.assertEqual([totals[k] for k in ("right", "tied", "wrong", "rows", "unmeasured")], [31, 3, 9, 408, 0])
