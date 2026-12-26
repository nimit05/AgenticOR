"""Offline scoring confirmation. No model, solver, portal or registry writes."""
import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from fora import panel_audit as audit
from fora.types import CHECKER_ERROR, CRASH, OK, TIMEOUT, VALIDATION, Case, Report, RunResult
from tests.support import ROOT


def profile(value):
    return {"matched_mean": value, "per_case": {"case": {"matched": value}}}


class RankingTests(unittest.TestCase):
    def test_portal_gap_is_inclusive_local_tie_is_inclusive(self):
        portal = {"a": Decimal("1.0"), "b": Decimal(".9996"), "c": Decimal(".9997")}
        stats, pairs = audit.compare({"a": profile(1), "b": profile(.9998), "c": profile(.9999)}, portal)
        self.assertEqual(pairs, {("a", "b"): "tied"})
        self.assertEqual(stats["top"], "mixed")
        self.assertEqual(stats["no_lead"], 1)

    def test_top_band_must_contain_only_portal_winners(self):
        portal = {"a": Decimal("1"), "b": Decimal("1"), "c": Decimal(".99")}
        local = {"a": profile(.99), "b": profile(.99), "c": profile(.98)}
        self.assertEqual(audit.compare(local, portal)[0]["top"], "best")
        local["c"] = profile(1)
        stats, _ = audit.compare(local, portal)
        self.assertEqual((stats["top"], stats["wrong"], stats["no_lead"]), ("miss", 2, 2))
        with self.assertRaises(ValueError):
            audit.compare({"a": profile(1)}, portal)

    def test_ties_remain_in_denominator_and_unknowns_cannot_pass(self):
        totals = dict(right=28, wrong=0, tied=15, unmeasured=0)
        self.assertEqual(audit.verdict(totals), "pass")
        self.assertEqual(audit.verdict(totals | dict(right=27, tied=16)), "fail")
        self.assertEqual(audit.verdict(totals | dict(tied=14)), "incomplete")
        self.assertEqual(audit.verdict(totals | dict(unmeasured=1)), "incomplete")


class EvidenceTests(unittest.TestCase):
    def test_unknown_is_not_a_solver_failure_and_missing_is_not_a_tie(self):
        cases = {"x": Case("x", "", 60, VALIDATION)}
        row = RunResult("x", VALIDATION, CHECKER_ERROR, "", None, None, 1, 60)
        self.assertEqual(audit.validate(Report([row]), cases), ["x"])
        self.assertEqual(audit.validate(Report([replace(row, status=CRASH)]), cases), [])
        self.assertEqual(audit.validate(Report([replace(row, status=TIMEOUT)]), cases), [])
        for rows in ([], [row, row], [replace(row, limit=30)], [replace(row, case="y")],
                     [replace(row, status=OK, objective=1, checked=True)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit.validate(Report(rows), cases)

    def test_reused_inputs_and_incomplete_solver_panels_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            side = folder / "verify-gpt"
            side.mkdir()
            path = folder / "input.json"
            path.write_text("{}")
            case = Case("one", str(path), 60, VALIDATION,
                        expected={"witness": str(path), "feasible": True, "witness_objective": 1})
            (side / "validation.json").write_text(json.dumps({"cases": [case.to_dict()]}))
            seen = set()
            audit.load_cases(folder, seen, {})
            with self.assertRaisesRegex(ValueError, "repeated input"):
                audit.load_cases(folder, seen, {})
            with self.assertRaisesRegex(ValueError, "solver IDs"):
                audit.panel(folder, ["a" * 64], set(), None)

    @unittest.skipUnless((ROOT / "state/scoring-20261226").is_dir(), "December scoring archive unavailable")
    def test_replay_saved_draws(self):
        result = audit.audit(ROOT / "state/scoring-20261226")
        for draw, counts in [("out", (18, 6, 19, 107, 106, 454, 4, 12)), ("out-mid", (20, 13, 10, 94, 94, 400, 0, 14))]:
            fields = ("right", "tied", "wrong", "cases", "used", "rows", "unmeasured", "no_lead")
            self.assertEqual(tuple(result[draw]["totals"][k] for k in fields), counts)
            self.assertEqual(result[draw]["top"], {"best": 3, "mixed": 3, "miss": 2})
        self.assertEqual(result["confirmation"], "fail")


if __name__ == "__main__":
    unittest.main()
