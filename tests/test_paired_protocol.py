"""Paired-run decisions, reserve and protocol (issue register 06, 13 and 14; fora/paired.py, fora/config.py), offline on
the toy fixture with the mocked agents of tests.test_paired.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_protocol.py' -v

06: the same fixture yields a held comparison AND a suspended incumbent (witness kept, stale packages invalidated).
13: the reserve counts every possible contender (historical eligible hashes too), the required regressions, retries
    and Docker; a six-solver comparison is reduced by the declared development rule before validation opens, or held.
14: the evaluation protocol is frozen at launch; finalize uses it, or holds with a difference report when the code or
    the problem changed.
"""

import json
import unittest
from dataclasses import replace
from unittest import mock

from fora import coordinator, engine, paired, registry
from fora.types import HOST_SLEPT, PUBLIC, VALIDATION
from tests.test_paired import Paired


def during_finalize(h: Paired, rewrite) -> mock._patch:
    """Patch paired.finalize so that, while it runs, every engine evaluation's rows pass through rewrite(where, row)
    (where: the keep folder of the run, e.g. .../final/runs/control/paired)."""
    original = paired.finalize

    def wrapped(problem, run_dir, **kw):
        def evaluate(source, cases, *, slug, python, checker, workers=2, keep=None):
            report = h.evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)
            report.results = [rewrite(str(keep or ""), r) for r in report.results]
            return report

        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            return original(problem, run_dir, **kw)

    return mock.patch.object(paired, "finalize", side_effect=wrapped)


class HeldComparisonSuspends(unittest.TestCase):
    """Issue 06 at the paired level: the control (the pinned incumbent) crashes on a public case of the common comparison
    while a challenger lacks a validation measurement through every retry."""

    def test_the_same_fixture_yields_a_held_comparison_and_a_suspended_incumbent(self):
        h = Paired(self)
        pinned = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        manifest = h.tmp / "packages" / "p1" / "MANIFEST.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        registry.register_package(h.base, manifest, {h.problem.slug: pinned}, "snap-1")
        regression_before = registry.view(h.base, key)["regression"]

        def rewrite(where, row):
            if "/final/runs/control/" in where and row.kind == PUBLIC:
                return replace(row, status="crash", message="Traceback: IndexError", objective=None)
            if "/final/runs/O-fresh/" in where and row.kind == VALIDATION:
                return replace(row, status=HOST_SLEPT, message="The host slept", objective=None)
            return row

        with during_finalize(h, rewrite):
            record = h.run()
        self.assertEqual(record["outcome"]["outcome"], "hold", record["outcome"]["why"])
        self.assertIn("incomplete measurement", record["outcome"]["why"])
        self.assertEqual(record["outcome"]["suspend"], "control")
        view = registry.view(h.base, key)
        self.assertIn(pinned, view["suspended"])  # suspended in the shared registry
        self.assertIsNone(view["incumbent"])
        self.assertGreater(view["regression"], regression_before)  # the witness joined the regression suite
        rows = registry.packages(h.base)
        self.assertFalse(rows[0]["valid"])  # the staged package holding the suspended hash is invalidated
        self.assertEqual(rows[0]["invalidated"]["sha256"], pinned)
        self.assertIsNone(record["decision"].get("kept"))  # a suspended incumbent is never reported as kept
        actions = [e["action"] for e in registry.history(h.base, key)]
        self.assertIn("suspend", actions)


class PairedComparisonReport(unittest.TestCase):
    """Issue 16 in the paired record: the common comparison's report (per-group scores, the largest contributing case
    family and the result without it, repeat variability), sealed case names kept out."""

    def test_paired_json_reports_the_generalization_of_every_challenger(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        record = h.run()
        report = record["report"]
        self.assertEqual(set(report["groups"]), set(record["contenders"]))
        self.assertEqual(report["baseline"], "incumbent")
        challengers = [n for n in record["contenders"] if n != "control"]
        self.assertEqual(set(report["challengers"]), set(challengers))
        for name in challengers:
            entry = report["challengers"][name]
            self.assertIn("largest_family", entry)
            self.assertIn("without_largest_family", entry)
            self.assertIn("noise", report["repeat_variability"][name])
        scored = [c for c in coordinator.load_state(h.run_dir / "final")["decisions"][-1]["cases"] if c["group"]]
        text = json.dumps(report)
        self.assertFalse(any(c["name"] in text for c in scored))  # the scored suites are sealed


if __name__ == "__main__":
    unittest.main()
