"""Plan task 14: recompute each problem key's regression and restored-case counts at launch (fora.registry
.regression_counts, `python -m fora.registry counts`, budget.json "regressions"). Read-only. The live check runs on a
DISPOSABLE COPY of the live registry whose packages.json manifests are repointed into the copy's temporary folder first
(tests.test_dry_build.disposable_copy), and is skipped when the live registry is absent.

    starter/.venv/bin/python -B -m unittest tests.test_regression_counts -v

The plan's counts (task 14): 2 Cordeau, 5 Hoffman, 4 Wang and 1 StockSim regression inputs; the original seven
restored cases are a subset. Problem names appear here, in a test, never in fora/.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import config, paired, registry
from fora.types import REGRESSION, Case
from tests.support import algo_python, toy_problem
from tests.test_dry_build import LIVE_REGISTRY, disposable_copy, live_state

PLAN = {"cordeau2006": 2, "hoffman1993": 5, "wang2019_lmts": 4, "stocksim2026": 1}
PLAN_RESTORED = 7  # "the original seven restored cases are a subset"


def snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


class Scratch:
    """A scratch registry (FORA_REGISTRY) with the toy problem's key: one restored failure and one other addition."""

    def __init__(self, test: unittest.TestCase):
        self.root = Path(tempfile.mkdtemp(prefix="fora-regcounts-"))
        test.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        env = mock.patch.dict(os.environ, {registry.ENV_VAR: str(self.root / "registry")})
        env.start()
        test.addCleanup(env.stop)
        self.settings = config.load()
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        data = json.loads(Path(self.problem.public[-1].path).read_text())
        cases = []
        for k, why in enumerate(("restored regression: reg-a failed by 0123456789ab (replay)", "A6 defeat (failed)")):
            path = self.root / f"case-{k}.json"
            path.write_text(json.dumps(dict(data, capacity=data["capacity"] + 3 + k)))
            cases.append(Case(f"reg-{k}", str(path), 5, REGRESSION, expected={"feasible": True, "why": why}))
        registry.add_regressions(self.settings, self.key, cases, why="test", actor="test")


class CountsTest(unittest.TestCase):
    def test_each_key_reports_required_restored_and_added_cases_without_writing(self):
        s = Scratch(self)
        before = snapshot(s.root / "registry")
        rows = registry.regression_counts(s.settings)
        self.assertEqual(snapshot(s.root / "registry"), before)  # read-only
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["problem"], row["key_id"]), ("toyknap", registry.key_id(s.key)))
        self.assertEqual((row["count"], row["index"], row["restored"], row["added"]), (2, 2, 1, 1))
        rows_by_name = {r["name"]: r for r in registry.regression_rows(s.settings, s.key)}  # stored as reg-<input id>
        self.assertTrue(rows_by_name[row["restored_names"][0]]["expected"]["why"].startswith("restored regression"))
        self.assertEqual(rows_by_name[row["added_names"][0]]["expected"]["why"], "A6 defeat (failed)")
        self.assertTrue(row["sealed"])
        self.assertIsNone(row["current"])  # no problem data given: the current key is not known
        found = registry.regression_counts(s.settings, ["toyknap"], problems={"toyknap": s.problem})
        self.assertTrue(found[0]["current"])
        self.assertEqual(registry.regression_counts(s.settings, ["absent"]), [])

    def test_the_cli_prints_the_counts(self):
        s = Scratch(self)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            registry.main(["counts", "--json"])
        rows = json.loads(out.getvalue())
        self.assertEqual([(r["problem"], r["count"], r["restored"]) for r in rows], [("toyknap", 2, 1)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            registry.main(["counts"])
        self.assertIn("toyknap", out.getvalue())
        self.assertIn("2 required (index 2: 1 restored, 1 other addition", out.getvalue())

    def test_a_paired_launch_records_its_problems_counts_in_budget_json(self):
        from tests import test_paired as tp

        h = tp.Paired(self)
        h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        data = json.loads(Path(h.problem.public[-1].path).read_text())
        path = h.tmp / "reg-launch.json"
        path.write_text(json.dumps(dict(data, capacity=data["capacity"] + 5)))
        registry.add_regressions(h.base, key, [Case("reg-launch", str(path), 5, REGRESSION, expected={
            "feasible": True, "why": "restored regression: reg-launch failed by abcdef012345 (test)"})], actor="test")
        _pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        found = budget["regressions"]
        self.assertEqual((found["key_id"], found["count"], found["restored"], found["added"]),
                         (registry.key_id(key), 1, 1, 0))
        self.assertEqual(json.loads((h.run_dir / paired.BUDGET).read_text())["regressions"], found)


@unittest.skipUnless((LIVE_REGISTRY / "packages.json").is_file(), "the live registry is not beside this worktree")
class LiveCopyTest(unittest.TestCase):
    """The counts at launch on a disposable copy of the live registry, against the plan's (task 14)."""

    def test_the_recomputed_counts_against_the_plans(self):
        before = live_state()
        self.addCleanup(lambda: self.assertEqual(live_state(), before, "the live registry was written"))
        tmp = disposable_copy(self)
        rows = json.loads((tmp / "registry" / registry.PACKAGES).read_text())
        self.assertTrue(all(str(r["manifest"]).startswith(str(tmp)) for r in rows))  # isolated before any use
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(tmp / "registry")}):
            settings = config.load()
            self.assertEqual(registry.location(settings), tmp / "registry")
            found = registry.regression_counts(settings)
        by = {}
        for row in found:
            by.setdefault(row["problem"], []).append(row)
        report = {slug: [(r["key_id"], r["count"], r["index"], r["restored"], r["added"], r["evidence"]) for r in rows]
                  for slug, rows in sorted(by.items())}
        print("\nregression counts on a copy of the live registry (key, required, index, restored, other, evidence):")
        for slug, rows in report.items():
            print(f"  {slug}: {rows}" + (f"  (plan: {PLAN[slug]})" if slug in PLAN else ""))
        for slug, planned in PLAN.items():
            counts = [r["count"] for r in by.get(slug, [])]
            self.assertTrue(counts, slug)
            self.assertGreaterEqual(max(counts), planned, slug)  # recomputed: additions are included, never fewer
        restored = sum(r["restored"] for r in found)
        self.assertGreaterEqual(restored, PLAN_RESTORED)
        for row in found:  # the restored cases are a subset of the required ones
            self.assertLessEqual(row["restored"], row["index"])
            self.assertLessEqual(row["index"], row["count"])
            self.assertEqual(set(row["restored_names"]) & set(row["added_names"]), set())


if __name__ == "__main__":
    unittest.main()
