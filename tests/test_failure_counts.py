"""Issue 21 (register of 21 December 2026): the fallback ranking counts DISTINCT confirmed failures, one per solver
hash, checker version and canonical input. Suspension, record defects and unmeasured cases are tracked apart (they
are disclosed, never counted); a migration backfills the failures a paired pin recorded only in its pin.json.
Offline: no model, no Docker, no solver run. A temporary registry per test (FORA_REGISTRY is unset by tests/).

    starter/.venv/bin/python -B -m unittest tests.test_failure_counts -v
"""

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from fora import fallback, registry
from fora.types import CRASH, INFEASIBLE, OK, PUBLIC, REGRESSION, Case, Report, RunResult
from tests.support import toy_problem
from tests.test_registry_submission import settings_at


def knap(capacity: int, weights: list[int], values: list[int]) -> dict:
    return {"capacity": capacity, "items": [{"id": i, "weight": w, "value": v}
                                            for i, (w, v) in enumerate(zip(weights, values))]}


A = knap(7, [3, 4, 5], [5, 6, 9])
B = knap(9, [5, 5, 4], [7, 8, 3])
C = knap(11, [6, 5, 4], [9, 7, 6])


def old_formula(settings, key, sha: str) -> int:
    """What fora.fallback.record_row counted before issue 21: record defects + failure records + the suspension."""
    entry = registry.record(settings, key, sha) or {}
    return (len(entry.get("defects") or []) + len(registry.failures(settings, key, sha))
            + (1 if sha in registry.view(settings, key)["suspended"] else 0))


def tree(folder: Path) -> dict[str, str]:
    """Every file under a folder and the hash of its bytes (a dry run must change none)."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file() and p.name != ".lock"}


class Fixture:
    """A temporary registry for the toy problem, its regression inputs and recorded hashes."""

    def __init__(self, root: Path):
        self.root = root
        self.settings = settings_at(root / "worktree")
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.inputs = root / "inputs"
        self.inputs.mkdir(parents=True)

    def case(self, name: str, data: dict | None, *, text: str | None = None, kind: str = REGRESSION) -> Case:
        path = self.inputs / f"{name}.json"
        path.write_text(text if text is not None else json.dumps(data))
        witness = self.inputs / f"{name}.witness.json"
        witness.write_text(json.dumps({"objective_value": 1.0, "chosen": [0]}))
        return Case(name, str(path), 5, kind, expected={"feasible": True, "witness": str(witness),
                                                        "witness_objective": 1.0})

    def record(self, label: str, *, defects: list | None = None) -> str:
        text = f"# solver {label}\nprint('{label}')\n"
        registry.save_record(self.settings, self.key, text.encode(), info={"origin": "A2", "candidate": label},
                             evidence={"release.json": {"public": {"tiny_instance": 10.0}, "docker": {"status": "pass"}}},
                             defects=defects)
        return registry.sha256(text)

    def rows(self) -> list[dict]:
        return registry.regression_rows(self.settings, self.key)

    def row_of(self, source: str) -> dict:
        return next(r for r in self.rows() if r.get("source") == source)

    def row_count(self, sha: str) -> int:
        return fallback.record_row(self.settings, self.key, sha)["blocking_count"]


class DistinctCountTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-failcount-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.f = Fixture(self.tmp)
        self.settings, self.key = self.f.settings, self.f.key
        self.a, self.b, self.c = self.f.case("block-a", A), self.f.case("block-b", B), self.f.case("block-c", C)

    def test_two_failures_a_defect_and_a_suspension_count_two(self):
        defect = {"source": "repair", "failing": ["block-a", "block-b"], "owner": "A1/A2", "time": 1.0}
        sha = self.f.record("challenger", defects=[defect])
        registry.add_regressions(self.settings, self.key, [self.a, self.b], failed_by=sha, why="repair failed",
                                 actor="test")
        registry.suspend(self.settings, self.key, sha, why="unresolved blocking failures", actor="test")
        self.assertEqual(old_formula(self.settings, self.key, sha), 4)
        row = fallback.record_row(self.settings, self.key, sha)
        self.assertEqual(row["blocking_count"], 2)  # the two failed inputs; the defect and the suspension add nothing
        self.assertEqual(len(row["blocking"]), 2)
        self.assertTrue(all("restored regression case" in b for b in row["blocking"]))
        self.assertEqual(sorted(len(f["cases"]) for f in row["failures"]), [1, 1])
        self.assertEqual({f["checker"] for f in row["failures"]}, {self.key["checker"]})
        self.assertEqual(row["suspended"], "unresolved blocking failures")
        self.assertEqual(len(row["defects"]), 1)
        self.assertEqual(sorted(row["regression_measured"]), sorted(r["name"] for r in self.f.rows()))
        self.assertEqual(row["regression_unmeasured"], [])
        # still disclosed in the fallback flags
        self.assertIn("suspended: unresolved blocking failures", row["unresolved"])
        self.assertTrue(any("defect" in u and "block-a" in u for u in row["unresolved"]))

    def test_replaying_or_renaming_a_recorded_failure_leaves_the_counts_unchanged(self):
        sha = self.f.record("v")
        registry.add_regressions(self.settings, self.key, [self.a, self.b], failed_by=sha, why="replay", actor="test")
        self.assertEqual(self.f.row_count(sha), 2)
        for row in self.f.rows():  # every new failure names its input and checker version
            entry = row["failed_by"][0]
            self.assertEqual((entry["canonical"], entry["checker"]), (row["canonical"], self.key["checker"]))
        again = registry.add_regressions(self.settings, self.key, [self.a, self.b], failed_by=sha, why="replay 2",
                                         actor="test")
        renamed = self.f.case("block-a-renamed", None, text=json.dumps({"items": A["items"], "capacity": 7}, indent=1))
        copy = registry.add_regressions(self.settings, self.key, [renamed], failed_by=sha, why="renamed", actor="t")
        self.assertEqual((again["added"], again["noted"], copy["added"], copy["noted"]), ([], [], [], []))
        self.assertEqual(sum(len(r["failed_by"]) for r in self.f.rows()), 2)
        self.assertEqual(self.f.row_count(sha), 2)
        self.assertEqual({(f["canonical"], f["checker"]) for f in registry.failures(self.settings, self.key, sha)},
                         {(r["canonical"], self.key["checker"]) for r in self.f.rows()})
        # entries written before issue 21 (no canonical, no checker; and a duplicate under another name, as a
        # hand-merged record could hold) still count once and still deduplicate a new report
        index = registry.home(self.settings, self.key) / "regression" / "cases.json"
        rows = json.loads(index.read_text())
        for row in rows:
            row["failed_by"] = [{k: v for k, v in e.items() if k not in ("canonical", "checker")}
                                for e in row["failed_by"]]
        rows[0]["failed_by"].append(dict(rows[0]["failed_by"][0], case="an-old-name"))
        index.write_text(json.dumps(rows))
        self.assertEqual(self.f.row_count(sha), 2)
        merged = next(f for f in fallback.record_row(self.settings, self.key, sha)["failures"]
                      if f["name"] == rows[0]["name"])
        self.assertIn("an-old-name", merged["cases"])
        registry.add_regressions(self.settings, self.key, [self.a, self.b], failed_by=sha, why="replay 3", actor="t")
        self.assertEqual(sum(len(r["failed_by"]) for r in self.f.rows()), 3)
        # a failure that carries its captured detail keeps it on the entry (not on the shared row)
        other = self.f.record("other")
        item = self.a.to_dict() | {"failure": {"status": "infeasible", "message": "capacity exceeded", "exit_code": 0}}
        registry.add_regressions(self.settings, self.key, [item], failed_by=other, why="pin", actor="test")
        found = registry.failures(self.settings, self.key, other)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["detail"]["message"], "capacity exceeded")
        self.assertNotIn("failure", self.f.row_of("block-a"))
        self.assertEqual(self.f.row_count(other), 1)

    def test_a_suspension_alone_counts_zero_and_is_still_disclosed(self):
        defect = {"source": "repair", "failing": ["block-z"], "owner": "A1/A2", "time": 1.0}
        sha = self.f.record("submitted", defects=[defect])
        registry.add_regressions(self.settings, self.key, [self.a], why="restored", actor="test")  # nobody failed it
        registry.suspend(self.settings, self.key, sha, why="paired-run qualification failed on ['reg-x']", actor="t")
        self.assertEqual(old_formula(self.settings, self.key, sha), 2)
        row = fallback.record_row(self.settings, self.key, sha)
        self.assertEqual((row["blocking_count"], row["failures"], row["blocking"]), (0, [], []))
        self.assertEqual(row["regression_unmeasured"], [self.f.rows()[0]["name"]])
        self.assertIn("suspended: paired-run qualification failed on ['reg-x']", row["unresolved"])
        self.assertTrue(any("block-z" in u for u in row["unresolved"]))
        self.assertTrue(any("without a recorded outcome" in u for u in row["unresolved"]))
        # the registry designation (and so the package manifest) carries the same disclosure
        fallback.designate(self.settings, self.key, fallback.rank([row])[0], why="test")
        designated = registry.fallback(self.settings, self.key)
        self.assertIn("suspended: paired-run qualification failed on ['reg-x']", designated["unresolved"])
        self.assertTrue(any("block-z" in u for u in designated["unresolved"]))

    def test_rows_measured_in_a_run_count_the_same_input_once(self):
        """A kit case and a registry case with the same content under different names fail once."""
        kit = self.f.case("block-kit-a", A)
        reg = self.f.case("reg-0123456789ab", None, text=json.dumps({"items": A["items"], "capacity": 7}))
        public = Case("tiny_instance", self.f.problem.public[0].path, 10, PUBLIC)

        def result(case: Case, status: str) -> RunResult:
            return RunResult(case=case.name, kind=case.kind, status=status, message="", objective=None if status != OK
                             else 10.0, claimed=None, seconds=1.0, limit=case.time_limit)

        runs = [Report([result(public, OK), result(kit, INFEASIBLE), result(reg, INFEASIBLE), result(self.b, CRASH)])]
        row = fallback.row_of("x", runs, [public, kit, reg, self.b], direction="maximize")
        self.assertEqual(row["blocking_count"], 2)
        self.assertEqual(row["blocking_regression"], 2)
        self.assertEqual(sorted(row["blocking"]), ["block-b", "block-kit-a", "reg-0123456789ab"])  # names kept

    def test_records_covering_different_tests_prefer_the_matched_failures(self):
        registry.add_regressions(self.settings, self.key, [self.a, self.b, self.c], why="restored", actor="test")
        names = {r["source"]: r["name"] for r in self.f.rows()}
        wide = self.f.record("wide")  # replayed on all three: fails a and b, passes c
        registry.add_regressions(self.settings, self.key, [self.a, self.b], failed_by=wide, why="replay", actor="t")
        registry.attach(self.settings, self.key, wide, "replay", {
            "sha256": wide, "ok": False, "failed": [names["block-a"], names["block-b"]], "unmeasured": [],
            "rows": [{"case": names[n], "kind": "regression", "status": s, "measured": True}
                     for n, s in (("block-a", "infeasible"), ("block-b", "infeasible"), ("block-c", "ok"))]})
        narrow = self.f.record("narrow")  # only ever run on c, which it fails
        registry.add_regressions(self.settings, self.key, [self.c], failed_by=narrow, why="pin", actor="t")
        ranked = fallback.rank_records(self.settings, self.key)
        by = {r["sha256"]: r for r in ranked}
        self.assertEqual((by[wide]["blocking_count"], by[narrow]["blocking_count"]), (2, 1))
        self.assertEqual((by[wide]["matched_failures"], by[narrow]["matched_failures"]), (0, 1))  # on c only
        self.assertEqual(sorted(by[narrow]["regression_unmeasured"]), sorted([names["block-a"], names["block-b"]]))
        self.assertEqual([r["sha256"] for r in ranked], [wide, narrow])
        for row in ranked:
            self.assertTrue(any("different test sets" in n and "fora.failures replay" in n for n in row["notes"]))
            self.assertTrue(any("different test sets" in u for u in row["unresolved"]))


class BackfillTests(unittest.TestCase):
    """The register's table shape (Hoffman): the submitted hash was suspended by a paired pin that kept its three
    failed regression cases only in pin.json; the rejected challenger has three failures, a defect and a suspension.
    Recorded blockers 1 and 5 before; 3 and 3 distinct failures after the backfill."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-backfill-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.f = Fixture(self.tmp)
        self.settings, self.key = self.f.settings, self.f.key
        cases = [self.f.case(n, d) for n, d in (("block-a", A), ("block-b", B), ("block-c", C))]
        defect = {"source": "repair", "failing": [c.name for c in cases], "owner": "A1/A2", "time": 1.0}
        self.challenger = self.f.record("challenger", defects=[defect])
        self.submitted = self.f.record("submitted")
        registry.add_regressions(self.settings, self.key, cases, failed_by=self.challenger, why="migrated", actor="m")
        registry.suspend(self.settings, self.key, self.challenger, why="migrated: unresolved", actor="migration")
        names = sorted(r["name"] for r in self.f.rows())
        registry.suspend(self.settings, self.key, self.submitted, why=f"paired-run qualification failed on {names}",
                         actor="paired toyknap/r9")
        # entries written before issue 21 carry no canonical input and no checker version
        index = registry.home(self.settings, self.key) / "regression" / "cases.json"
        rows = json.loads(index.read_text())
        for row in rows:
            row["failed_by"] = [{k: v for k, v in e.items() if k not in ("canonical", "checker")}
                                for e in row["failed_by"]]
        index.write_text(json.dumps(rows, indent=2))
        self.runs = self.tmp / "runs"
        key_id = registry.key_id(self.key)
        pin = {"time": time.time() + 1, "problem": "toyknap", "key": self.key, "key_id": key_id,
               "sha256": self.submitted, "qualification": {"ok": False, "cases": 4, "public": 1, "regression": 3,
                                                           "failed": names + ["tiny_instance"], "unmeasured": []},
               "suspended": True}
        self.pin = self.runs / "toyknap" / "r9" / "pin.json"
        self.pin.parent.mkdir(parents=True)
        self.pin.write_text(json.dumps(pin))
        other = self.runs / "toyknap" / "r8" / "pin.json"  # another key's pin: never applied here
        other.parent.mkdir(parents=True)
        other.write_text(json.dumps(pin | {"key_id": "0" * 16}))
        self.names = names

    def cli(self, *args: str) -> dict:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fallback.main(list(args), settings=self.settings)
        return json.loads(out.getvalue())

    def records(self, report: dict) -> dict:
        (entry,) = [k for k in report["keys"] if k["key_id"] == registry.key_id(self.key)]
        return {r["sha256"]: r for r in entry["records"]}, entry

    def test_backfill_restores_the_pin_failures_once_and_counts_distinct_failures(self):
        folder = registry.location(self.settings)
        before = tree(folder)
        generation = registry.view(self.settings, self.key)["generation"]
        self.assertEqual((old_formula(self.settings, self.key, self.submitted),
                          old_formula(self.settings, self.key, self.challenger)), (1, 5))
        self.assertEqual((self.f.row_count(self.submitted), self.f.row_count(self.challenger)), (0, 3))
        counts = self.records(self.cli("counts", "toyknap"))[0]
        self.assertEqual(counts[self.submitted]["blocking_count"], 0)
        self.assertTrue(counts[self.submitted]["suspended"])
        self.assertEqual(sorted(counts[self.submitted]["regression_unmeasured"]), self.names)

        dry = self.cli("backfill-failures", "toyknap", "--runs", str(self.runs), "--dry-run")
        self.assertEqual(tree(folder), before)  # a dry run writes nothing
        recs, entry = self.records(dry)
        self.assertEqual((recs[self.submitted]["old_recorded_blockers"], recs[self.challenger]["old_recorded_blockers"]),
                         (1, 5))
        self.assertEqual((recs[self.submitted]["distinct_before"], recs[self.challenger]["distinct_before"]), (0, 3))
        self.assertEqual((recs[self.submitted]["distinct_after"], recs[self.challenger]["distinct_after"]), (3, 3))
        self.assertEqual(len(entry["changes"]["added"]), 3)
        self.assertEqual(len(entry["changes"]["filled"]), 3)
        self.assertEqual([n["case"] for n in entry["changes"]["not_backfilled"]], ["tiny_instance"])

        report = self.cli("backfill-failures", "toyknap", "--runs", str(self.runs))
        recs, entry = self.records(report)
        self.assertEqual((recs[self.submitted]["distinct_after"], recs[self.challenger]["distinct_after"]), (3, 3))
        self.assertEqual((self.f.row_count(self.submitted), self.f.row_count(self.challenger)), (3, 3))
        for row in self.f.rows():
            self.assertTrue(all(e.get("canonical") == row["canonical"] and e.get("checker") == self.key["checker"]
                                for e in row["failed_by"]))
            added = [e for e in row["failed_by"] if e["sha256"] == self.submitted]
            self.assertEqual(len(added), 1)
            self.assertEqual((added[0]["actor"], added[0]["source"], added[0]["case"]),
                             ("backfill", str(self.pin.resolve()), row["name"]))
        self.assertEqual(registry.view(self.settings, self.key)["generation"], generation)  # no eligibility change
        self.assertEqual(registry.history(self.settings, self.key)[-1]["action"], "backfill-failures")
        attached = list((registry.record_dir(self.settings, self.key, self.submitted) / "attachments")
                        .glob("*-failures.json"))
        self.assertEqual(len(attached), 1)
        self.assertEqual(sorted(json.loads(attached[0].read_text())["cases"]), self.names)
        # both versions were measured on the same three cases: no matched replay needed
        ranked = {r["sha256"]: r for r in fallback.rank_records(self.settings, self.key)}
        self.assertEqual(ranked[self.submitted]["matched_failures"], 3)
        self.assertFalse(any("different test sets" in n for n in ranked[self.submitted]["notes"]))

        after = tree(folder)
        again = self.cli("backfill-failures", "toyknap", "--runs", str(self.runs))
        self.assertEqual(tree(folder), after)  # a second run changes nothing
        recs, entry = self.records(again)
        self.assertEqual((entry["changes"]["added"], entry["changes"]["filled"]), ([], []))
        self.assertEqual((recs[self.submitted]["distinct_before"], recs[self.submitted]["distinct_after"]), (3, 3))


if __name__ == "__main__":
    unittest.main()
