"""Issue 21 (register of 21 December 2026): the fallback ranking counts DISTINCT confirmed failures, one per solver
hash, checker version and canonical input. Suspension, record defects and unmeasured cases are tracked apart (they
are disclosed, never counted); a migration backfills the failures a paired pin recorded only in its pin.json.
Plan task 5: a designation persists its per-case evidence and a reread reproduces its public status, distinct blockers
and unknowns (the Hoffman and StockSim designations of 22 December are replayed on a disposable copy of the live
registry when it is on this machine; the live registry is only read).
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

from fora import fallback, registry, selection, suites
from fora.types import CRASH, HOST_SLEPT, INFEASIBLE, OK, PUBLIC, REGRESSION, Case, Report, RunResult
from tests.support import ROOT, registry_as_of, toy_problem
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
        # plan task 5: a missing result or an unmeasured alias of a measured input invents no failure and no unknown
        runs = [Report([result(public, OK), result(kit, INFEASIBLE), result(reg, HOST_SLEPT), result(self.b, OK)])]
        row = fallback.row_of("x", runs, [public, kit, reg, self.b], direction="maximize")
        self.assertEqual((row["blocking_count"], row["unknown"], row["required_unmeasured"]), (1, 0, []))
        runs = [Report([result(public, OK), result(kit, OK), result(reg, HOST_SLEPT), result(self.b, HOST_SLEPT)])]
        row = fallback.row_of("x", runs, [public, kit, reg, self.b], direction="maximize")
        self.assertEqual((row["blocking_count"], row["unknown"], row["required_unmeasured"]), (0, 1, ["block-b"]))
        self.assertEqual(row["incomplete"], ["block-b", "reg-0123456789ab"])  # every row it could not measure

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
        self.assertEqual((by[wide]["unknown"], by[narrow]["unknown"]), (0, 2))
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


D = knap(13, [7, 6, 5], [10, 9, 8])
E = knap(15, [8, 7, 6], [12, 10, 9])


def result(case: Case, status: str) -> RunResult:
    return RunResult(case=case.name, kind=case.kind, status=status, message=status,
                     objective=10.0 if status == OK else None, claimed=None, seconds=1.0, limit=case.time_limit)


def measured_row(name: str, sha: str, cases: list[Case], *, failing=(), unmeasured=(), docker=True) -> dict:
    """A fallback ranking's row of recorded bytes (fora.fallback.row_of on one common measurement), Docker replayed."""
    status = {n: INFEASIBLE for n in failing} | {n: HOST_SLEPT for n in unmeasured}
    runs = [Report([result(c, status.get(c.name, OK)) for c in cases])]
    row = fallback.row_of(name, runs, cases, direction="maximize", known_feasible=selection.required_feasible(cases),
                          sha256=sha)
    row["public_docker"] = docker
    return fallback.rank([row])[0]


class DesignationRoundTripTests(unittest.TestCase):
    """Plan task 5: every designated hash persists its actual native and Docker public evidence and its per-case
    results, and a reread reconciles them with the registry's failure records. Before: the Hoffman designation listed
    three blocking failures while fora.fallback.record_row, rebuilt from the registry alone, showed zero failures, five
    unmeasured regression cases, no public run and no Docker replay (tier last-resort)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-roundtrip-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.f = Fixture(self.tmp)
        self.settings, self.key = self.f.settings, self.f.key
        self.public = [Case(c.name, c.path, 10, PUBLIC) for c in self.f.problem.public]

    def bare(self, label: str) -> str:
        """Recorded bytes with no C5 evidence of their own (as a fallback designation saves them)."""
        text = f"# fallback {label}\n"
        registry.save_record(self.settings, self.key, text.encode(), info={"origin": "A2", "candidate": label},
                             evidence={"fallback.json": {"why": "test"}})
        return registry.sha256(text)

    def regression(self, *data: tuple[str, dict]) -> list[Case]:
        registry.add_regressions(self.settings, self.key, [self.f.case(n, d) for n, d in data], why="restored",
                                 actor="test")
        return registry.regression_cases(self.settings, self.key)

    def designate(self, row: dict) -> dict:
        fallback.designate(self.settings, self.key, row, why="test designation")
        return registry.fallback(self.settings, self.key)

    def assert_same(self, designated: dict, reread: dict) -> None:
        rank = designated["rank"]
        for field in ("public_native", "public_docker", "public_failed", "blocking_count", "unknown"):
            self.assertEqual(reread[field], rank[field], field)
        self.assertEqual(reread["tier"], designated["tier"])
        self.assertEqual(sorted(f["name"] for f in reread["failures"]), sorted(rank["blocking"]))  # the same inputs

    def test_a_hoffman_shaped_designation_round_trips_its_status_blockers_and_unknowns(self):
        cases = self.regression(("a", A), ("b", B), ("c", C), ("d", D), ("e", E))
        names = sorted(c.name for c in cases)
        sha = self.bare("designated")
        before = fallback.record_row(self.settings, self.key, sha)  # the historical mismatch
        self.assertEqual((before["blocking_count"], len(before["regression_unmeasured"]), before["tier"]),
                         (0, 5, "last-resort"))
        row = measured_row("gpt-author/58bbf3e7dab2", sha, self.public + cases, failing=names[:3])
        self.assertEqual((row["tier"], row["blocking_count"], row["unknown"]), ("fallback", 3, 0))
        designated = self.designate(row)
        evidence = designated["evidence"]
        self.assertEqual(evidence["docker"]["status"], True)
        self.assertEqual({c["case"]: c["outcome"] for c in evidence["cases"]},
                         {n: "fail" if n in names[:3] else "pass" for n in names})
        self.assertEqual(set(evidence["public"]), {c.name for c in self.public})
        reread = fallback.record_row(self.settings, self.key, sha)
        self.assert_same(designated, reread)
        self.assertEqual(sorted(f["name"] for f in reread["failures"]), names[:3])
        self.assertEqual((sorted(reread["regression_measured"]), reread["regression_unmeasured"]), (names, []))
        self.assertEqual(reread["tier"], "fallback")
        self.assertFalse(any("not measured" in u or "no Docker" in u for u in reread["unresolved"]))

    def test_an_old_c5_pass_never_overrides_a_new_public_or_docker_failure(self):
        sha = self.f.record("old-pass")
        failed = self.public[0].name
        self.designate(measured_row("new-run", sha, self.public, failing=[failed], docker=False))
        row = fallback.rank_records(self.settings, self.key)[0]
        self.assertEqual((row["tier"], row["public_native"], row["public_docker"]), ("last-resort", False, False))
        self.assertEqual(row["public_failed"], [failed])
        self.assertEqual(row["public_unmeasured"], [])

    def test_unmeasured_c5_and_a_docker_regression_failure_do_not_invent_public_failures(self):
        other = self.f.case("reg", A)
        replay = Report([*(result(c, OK) for c in self.public), result(other, INFEASIBLE)])
        sha = registry.save_record(self.settings, self.key, b"# different cases\n", info={"origin": "A2"}, evidence={
            "release.json": {"public": {self.public[0].name: HOST_SLEPT}, "docker": {"status": "fail"}},
            "docker.json": {"status": "fail", "report": replay.to_dict()}})["sha256"]
        self.designate(measured_row("eligible-public", sha, self.public))
        row = fallback.record_row(self.settings, self.key, sha)
        self.assertTrue(row["public_native"])
        self.assertTrue(row["public_docker"])
        self.assertFalse(row["public_failed"])

    def test_a_stocksim_shaped_designation_round_trips_without_blockers(self):
        cases = self.regression(("a", A))
        sha = self.bare("O/fresh")
        designated = self.designate(measured_row("O/fresh", sha, self.public + cases))
        reread = fallback.record_row(self.settings, self.key, sha)
        self.assert_same(designated, reread)
        self.assertEqual((reread["blocking_count"], reread["unknown"], reread["tier"]), (0, 0, "fallback"))

    def test_only_genuinely_unmeasured_cases_stay_unknown_and_failure_records_are_reconciled(self):
        cases = self.regression(("a", A), ("b", B), ("c", C))
        names = sorted(c.name for c in cases)
        sha = self.bare("designated")
        row = measured_row("x", sha, self.public + cases, failing=[names[0]], unmeasured=[names[2]])
        self.assertEqual((row["blocking_count"], row["unknown"]), (1, 1))
        designated = self.designate(row)
        self.assertEqual(designated["rank"]["incomplete"], [names[2]])
        self.assertTrue(any(names[2] in u and "without a measured outcome" in u for u in designated["unresolved"]))
        reread = fallback.record_row(self.settings, self.key, sha)
        self.assert_same(designated, reread)
        self.assertEqual(reread["regression_unmeasured"], [names[2]])
        # the recorded failure of the same input counts once; a later failure record adds a distinct failure; a
        # regression case added after the designation is genuinely unmeasured
        failing = [c for c in cases if c.name in names[:2]]
        registry.add_regressions(self.settings, self.key, failing, failed_by=sha, why="replayed", actor="test")
        self.regression(("d", D))
        reread = fallback.record_row(self.settings, self.key, sha)
        self.assertEqual(reread["blocking_count"], 2)
        self.assertEqual(sorted(f["name"] for f in reread["failures"]), names[:2])
        added = next(r["name"] for r in self.f.rows() if r["source"] == "d")
        self.assertEqual(sorted(reread["regression_unmeasured"]), sorted([names[2], added]))
        self.assertEqual(reread["unknown"], 2)

    def test_the_records_rank_a_measured_designation_above_an_unmeasured_record(self):
        cases = self.regression(("a", A), ("b", B))
        names = sorted(c.name for c in cases)
        designated = self.bare("designated")
        self.designate(measured_row("d", designated, self.public + cases, failing=[names[0]]))
        unknown = self.bare("never-replayed")  # no outcome on either case: it must not win on 0 recorded failures
        ranked = fallback.rank_records(self.settings, self.key)
        self.assertEqual([r["sha256"] for r in ranked], [designated, unknown])
        by = {r["sha256"]: r for r in ranked}
        self.assertEqual((by[unknown]["blocking_count"], by[unknown]["unknown"]), (0, 2))
        self.assertEqual((by[designated]["blocking_count"], by[designated]["unknown"]), (1, 0))


class RecordReviewFixTests(unittest.TestCase):
    """The independent review of plan task 5 (fixes 1 and 3): a record never measured on the public cases counts
    EVERY public case as not shown to pass, and a designation's evidence case lands on a registry row only by its
    canonical input (by name only for legacy evidence that names no input)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-review5-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.f = Fixture(self.tmp)
        self.settings, self.key = self.f.settings, self.f.key
        self.public = sorted(c.name for c in self.f.problem.public)
        self.assertGreaterEqual(len(self.public), 2)

    def save(self, label: str, evidence: dict | None = None) -> str:
        text = f"# {label}\nprint({label!r})\n"
        registry.save_record(self.settings, self.key, text.encode(), info={"candidate": label}, evidence=evidence)
        return registry.sha256(text)

    def test_a_record_without_public_evidence_counts_every_public_case_as_not_shown_to_pass(self):
        """Before: one "(no recorded public run)" placeholder, so a record never measured (1 public case not shown
        to pass) outranked one whose C5 measured every public case and found two failures (2 not shown to pass, but
        complete): by sort_key's own rule both have 2, and the complete row wins."""
        results = {n: ("infeasible" if i < 2 else 10.0) for i, n in enumerate(self.public)}
        measured = self.save("measured", {"release.json": {"public": results}})
        unmeasured = self.save("unmeasured")
        ranked = fallback.rank_records(self.settings, self.key)
        self.assertEqual([r["sha256"] for r in ranked], [measured, unmeasured])
        by = {r["sha256"]: r for r in ranked}
        self.assertEqual(by[unmeasured]["public_unmeasured"], self.public)
        self.assertEqual((by[unmeasured]["public"], by[unmeasured]["public_native"]), (len(self.public), False))
        self.assertEqual(fallback.record_row(self.settings, self.key, unmeasured)["public_unmeasured"], self.public)
        self.assertEqual(by[measured]["public_unmeasured"], [])

    def test_the_problems_own_public_cases_count_when_no_record_measured_any(self):
        shutil.copytree(Path(self.f.problem.public[0].path).parent.parent,
                        self.settings.data_dir / "problems" / "toyknap")  # the problem's data beside the worktree
        unmeasured = self.save("unmeasured")
        row = fallback.record_row(self.settings, self.key, unmeasured)
        self.assertEqual((row["public_unmeasured"], row["public"]), (self.public, len(self.public)))

    def test_a_designation_case_with_another_input_never_lands_on_a_row_by_name(self):
        """Before: a designation's case that failed input B under the kit name "block-x" was charged to the
        registry row "block-x" holding input A, which these bytes never ran (and its pass would have marked A
        measured)."""
        other = self.f.record("other")  # its failure on input A puts A in the registry suite, source "block-x"
        registry.add_regressions(self.settings, self.key, [self.f.case("block-x", A)], failed_by=other, why="t",
                                 actor="t")
        row = self.f.rows()[0]
        sha = self.f.record("designated")
        b_input = suites.hashes(self.f.case("block-x-b", B).path)[0]
        self.assertNotEqual(b_input, row["canonical"])

        def evidence(case_input: str | None, outcome: str, of: str = sha) -> dict:
            return {"version": 1, "sha256": of, "checker": self.key["checker"], "time": 1.0, "signature": "s",
                    "public": {}, "docker": {"status": None},
                    "cases": [{"case": "block-x", "kind": "regression", "required": True, "input": case_input,
                               "outcome": outcome, "statuses": [outcome]}],
                    "sealed": {"cases": 0, "fail": 0, "unmeasured": 0}}

        registry.attach(self.settings, self.key, sha, "fallback", {"tier": "last-resort",
                                                                   "evidence": evidence(b_input, "fail")})
        reread = fallback.record_row(self.settings, self.key, sha)
        self.assertEqual(reread["inputs"][row["canonical"]]["outcome"], "unmeasured")  # A: never run by these bytes
        self.assertEqual(reread["inputs"][b_input]["outcome"], "fail")  # the failure stays with input B
        self.assertEqual(reread["regression_unmeasured"], [row["name"]])
        self.assertEqual(reread["blocking_count"], 1)
        # legacy evidence that names no input still lands on the row by name
        legacy = self.f.record("legacy")
        registry.attach(self.settings, self.key, legacy, "fallback", {"tier": "last-resort",
                                                                      "evidence": evidence(None, "pass", legacy)})
        reread = fallback.record_row(self.settings, self.key, legacy)
        self.assertEqual(reread["inputs"][row["canonical"]]["outcome"], "pass")
        self.assertEqual(reread["regression_unmeasured"], [])


LIVE_REGISTRY = ROOT.parent / "registry"
LIVE_RUNS = ROOT.parent / "AgenticOR-five" / "runs"
# (slug, key id, designated hash, the paired run whose final step designated it)
HISTORICAL = {"hoffman1993": ("10c99fac2988009f", "7264e2b0911e84fc58fdf16ebb575b16d8c26487e9009b601503487468378bfb",
                              "20261222-045407"),
              "stocksim2026": ("cf6877ab8b4a1807", "ba44c6eddaac08633d4a763fa255c31a905be992926be3de1ac1348621e1ce89",
                               "20261222-045427")}


@unittest.skipUnless(all((LIVE_REGISTRY / s / k / "fallback.json").is_file()
                         and (LIVE_RUNS / s / run / "final" / "state.json").is_file()
                         for s, (k, _sha, run) in HISTORICAL.items()),
                     "the live registry snapshot of 22 December is not on this machine")
class HistoricalDesignationReplay(unittest.TestCase):
    """The Hoffman and StockSim designations of 22 December, replayed through the registry in a disposable copy (the
    live registry and runs are only read): the designation's own ranking (the final step's fallback decision: its
    cases, every one measured) is designated again and reread with the same public status, distinct blockers and
    unknowns. Before: the reread showed Hoffman with 0 failures and 5 unmeasured, StockSim with 1 unmeasured, both
    without a public run (last-resort)."""

    def copy_key(self, slug: str, kid: str, target: Path) -> Path:
        source = LIVE_REGISTRY / slug / kid
        folder = target / slug / kid
        (folder / "regression").mkdir(parents=True)
        for name in ("key.json", "eligibility.json", "fallback.json", "history.jsonl", "candidates.json",
                     "regression-seal.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, folder / name)
        shutil.copyfile(source / "regression" / "cases.json", folder / "regression" / "cases.json")
        shutil.copytree(source / "records", folder / "records")
        return folder

    def test_hoffman_and_stocksim_designations_round_trip(self):
        import ast
        import os
        from unittest import mock

        tmp = Path(tempfile.mkdtemp(prefix="fora-historical-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for slug, (kid, sha, run) in HISTORICAL.items():
            original = (LIVE_REGISTRY / slug / kid / "fallback.json").read_bytes()
            target = tmp / slug / "registry"
            folder = self.copy_key(slug, kid, target)
            for path in folder.rglob("*"):  # attachments are read-only once written; the copy must be removable
                path.chmod(0o755 if path.is_dir() else 0o644)
            registry_as_of(target)
            live = json.loads((folder / "fallback.json").read_text())
            self.assertEqual(live["sha256"], sha)
            with mock.patch.dict(os.environ, {registry.ENV_VAR: str(target)}):
                settings = settings_at(tmp / "worktree")
                key = json.loads((folder / "key.json").read_text())
                key = {k: key[k] for k in ("problem", "spec", "checker", "env")}
                self.assertEqual(registry.key_id(key), kid)
                before = fallback.record_row(settings, key, sha)
                self.assertNotEqual(before["tier"], live["tier"], slug)  # the mismatch this replay closes
                state = json.loads((LIVE_RUNS / slug / run / "final" / "state.json").read_text())
                decision = [d for d in state["decisions"] if d.get("kind") == "fallback"][-1]
                self.assertEqual(decision["scores"][sha]["unmeasured"], 0, slug)  # every case was measured
                text = next((u for u in live["unresolved"] if "blocking feasibility failure" in u), None)
                failing = ast.literal_eval(text[text.index("["):]) if text else []
                cases = [Case(c["name"], "", 60, c["kind"], expected=None if c["kind"] == PUBLIC else {"feasible": True})
                         for c in decision["cases"]]
                row = measured_row(live["rank"]["name"], sha, cases, failing=failing,
                                   docker=live["rank"]["public_docker"])
                self.assertEqual((row["tier"], row["blocking_count"], row["public_docker"]),
                                 (live["tier"], live["rank"]["blocking_count"], live["rank"]["public_docker"]), slug)
                fallback.designate(settings, key, row, why=live["why"])
                designated = registry.fallback(settings, key)
                reread = fallback.record_row(settings, key, sha)
                for field in ("public_native", "public_docker", "public_failed", "blocking_count", "unknown"):
                    self.assertEqual(reread[field], designated["rank"][field], f"{slug} {field}")
                self.assertEqual(reread["tier"], live["tier"], slug)
                self.assertEqual(sorted(f["name"] for f in reread["failures"]), sorted(failing), slug)
                self.assertEqual(reread["regression_unmeasured"], [], slug)
            self.assertEqual((LIVE_REGISTRY / slug / kid / "fallback.json").read_bytes(), original)  # untouched


if __name__ == "__main__":
    unittest.main()
