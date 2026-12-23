"""Registry evidence (issue register of 20 December 2026): 02 restored regression cases, 03 archived candidates
awaiting qualification, 04 failures recorded against every failing hash, 09 test exposure shared across worktrees.
Offline: no model, no Docker. The toy checker and the algorithm interpreter run for real.

    starter/.venv/bin/python -m unittest tests.test_registry_evidence -v
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fora import engine, fallback, registry, release, suites
from fora.types import TRAIN, VALIDATION, Candidate, Case
from tests.support import ROOT, algo_python, toy_problem
from tests.test_registry_submission import complete, settings_at, two_problem_data
from tests.test_select_units import GREEDY

# A solver that is greedy everywhere but answers an overweight selection on capacity-7 instances: it fails exactly
# the restored case below and nothing else (a test solver, not a generated one).
TRAP = GREEDY.replace("    items = sorted(", "    if instance['capacity'] == 7:\n"
                      "        return {'objective_value': float(sum(i['value'] for i in instance['items'])), "
                      "'chosen': [i['id'] for i in instance['items']]}\n    items = sorted(")


def knap(capacity: int, weights: list[int], values: list[int]) -> dict:
    return {"capacity": capacity, "items": [{"id": i, "weight": w, "value": v}
                                            for i, (w, v) in enumerate(zip(weights, values))]}


class OldWorktree:
    """An earlier worktree: a ledger (v1 current, v2 kept out) and v2's run with an unresolved repair whose failing
    cases live in the run's frozen kit (a5_private/coordinator-kit.json), as the 20 December migration found them."""

    def __init__(self, root: Path):
        self.root = root
        self.settings = settings_at(root)
        self.problem = toy_problem()
        self.v1 = engine.compose(GREEDY)
        self.v2 = engine.compose(TRAP)
        release.publish(self.settings, "toyknap", self.v1, info={"candidate": "c1", "run": "toyknap/r1"})
        release.keep_out(self.settings, "toyknap", self.v2, info={"candidate": "c2", "run": "toyknap/r2"})
        self.run = root / "runs" / "toyknap" / "r2"
        cases = self.run / "cases" / "adversarial" / "kept"
        (cases / "witness").mkdir(parents=True)
        a = knap(7, [3, 4, 5], [5, 6, 9])
        b = knap(9, [5, 5, 4], [7, 8, 3])
        rows = []

        def case(name: str, data, chosen: list[int], value: float, *, text: str | None = None, write=True):
            path = cases / f"{name}.json"
            if write:
                path.write_text(text if text is not None else json.dumps(data))
            witness = cases / "witness" / f"{name}.json"
            witness.write_text(json.dumps({"objective_value": value, "chosen": chosen}))
            rows.append({"name": f"block-{name}", "path": str(path), "time_limit": 5, "kind": "regression",
                         "reference": None, "expected": {"feasible": True, "objective": None, "witness": str(witness),
                                                          "witness_objective": value, "why": "A6 defeat"}})

        case("adv-a", a, [0, 1], 11.0)
        case("adv-a-renamed", None, [0, 1], 11.0, text=json.dumps({"items": a["items"], "capacity": 7}, indent=2))
        case("adv-b", b, [1, 2], 11.0)
        case("adv-missing", a, [0], 5.0, write=False)  # the input file is gone
        case("adv-invalid", knap(8, [5, 5], [1, 1]), [0, 1], 2.0)  # the "feasible solution" is overweight
        self.failing = [r["name"] for r in rows]
        (self.run / "a5_private").mkdir(parents=True)
        (self.run / "a5_private" / "coordinator-kit.json").write_text(json.dumps(
            {"invariants": [], "verifier": "", "tiny": [], "stress": [], "regression": rows}))
        (self.run / "state.json").write_text(json.dumps({"repairs": [
            {"time": 1.0, "incumbent": "c2", "failing": self.failing, "owner": "A1/A2", "outcome": "unresolved"}]}))

    def copy(self, target: Path) -> tuple[Path, Path]:
        """A copy of the ledger and the run folders (the migration reads a copy; the kit's paths still point at the
        original folder, which is then removed)."""
        shutil.copytree(self.root / "state" / "releases", target / "releases")
        shutil.copytree(self.root / "runs", target / "runs")
        return target / "releases", target / "runs"


class RestoredRegressionTests(unittest.TestCase):
    """Issue 02 (and the evidence part of 04)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-evidence-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.old = OldWorktree(self.tmp / "old-worktree")
        self.source, self.runs = self.old.copy(self.tmp / "copy")
        shutil.rmtree(self.tmp / "old-worktree" / "runs")  # the recorded absolute paths no longer exist
        self.settings = settings_at(self.tmp / "new-worktree")
        self.problem = self.old.problem
        self.key = registry.key_of(self.problem, self.settings)
        self.sha1, self.sha2 = release.sha256(self.old.v1), release.sha256(self.old.v2)

    def migrate(self):
        return registry.import_ledger(self.settings, self.source, problems={"toyknap": self.problem},
                                      runs_dir=self.runs, python=algo_python(), log=lambda m: None)

    def test_migration_restores_each_failure_as_a_verified_regression_case_once(self):
        report = self.migrate()
        rows = {r["version"]: r for r in report["problems"]["toyknap"]["versions"]}
        restored = rows["v2"]["regression"]
        self.assertEqual(len(restored["added"]), 2)  # adv-a (and its renamed, re-ordered copy) and adv-b
        self.assertEqual([m["name"] for m in restored["missing"]], ["block-adv-missing"])
        self.assertIn("input missing", restored["missing"][0]["why"])
        self.assertEqual([m["name"] for m in restored["invalid"]], ["block-adv-invalid"])
        self.assertIn("rejects the feasible solution", restored["invalid"][0]["why"])
        suite = registry.regression_rows(self.settings, self.key)
        self.assertEqual(len(suite), 2)
        for row in suite:
            self.assertTrue(row["verified"]["ok"])  # the published checker accepted the feasible solution
            self.assertEqual(row["checker"], registry.checker_digest(self.problem))
            self.assertEqual(row["time_limit"], 5)
            self.assertEqual([f["sha256"] for f in row["failed_by"]], [self.sha2])
            self.assertTrue(Path(row["path"]).is_file() and Path(row["expected"]["witness"]).is_file())
            self.assertTrue(str(row["path"]).startswith(str(registry.location(self.settings))))
        self.assertEqual(sorted(a for r in suite for a in r["aliases"]), ["block-adv-a-renamed"])
        # the rejected challenger is suspended; the unchanged incumbent that was actually submitted is not blamed
        view = registry.view(self.settings, self.key)
        self.assertEqual(view["incumbent"], self.sha1)
        self.assertIn(self.sha2, view["suspended"])
        self.assertEqual(registry.failures(self.settings, self.key, self.sha1), [])
        self.assertEqual(len(registry.failures(self.settings, self.key, self.sha2)), 2)
        # a second migration adds no record, no case and no eligibility change
        generation = view["generation"]
        again = self.migrate()
        second = {r["version"]: r for r in again["problems"]["toyknap"]["versions"]}["v2"]["regression"]
        self.assertEqual((second["added"], second["noted"]), ([], []))
        self.assertEqual(len(registry.regression_rows(self.settings, self.key)), 2)
        self.assertEqual(registry.view(self.settings, self.key)["generation"], generation)

    def test_restored_cases_reach_the_one_required_regression_list_with_their_expected_results(self):
        """Issue 07's interface: C5 builds its required list from the registry API; restored cases carry the feasible
        solution, its objective, the checker version and the limit, and a missing file holds instead of shrinking."""
        from fora import coordinator

        self.migrate()
        cases, record = coordinator.required_regressions(self.problem, self.settings, [])
        self.assertEqual((len(cases), record["problems"]), (2, []))
        for case in cases:
            self.assertTrue(case.expected["feasible"] and Path(case.expected["witness"]).is_file())
            self.assertEqual(case.expected["checker"], registry.checker_digest(self.problem))
            self.assertIsInstance(case.expected["witness_objective"], float)
            self.assertEqual(case.time_limit, 5)
        Path(cases[0].expected["witness"]).chmod(0o644)
        Path(cases[0].expected["witness"]).unlink()
        suite = registry.regression_suite(self.settings, self.key)
        rows = [m for m in suite["missing"] if not m["name"].startswith("(regression evidence")]
        self.assertEqual([m["name"] for m in rows], [cases[0].name])
        self.assertEqual(suite["evidence"]["state"], "inconsistent")  # issue 07: the sealed witness is gone
        self.assertTrue(coordinator.required_regressions(self.problem, self.settings, [])[1]["problems"])

    def test_hashes_suspended_by_the_old_migration_are_backfilled_and_stale_packages_invalidated(self):
        # what the 20 December migration left: v2 recorded and suspended, zero regression cases
        registry.import_ledger(self.settings, self.source, problems={"toyknap": self.problem}, log=lambda m: None)
        registry.save_record(self.settings, self.key, self.old.v2.encode(), info={"origin": "A2"})
        registry.suspend(self.settings, self.key, self.sha2, why="migrated: unresolved blocking failures", actor="migration")
        self.assertEqual(registry.view(self.settings, self.key)["regression"], 0)
        snap = registry.snapshot(self.settings, {"toyknap": self.key})
        registry.register_package(self.settings, self.tmp / "pkg.manifest.json", {"toyknap": self.sha1}, snap["digest"])
        report = self.migrate()
        restored = {r["version"]: r for r in report["problems"]["toyknap"]["versions"]}["v2"]["regression"]
        self.assertEqual(len(restored["added"]), 2)
        self.assertEqual(registry.view(self.settings, self.key)["regression"], 2)
        self.assertTrue(registry.stale(self.settings, snap))  # a snapshot taken before is stale
        package = registry.packages(self.settings)[0]
        self.assertFalse(package["valid"])  # its solver was never checked against the restored cases
        self.assertEqual(package["invalidated"]["problem"], "toyknap")

    def test_a_rollback_that_fails_any_restored_case_cannot_become_eligible(self):
        before = registry.view(self.settings, self.key)["regression"]
        self.migrate()
        # an earlier eligible release that fails a restored case (the trap bytes under another hash)
        trap = engine.compose(TRAP + "\n# another build\n")
        sha = release.sha256(trap)
        registry.save_record(self.settings, self.key, trap.encode(), info={"origin": "A2"})
        registry.add_eligible(self.settings, self.key, sha, why="kept out")
        token = registry.view(self.settings, self.key)["token"]
        check = release.recheck(self.settings, "toyknap", self.problem, algo_python(), trap, workers=2)
        self.assertFalse(check["ok"])
        self.assertTrue(any(name.startswith("reg-") for name in check["failed"]))
        stale = {"ok": True, "sha256": sha, "regression": before, "regression_cases": []}
        partial = {"ok": True, "sha256": sha, "regression": 2, "regression_cases": check["regression_cases"][:1]}
        for recheck in (check, stale, partial):
            with self.assertRaises(registry.Refused):
                registry.rollback(self.settings, self.key, sha, expected=token, why="back", recheck=recheck)
        # once the failure is recorded against these bytes, no recheck can bring them back
        registry.add_regressions(self.settings, self.key, registry.regression_cases(self.settings, self.key)[:1],
                                 failed_by=sha, why="replayed", actor="test")
        forged = dict(check, ok=True, failed=[], regression_cases=check["regression_cases"])
        token = registry.view(self.settings, self.key)["token"]
        with self.assertRaises(registry.Refused):
            registry.rollback(self.settings, self.key, sha, expected=token, why="back", recheck=forged)
        with self.assertRaises(registry.Refused):
            registry.add_eligible(self.settings, self.key, sha, why="again")
        with self.assertRaises(registry.Refused):
            registry.publish(self.settings, self.key, sha, expected=token, why="again")

    def test_failures_are_recorded_against_every_failing_hash_and_examples_pass(self):
        """Issue 04 (evidence): both versions fail the same feasible cases; the earlier one, still eligible after the
        migration, is replayed natively, suspended and remains a flagged fallback at most."""
        earlier = engine.compose(TRAP + "\n# the earlier release\n")
        sha0 = release.sha256(earlier)
        registry.save_record(self.settings, self.key, earlier.encode(), info={"origin": "A2"},
                             evidence={"release.json": {"public": {"tiny_instance": 90.0}, "docker": {"status": "pass"}}})
        registry.add_eligible(self.settings, self.key, sha0, why="superseded")
        self.migrate()
        self.assertIn(sha0, registry.view(self.settings, self.key)["eligible"])
        lines = []
        result = registry.replay_hash(self.settings, self.problem, sha0, python=algo_python(), suspend_on_failure=True,
                                      log=lines.append)
        self.assertEqual(len(result["failed"]), 1)  # adv-a; adv-b passes
        replayed = registry.replay_hash(self.settings, self.problem, self.sha2, python=algo_python(), log=lambda m: None)
        self.assertEqual(replayed["failed"], result["failed"])
        view = registry.view(self.settings, self.key)
        self.assertIn(sha0, view["suspended"])
        self.assertNotIn(sha0, view["eligible"])
        failed_a = {f["name"] for f in registry.failures(self.settings, self.key, sha0)}
        failed_b = {f["name"] for f in registry.failures(self.settings, self.key, self.sha2)}
        self.assertEqual(failed_a, set(result["failed"]))
        self.assertTrue(failed_a <= failed_b)
        self.assertTrue(all(r["verified"]["ok"] for r in registry.regression_rows(self.settings, self.key)))
        self.assertNotIn(sha0, [s for s, _ in registry.contenders(self.settings, self.key)])
        row = fallback.record_row(self.settings, self.key, sha0)
        self.assertTrue(any("restored regression case" in b for b in row["blocking"]))


SNAPSHOT = Path("/Users/garvitsihag/frontierOR/AgenticOR-five")
RUN = "20261220-174642"


@unittest.skipUnless((SNAPSHOT / "state" / "releases").is_dir() and (SNAPSHOT / "runs" / "cordeau2006" / RUN).is_dir(),
                     "the 20 December snapshot of the main worktree is not on this machine")
class SnapshotMigrationTest(unittest.TestCase):
    """Issue 02's close condition on the real snapshot: 2 + 3 + 2 distinct cases, a second migration adds none."""

    def test_the_snapshot_restores_two_three_and_two_cases_once(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-snapshot-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        slugs = ("cordeau2006", "hoffman1993", "wang2019_lmts")
        for slug in slugs:
            shutil.copytree(SNAPSHOT / "state" / "releases" / slug, tmp / "releases" / slug)
            run = SNAPSHOT / "runs" / slug / RUN
            target = tmp / "runs" / slug / RUN
            (target / "a5_private").mkdir(parents=True)
            shutil.copyfile(run / "state.json", target / "state.json")
            shutil.copyfile(run / registry.KIT_FILE, target / registry.KIT_FILE)
            for sub in ("cases/adversarial/kept", "cases/regression"):
                if (run / sub).is_dir():
                    shutil.copytree(run / sub, target / sub)
        settings = settings_at(tmp / "worktree")
        problems = {s: registry._problem(ROOT / "data", s) for s in slugs}
        expected = {"cordeau2006": ("43c7a61a4e1e", 2), "hoffman1993": ("9dac79571000", 3),
                    "wang2019_lmts": ("4a14a9d5d32a", 2)}
        submitted = {"hoffman1993": "ddd9b942e0e5", "wang2019_lmts": "dee3511175bd"}
        for round_ in (1, 2):
            report = registry.import_ledger(settings, tmp / "releases", problems=problems, runs_dir=tmp / "runs",
                                            python=algo_python(), log=lambda m: None)
            for slug, (challenger, count) in expected.items():
                key = registry.key_of(problems[slug], settings)
                restored = [r["regression"] for r in report["problems"][slug]["versions"] if r.get("regression")]
                self.assertEqual(len(restored), 1, slug)
                self.assertEqual(len(restored[0]["added"]), count if round_ == 1 else 0, slug)
                self.assertEqual((restored[0]["missing"], restored[0]["invalid"]), ([], []), slug)
                rows = registry.regression_rows(settings, key)
                self.assertEqual(len({r["canonical"] for r in rows}), count, slug)
                self.assertTrue(all(r["verified"]["ok"] for r in rows), slug)
                self.assertEqual({f["sha256"][:12] for r in rows for f in r["failed_by"]}, {challenger}, slug)
                view = registry.view(settings, key)
                if slug in submitted:  # the unchanged submitted solver stays the incumbent, never blamed
                    self.assertTrue(view["incumbent"].startswith(submitted[slug]), slug)
                    self.assertEqual(registry.failures(settings, key, view["incumbent"]), [], slug)


class ArchivedCandidateTests(unittest.TestCase):
    """Issue 03: archived solvers enter as candidates awaiting qualification, with an explicit disposition."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-archive-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = two_problem_data(self.root)
        self.problems = {s: registry._problem(self.data, s) for s in ("toyknap", "toyknap2")}
        self.key = registry.key_of(self.problems["toyknap"], self.settings)
        self.incumbent = complete(self.settings, self.problems["toyknap"], "# incumbent\nprint(1)\n", self.root)
        self.dup = complete(self.settings, self.problems["toyknap2"], "# toyknap2\nprint(2)\n", self.root)
        self.archived = engine.compose(GREEDY + "\n# archived elsewhere\n")
        archive = self.root / "archive"
        for slug, text in (("toyknap", self.archived), ("toyknap2", "# toyknap2\nprint(2)\n"),
                           ("unlisted", "print('x')\n")):
            (archive / "algorithms" / slug).mkdir(parents=True)
            (archive / "algorithms" / slug / "solve.py").write_text(text)
        (archive / "manifest.json").write_text(json.dumps({"solvers": {
            "toyknap": {"sha256": release.sha256(self.archived)}, "toyknap2": {"sha256": self.dup},
            "ghost": {"sha256": "ab" * 32}}}))
        self.archive = archive

    def import_it(self):
        return registry.import_package(self.settings, self.archive, problems=self.problems, label="submission 2",
                                       log=lambda m: None)

    def test_every_archived_hash_gets_a_disposition_and_none_becomes_incumbent_by_import(self):
        before = registry.view(self.settings, self.key)
        rows = {r["problem"]: r for r in self.import_it()}
        sha = release.sha256(self.archived)
        self.assertEqual(rows["toyknap"]["disposition"], "imported (awaiting qualification)")
        self.assertEqual(rows["toyknap2"]["disposition"], "duplicate of a recorded incumbent hash")
        self.assertEqual(rows["ghost"]["disposition"], "excluded")
        self.assertIn("no solver file", rows["ghost"]["reason"])
        self.assertEqual(rows["unlisted"]["disposition"], "excluded")
        self.assertIn("not listed", rows["unlisted"]["reason"])
        after = registry.view(self.settings, self.key)
        self.assertEqual((after["incumbent"], after["eligible"], after["generation"]),
                         (before["incumbent"], before["eligible"], before["generation"]))  # nothing moved, no token change
        self.assertEqual(after["awaiting"], [sha])
        self.assertEqual(registry.contenders(self.settings, self.key), [])  # awaiting is never a contender
        for action in (lambda: registry.publish(self.settings, self.key, sha, expected=after["token"], why="import"),
                       lambda: registry.add_eligible(self.settings, self.key, sha, why="import")):
            with self.assertRaises(registry.Refused):
                action()
        record = registry.record(self.settings, self.key, sha)
        self.assertNotIn("scores", record["info"])  # no portal score where a ranker reads
        self.assertEqual(registry.provenance(self.settings, self.key, sha)[0]["label"], "submission 2")
        # a second import adds no record and no inventory row
        inventory = registry.inventory(self.settings)
        self.import_it()
        self.assertEqual(len(registry.inventory(self.settings)), len(inventory))
        self.assertEqual(registry.view(self.settings, self.key)["generation"], before["generation"])
        self.assertEqual({(r["problem"], r["disposition"].split(" ")[0]) for r in registry.inventory(self.settings)},
                         {("toyknap", "imported"), ("toyknap2", "duplicate"), ("ghost", "excluded"),
                          ("unlisted", "excluded")})
        # a manifest hash that does not match the bytes is an exclusion, never an import
        other = self.root / "archive2"
        shutil.copytree(self.archive, other)
        (other / "manifest.json").write_text(json.dumps({"solvers": {"toyknap": {"sha256": "cd" * 32}}}))
        (other / "algorithms" / "toyknap" / "solve.py").write_text(self.archived + "# changed\n")
        shutil.rmtree(other / "algorithms" / "toyknap2")
        shutil.rmtree(other / "algorithms" / "unlisted")
        row = registry.import_package(self.settings, other, problems=self.problems, label="x", log=lambda m: None)[0]
        self.assertEqual(row["disposition"], "excluded")
        self.assertIn("differ from the manifest", row["reason"])

    def test_archive_authorship_comes_from_its_own_records_or_stays_unknown(self):
        from fora import coordinator

        archive = self.root / "team" / "runs" / "entry"
        known, unknown = engine.compose(GREEDY + "\n# designed\n"), engine.compose(GREEDY + "\n# no record\n")
        for slug, text in (("toyknap", known), ("toyknap2", unknown)):
            (archive / "algorithms" / slug).mkdir(parents=True)
            (archive / "algorithms" / slug / "solve.py").write_text(text)
        design = self.root / "team" / "runs" / "toyknap" / "design" / "1"
        design.mkdir(parents=True)
        (design / "design.json").write_text("{}")
        (design / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in (
            {"role": "implementer:primary", "model": "gpt-6.3-astra"}, {"role": "reviewer", "model": "claude-opus-5-5"})))
        (archive / "manifest.json").write_text(json.dumps({"solvers": {
            "toyknap": {"sha256": release.sha256(known), "source": "runs/toyknap/design/1/design.json"},
            "toyknap2": {"sha256": release.sha256(unknown)}}}))
        rows = {r["problem"]: r for r in registry.import_package(self.settings, archive, problems=self.problems,
                                                                 label="submission 2", log=lambda m: None)}
        self.assertEqual((rows["toyknap"]["authors"], rows["toyknap2"]["authors"]), (["gpt"], "unknown"))
        found = registry.authorship(self.settings, self.key, release.sha256(known))
        self.assertEqual((found["models"], found["status"]), (["gpt-6.3-astra"], "known"))  # the reviewer is no author
        self.assertEqual(coordinator.recorded_authors(self.settings, self.key, release.sha256(known))["models"],
                         ["gpt-6.3-astra"])
        key2 = registry.key_of(self.problems["toyknap2"], self.settings)
        self.assertEqual(coordinator.recorded_authors(self.settings, key2, release.sha256(unknown))["models"], [])
        self.assertIn("authorship unknown", " ".join(registry.record(self.settings, key2, release.sha256(unknown))
                                                    ["info"]["flags"]))

    def test_a_qualified_version_enters_the_comparison_exactly_once(self):
        self.import_it()
        sha = release.sha256(self.archived)
        older = registry.save_record(self.settings, self.key, b"# older\n", info={"origin": "A2"})["sha256"]
        registry.add_eligible(self.settings, self.key, older, why="superseded")
        problem = self.problems["toyknap"]
        failing = dict(release.recheck(self.settings, "toyknap", problem, algo_python(), self.archived), ok=False)
        with self.assertRaises(registry.Refused):
            registry.qualify(self.settings, self.key, sha, recheck=failing, why="x")
        check = release.recheck(self.settings, "toyknap", problem, algo_python(), self.archived)
        self.assertTrue(check["ok"], check)
        generation = registry.view(self.settings, self.key)["generation"]
        registry.qualify(self.settings, self.key, sha, recheck=check, why="public and regression recheck")
        self.assertEqual(registry.view(self.settings, self.key)["generation"], generation + 1)  # contenders changed
        listed = registry.contenders(self.settings, self.key)
        self.assertEqual([(s, i["status"]) for s, i in listed], [(older, "eligible"), (sha, "qualified")])
        self.assertEqual([s for s, _ in registry.contenders(self.settings, self.key, exclude={sha})], [older])
        self.import_it()  # importing the same archive again does not list it twice
        self.assertEqual(len(registry.contenders(self.settings, self.key)), 2)
        # new regression evidence makes the qualification stale until it is rechecked
        witness = self.root / "w.json"
        witness.write_text(json.dumps({"objective_value": 10.0, "chosen": [0]}))
        case = self.root / "reg.json"
        case.write_text(json.dumps(knap(5, [4, 3], [10, 2])))
        registry.add_regressions(self.settings, self.key, [Case("reg-new", str(case), 5, "regression", expected={
            "feasible": True, "witness": str(witness), "witness_objective": 10.0})], why="new evidence")
        self.assertEqual([s for s, _ in registry.contenders(self.settings, self.key)], [older])
        check = release.recheck(self.settings, "toyknap", problem, algo_python(), self.archived)
        registry.qualify(self.settings, self.key, sha, recheck=check, why="rechecked")
        self.assertEqual([s for s, _ in registry.contenders(self.settings, self.key)], [older, sha])
        # a comparison win and C5 publish it: then it is the incumbent, listed by nobody as a contender
        token = registry.view(self.settings, self.key)["token"]
        registry.publish(self.settings, self.key, sha, expected=token, why="won the comparison and C5")
        self.assertEqual(registry.view(self.settings, self.key)["incumbent"], sha)
        self.assertNotIn(sha, [s for s, _ in registry.contenders(self.settings, self.key)])

    def test_another_worktrees_ledger_is_imported_awaiting_with_reproducible_source_only(self):
        other = settings_at(self.root / "other-worktree")
        body = GREEDY + "\n# other worktree\n"
        text = engine.compose(body)
        release.publish(other, "toyknap", text, info={"candidate": "c9", "run": "toyknap/r9",
                                                      "scores": {"docker": {"status": "off"}, "review": "PASS"}})
        release.keep_out(other, "toyknap", "print('no source')\n", info={"candidate": "c8", "run": "toyknap/r9"})
        run = self.root / "other-worktree" / "runs" / "toyknap" / "r9" / "solutions"
        for cid, solver in (("c9", body), ("c8", "print('something else')")):
            (run / cid).mkdir(parents=True)
            (run / cid / "candidate.json").write_text(json.dumps(Candidate(solver=solver, origin="A2").to_dict()))
        (run.parent / "calls.jsonl").write_text(json.dumps({"time": 1.0, "role": "a2", "model": "gpt-6.3-astra",
                                                             "answered": "gpt-6.3-astra"}) + "\n")
        before = registry.view(self.settings, self.key)
        report = registry.import_ledger(self.settings, self.root / "other-worktree" / "state" / "releases",
                                        problems=self.problems, runs_dir=self.root / "other-worktree" / "runs",
                                        worktree="other", awaiting=True, log=lambda m: None)
        rows = {r["version"]: r for r in report["problems"]["toyknap"]["versions"]}
        self.assertEqual(rows["v1"]["outcome"], "awaiting qualification")  # a "current" version stays awaiting
        self.assertTrue(rows["v1"]["editable"])  # its candidate recomposes to exactly these bytes
        self.assertFalse(rows["v2"]["editable"])  # this one does not: archived bytes only
        self.assertTrue(any("docker: off" in f for f in rows["v1"]["flags"]))
        view = registry.view(self.settings, self.key)
        self.assertEqual((view["incumbent"], view["eligible"]), (before["incumbent"], before["eligible"]))
        self.assertEqual(sorted(view["awaiting"]), sorted([release.sha256(text), release.sha256("print('no source')\n")]))
        record = registry.record(self.settings, self.key, release.sha256("print('no source')\n"))
        self.assertEqual(record["parent"], [])
        # issue 01: authorship provenance from the source worktree's run, readable by the release review
        from fora import coordinator

        self.assertEqual(rows["v1"]["authors"], ["gpt"])
        self.assertEqual(record["worktree"], str(self.root / "other-worktree"))
        found = coordinator.recorded_authors(self.settings, self.key, release.sha256(text))
        self.assertEqual(found["models"], ["gpt-6.3-astra"])


class SharedExposureTests(unittest.TestCase):
    """Issue 09: a case used for training in one worktree never enters scored validation in another."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-exposure-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.problem = toy_problem()
        self.a, self.b = settings_at(self.root / "wt-a"), settings_at(self.root / "wt-b")
        for s in (self.a, self.b):
            s.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
        self.store_a = suites.Store.of(self.a, "toyknap", self.problem)
        self.store_b = suites.Store.of(self.b, "toyknap", self.problem)

    def case(self, settings, folder: str, name: str, data: dict, kind: str, *, text: str | None = None,
             generator: str | None = None) -> Case:
        where = Path(settings.root) / "runs" / folder
        where.mkdir(parents=True, exist_ok=True)
        if generator is not None:
            (where / "generator.py").write_text(generator)
        (where / f"{name}.json").write_text(text if text is not None else json.dumps(data))
        (where / f"{name}.witness.json").write_text(json.dumps({"objective_value": 1.0, "chosen": [0]}))
        return Case(name, str(where / f"{name}.json"), 5, kind, expected={
            "feasible": True, "witness": str(where / f"{name}.witness.json"), "witness_objective": 1.0})

    def test_training_in_one_worktree_blocks_scored_validation_in_another(self):
        seen = knap(30, [3, 4, 5], [1, 2, 3])
        self.store_a.register([self.case(self.a, "train", "train-k0", seen, TRAIN)], run="toyknap/ra")
        renamed = self.case(self.b, "val", "val-k0", None, VALIDATION,
                            text=json.dumps({"items": seen["items"], "capacity": 30.0}, indent=1))
        fresh = [self.case(self.b, "val", f"val-k{i}", knap(40 + i, [3, 4], [2, 2]), VALIDATION) for i in (1, 2, 3)]
        frozen = self.store_b.freeze(VALIDATION, [renamed, *fresh], run="toyknap/rb", minimum=3,
                                     generator={"role": "a5:validation", "version": "b-validation"})
        self.assertNotIn("val-k0", [c.name for c in frozen["cases"]])
        self.assertIn("another worktree", frozen["dropped"]["val-k0"])
        self.assertIn("train case train-k0", frozen["dropped"]["val-k0"])
        # worktree A later trains on (a key-reordered copy of) one of B's frozen inputs: B's suite is rejected before
        # any contender runs it, and the label check drops its cases
        late = dict(knap(41, [3, 4], [2, 2]))
        self.store_a.register([self.case(self.a, "train2", "train-late", None, TRAIN,
                                         text=json.dumps({"items": late["items"], "capacity": late["capacity"]}))],
                              run="toyknap/ra")
        kept, dropped = suites.honest(frozen["cases"], self.store_b)
        self.assertNotIn("val-k1", [c.name for c in kept])
        self.assertIn("also a train case", dropped["val-k1"])
        self.assertIsNone(self.store_b.available(VALIDATION, run="toyknap/rb"))
        # the shared records hold hashes, never a sealed case's name or a path
        shared = (registry.location(self.a) / "toyknap" / "exposure" / registry.spec_digest(self.problem)[:16]
                  / "exposure.json").read_text()
        self.assertNotIn("val-k1", shared)
        self.assertNotIn(str(self.root), shared.replace(str(self.root / "wt-"), ""))

    def test_a_fresh_seed_of_a_training_generator_is_a_development_test(self):
        code = "def generate(seed, knobs):\n    return {}\n"
        self.store_a.register([self.case(self.a, "train", "train-k0", knap(30, [3], [1]), TRAIN, generator=code)],
                              run="toyknap/ra")
        fresh = [self.case(self.b, "val", f"val-k{i}", knap(50 + i, [3, 4], [2, 2]), VALIDATION) for i in range(3)]
        with self.assertRaises(suites.EmptySuite) as raised:
            self.store_b.freeze(VALIDATION, fresh, run="toyknap/rb", minimum=3,
                                generator={"role": "a5:validation", "version": suites.digest(code)})
        self.assertIn("related training variant", str(raised.exception))
        self.assertIn("fresh seed alone", str(raised.exception))

    def test_an_existing_worktree_store_is_shared(self):
        old = suites.Store(self.root / "wt-c" / "state" / "suites" / "toyknap", "toyknap")  # written before sharing
        seen = knap(60, [3, 4], [5, 6])
        old.register([self.case(self.a, "c-train", "train-c", seen, TRAIN)], run="toyknap/rc")
        report = suites.share(self.b, self.root / "wt-c" / "state" / "suites", worktree="wt-c",
                              problems={"toyknap": self.problem}, log=lambda m: None)
        self.assertEqual(report["toyknap"]["cases"], 1)
        copy = self.case(self.b, "val", "val-copy", None, VALIDATION, text=json.dumps(seen, sort_keys=True))
        other = [self.case(self.b, "val", f"val-n{i}", knap(70 + i, [3], [2]), VALIDATION) for i in range(3)]
        frozen = self.store_b.freeze(VALIDATION, [copy, *other], run="toyknap/rb", minimum=3)
        self.assertIn("worktree wt-c", frozen["dropped"]["val-copy"])


if __name__ == "__main__":
    unittest.main()


class ReserveCountsArchivedOnce(unittest.TestCase):
    """Issue 03 with issue 13: the paired reserve, fixed before search, counts every archived candidate that may be
    qualified before the final step once each (registry.contenders(awaiting=True)), however many archives hold it;
    the comparison itself lists only eligible and qualified versions."""

    def test_an_archived_candidate_feeds_the_reserve_once_and_the_comparison_never_while_awaiting(self):
        from fora import paired
        from tests.test_paired_protocol import six_solvers

        h, shas = six_solvers(self, "paired.plan_historical=5")  # uncapped: every version the reserve may count
        key = registry.key_of(h.problem, h.base)
        archived = engine.compose(GREEDY + "\n# an earlier submission\n")
        known = registry._authorship(["gpt-6.3-astra"], ["its call records"])  # plan task 9: known authors only
        for source in ("submission 1", "submission 2"):  # the same bytes in two archives
            registry.import_candidate(h.base, key, archived.encode(), provenance={"source": source, "label": source,
                                                                                  "authorship": known})
        sha = release.sha256(archived)
        self.assertEqual([s for s, _ in registry.contenders(h.base, key)], [shas["old"]])
        listed = [s for s, _ in registry.contenders(h.base, key, awaiting=True)]
        self.assertEqual(listed, [shas["old"], sha])
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        self.assertEqual(budget["contenders"]["historical_hashes"], [shas["old"], sha])
        self.assertEqual(budget["contenders"]["historical"], 2)
