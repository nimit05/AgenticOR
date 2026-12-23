"""Dispositions of archived solvers (issue register 03: "give all 12 hashes a recorded disposition with evidence or a
reason for deferral ... imports alone must never replace the incumbent"), offline: temporary registries and evidence
roots, the paired fixture (tests.test_paired.Paired: the production C5 and release approval with only the model
transport faked), no Docker, no model.

    starter/.venv/bin/python -B -m unittest tests.test_dispositions -v

Every archived hash of a key (candidates.json, plus the inventory's exclusions) gets ONE disposition, by precedence:
suspended > qualified > compared > excluded > deferred, with its evidence or reason, the run and decision that
establish it and its authorship (recorded, recovered from original evidence, or unknown with what was searched).
Recording (`python -m fora.registry dispositions --record`) is an idempotent migration that writes
<key>/dispositions.json and authorship attachments only: never eligibility, candidates, the generation or the token.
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

from fora import coordinator, dispositions, engine, llm, registry
from fora import release as releases
from fora.types import REGRESSION, Case
from tests.support import toy_problem
from tests.test_paired import ASTRA, Paired, responder
from tests.test_paired_archived import archive, row_of
from tests.test_registry_submission import complete, settings_at
from tests.test_release_path import unavailable
from tests.test_select_units import GREEDY

KNOWN = registry._authorship([ASTRA], ["submission 2: its author call records"])


def tree(folder: Path) -> dict:
    """Every file under `folder` and its bytes (the registry tree, compared byte for byte)."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def frozen(view: dict) -> tuple:
    return view["incumbent"], view["eligible"], view["generation"], view["token"]


class Backlog:
    """One key with an incumbent and archived hashes covering every disposition, and an evidence root (a worktree:
    runs/<slug>/<run>/ and state/releases/<slug>/ledger.json) with the run records that establish them."""

    def __init__(self, test: unittest.TestCase):
        os.environ.pop(registry.ENV_VAR, None)
        self.root = Path(tempfile.mkdtemp(prefix="fora-dispositions-"))
        test.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.folder = registry.home(self.settings, self.key)
        self.incumbent = complete(self.settings, self.problem, "# incumbent\nprint(1)\n", self.root)
        s = self.sha = {}
        for tag, authors in (("file", KNOWN), ("budget", None), ("never", None), ("reduced", KNOWN),
                             ("compared", KNOWN), ("qualified", KNOWN), ("suspended", KNOWN), ("failed", KNOWN),
                             ("damaged", KNOWN)):
            text = f"# archived {tag}\nprint('{tag}')\n"
            prov = {"source": f"/archive/{tag}/solve.py", "label": f"submission 2 {tag}"}
            if authors:
                prov["authorship"] = authors
            registry.import_candidate(self.settings, self.key, text.encode(), provenance=prov)
            s[tag] = registry.sha256(text)
        # an inventory exclusion (a file never imported) and one listed only in an inventory report file
        backup = self.root / "backup-solve.py"
        backup.write_text("# an unsubmitted backup\nprint('b')\n")
        registry.import_file(self.settings, self.problem, "toyknap", backup, label="earlier team backup",
                             exclude="an unsubmitted intermediate backup with no recorded evaluation")
        s["inventory"] = registry.sha256(backup.read_bytes())
        s["report"] = "ab" * 32
        self.inventory_file = self.root / "inventory-report.json"
        self.inventory_file.write_text(json.dumps([{
            "source": "/tracks/opus-author/algorithms/toyknap/solve.py", "label": "smoke finalist", "problem": "toyknap",
            "sha256": s["report"], "disposition": "excluded",
            "reason": "a small-cap smoke-run track finalist, never released through the shared registry"}]))
        # a recorded failure on the current regression suite (not suspended), a qualification, a suspension
        case = self.root / "reg-case.json"
        data = json.loads(Path(self.problem.public[-1].path).read_text())
        case.write_text(json.dumps(dict(data, capacity=data["capacity"] + 7)))
        registry.add_regressions(self.settings, self.key, [Case("restored-1", str(case), 5, REGRESSION)],
                                 failed_by=s["failed"], why="infeasible on restored-1 (replay)", actor="replay")
        rows = registry.regression_rows(self.settings, self.key)  # what the recheck ran, by name and by content
        registry.qualify(self.settings, self.key, s["qualified"], recheck={
            "ok": True, "sha256": s["qualified"], "regression": 1, "public": 2, "cases": 3, "time": 1.0,
            "regression_digest": registry.regression_evidence(self.settings, self.key)["digest"],
            "regression_cases": [r["name"] for r in rows], "inputs": [r["canonical"] for r in rows]},
            why="passed every gate of the paired run's common comparison (toyknap/R5)")
        registry.suspend(self.settings, self.key, s["suspended"], why="confirmed feasibility failure on val-3")
        damaged = registry.record_dir(self.settings, self.key, s["damaged"]) / "solve.py"
        damaged.chmod(0o644)
        damaged.write_text("# damaged\n")
        # the budget-reserve branch records an explicit deferral in the key folder
        (self.folder / dispositions.DEFERRED_FILE).write_text(json.dumps({s["file"]: {
            "reason": "the issue-13 reserve left no room in this batch", "run": "toyknap/R3"}}))
        # the evidence root: a paired run that reserved three archived hashes and never finalized (R1); a paired run
        # whose declared reduction dropped one and whose common comparison measured another (R2); a ledger naming
        # an archived hash with the run whose call records show who wrote it (R0)
        self.evidence = self.root / "worktree"
        runs = self.evidence / "runs" / "toyknap"
        self._json(runs / "R1" / "budget.json", {"contenders": {"historical_hashes": [
            s["budget"], s["compared"], s["reduced"]]}})
        self._json(runs / "R2" / "budget.json", {"contenders": {"historical_hashes": [s["compared"], s["reduced"]]}})
        arch = f"arch/{s['compared'][:12]}"
        self._json(runs / "R2" / "final" / "paired.json", {
            "contenders": ["control", arch], "historical": [{"name": arch, "sha256": s["compared"]}],
            "reductions": [{"dropped": f"arch/{s['reduced'][:12]}", "why": "900 s needed, 300 s left: the most "
                            "recently imported archived candidate (it stays awaiting qualification) leaves before "
                            "validation opens"}],
            "archived": [{"name": arch, "sha256": s["compared"], "outcome": "measured only",
                          "why": coordinator.UNKNOWN_AUTHORS}], "outcome": {"outcome": "keep"}})
        self.decision_id = "paired-1797000000000"
        self._json(runs / "R2" / "final" / "state.json", {
            "decisions": [{"id": self.decision_id, "kind": "paired", "time": 1797000000.0, "outcome": "keep",
                           "contenders": [self.incumbent, s["compared"]], "run": "toyknap/R2",
                           "scores": {s["compared"]: {"Q": 1.2}}}],
            "archived": [{"sha256": s["compared"], "outcome": "measured only", "why": coordinator.UNKNOWN_AUTHORS,
                          "comparison": "paired run's common comparison", "time": 1797000000.0}]})
        self._json(self.evidence / "state" / "releases" / "toyknap" / "ledger.json", {"slug": "toyknap", "versions": [
            {"version": "v1", "sha256": s["never"], "run": "toyknap/R0", "candidate": "c0", "reviews": []}]})
        (runs / "R0").mkdir(parents=True)
        (runs / "R0" / "calls.jsonl").write_text(json.dumps({"time": 1.0, "role": "a2", "model": ASTRA,
                                                              "answered": ASTRA}) + "\n")

    @staticmethod
    def _json(path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def collect(self) -> dict:
        rows = dispositions.collect(self.settings, evidence=[self.evidence], inventory=self.inventory_file)
        return {r["sha256"]: r for r in rows}


class EveryArchivedHashGetsOneDisposition(unittest.TestCase):
    def test_each_disposition_with_its_evidence_run_decision_and_authorship(self):
        b = Backlog(self)
        rows = b.collect()
        s = b.sha
        self.assertEqual(set(rows), set(s.values()))  # every archived hash once; the incumbent is none of them
        got = {tag: rows[sha]["disposition"] for tag, sha in s.items()}
        self.assertEqual(got, {"file": "deferred", "budget": "deferred", "never": "deferred", "reduced": "deferred",
                               "compared": "compared", "qualified": "qualified", "suspended": "suspended",
                               "failed": "excluded", "damaged": "excluded", "inventory": "excluded",
                               "report": "excluded"})
        # deferred: the explicit record, a budget-only paired run, the declared reduction, never offered
        self.assertIn("the issue-13 reserve left no room", rows[s["file"]]["why"])
        self.assertEqual(rows[s["file"]]["run"], "toyknap/R3")
        self.assertIn("budget.json", rows[s["budget"]]["why"])
        self.assertIn("no common comparison", rows[s["budget"]]["why"])
        self.assertEqual(rows[s["budget"]]["run"], "toyknap/R1")
        self.assertIn("declared reduction", rows[s["reduced"]]["why"])
        self.assertEqual(rows[s["reduced"]]["run"], "toyknap/R2")
        self.assertEqual((rows[s["never"]]["why"], rows[s["never"]]["run"]), (dispositions.NEVER_OFFERED, None))
        # compared: the decision that listed it, its outcome and the settlement
        compared = rows[s["compared"]]
        self.assertEqual((compared["decision"]["id"], compared["decision"]["outcome"], compared["run"]),
                         (b.decision_id, "keep", "toyknap/R2"))
        self.assertIn("measured only", compared["why"])
        self.assertNotIn("scores", json.dumps(compared))  # no score of any kind in a disposition
        # qualified and suspended: the registry's own evidence
        self.assertEqual(rows[s["qualified"]]["evidence"]["recheck"]["regression"], 1)
        self.assertIn("toyknap/R5", rows[s["qualified"]]["why"])
        self.assertIn("val-3", rows[s["suspended"]]["why"])
        # excluded: a recorded failure, unreadable bytes, the inventory's reasons
        self.assertIn("recorded failure", rows[s["failed"]]["why"])
        self.assertEqual(rows[s["failed"]]["evidence"]["failures"][0]["why"], "infeasible on restored-1 (replay)")
        self.assertIn("bytes", rows[s["damaged"]]["why"])
        self.assertIn("unsubmitted intermediate backup", rows[s["inventory"]]["why"])
        self.assertIn("smoke-run track finalist", rows[s["report"]]["why"])
        self.assertIsNone(rows[s["inventory"]]["status"])  # never a candidate
        # authorship: recorded, recovered from a ledger and its run's call records, or unknown WITH the reason
        self.assertEqual(rows[s["file"]]["authorship"]["status"], "known")
        never = rows[s["never"]]["authorship"]
        self.assertEqual((never["status"], never["models"]), ("known", [ASTRA]))
        self.assertTrue(any("author calls of run" in src for src in never["sources"]), never)
        unknown = rows[s["budget"]]["authorship"]
        self.assertEqual(unknown["status"], "unknown")
        self.assertIn("ledger", unknown["reason"])
        self.assertIn("/archive/budget/solve.py", unknown["reason"])  # the sighting that was searched
        # nothing was written by collecting
        self.assertFalse((b.folder / dispositions.DISPOSITIONS).exists())

    def test_the_deferred_file_is_read_tolerantly(self):
        sha, other = "a" * 64, "b" * 64
        for shape in ({sha: {"reason": "r", "run": "x/R"}}, {"hashes": {sha: {"why": "r", "run": "x/R"}}},
                      {"deferred": {sha: {"reason": "r", "run": "x/R"}}},
                      {"deferred": [{"sha256": sha, "reason": "r", "run": "x/R"}, {"sha256": other}]},
                      [{"sha256": sha, "reason": "r", "run": "x/R"}]):
            with self.subTest(shape=shape):
                found = dispositions.read_deferred(shape)
                self.assertEqual((found[sha]["reason"], found[sha]["run"]), ("r", "x/R"))


class RecordingIsAnIdempotentMigration(unittest.TestCase):
    def cli(self, b: Backlog, *extra: str) -> str:
        out = io.StringIO()
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(registry.location(b.settings))}), \
                contextlib.redirect_stdout(out):
            registry.main(["dispositions", "toyknap", "--evidence", str(b.evidence), "--inventory",
                           str(b.inventory_file), *extra])
        return out.getvalue()

    def test_dry_run_writes_nothing_record_writes_once_and_eligibility_never_moves(self):
        b = Backlog(self)
        reg = registry.location(b.settings)
        before, view = tree(reg), frozen(registry.view(b.settings, b.key))
        candidates = (b.folder / registry.CANDIDATES).read_bytes()
        report = self.cli(b)  # read-only report
        self.assertEqual(tree(reg), before)
        self.assertIn(f"{b.sha['compared'][:12]} compared", report)
        self.assertIn(b.decision_id, report)
        planned = self.cli(b, "--record", "--dry-run")
        self.assertEqual(tree(reg), before)  # byte-identical
        self.assertIn("would write", planned)
        self.assertIn(f"would attach authorship to {b.sha['never'][:12]}", planned)
        self.assertEqual(frozen(registry.view(b.settings, b.key)), view)
        events = len(registry.history(b.settings, b.key))
        self.cli(b, "--record", "--report", str(b.root / "report.json"))
        stored = json.loads((b.folder / dispositions.DISPOSITIONS).read_text())
        self.assertEqual(set(stored), set(b.sha.values()))
        self.assertEqual(stored[b.sha["budget"]]["disposition"], "deferred")
        self.assertEqual(len(json.loads((b.root / "report.json").read_text())), len(b.sha))
        added = [e for e in registry.history(b.settings, b.key)[events:]]
        self.assertEqual({e["action"] for e in added}, {"disposition"})
        self.assertEqual(len(added), len(b.sha))  # one event per new row
        attached = sorted((registry.record_dir(b.settings, b.key, b.sha["never"]) / "attachments")
                          .glob("*-authorship.json"))
        self.assertEqual(len(attached), 1)
        self.assertEqual(json.loads(attached[0].read_text())["models"], [ASTRA])  # an attachment: the record is immutable
        self.assertEqual(registry.record(b.settings, b.key, b.sha["never"])["info"]["authorship"]["status"], "unknown")
        # the recovered authorship reaches the comparison's review rule (an "unknown" recorded at import no longer
        # hides a later attachment): the hash can now be qualified with an opposite-family review
        self.assertEqual(registry.authorship(b.settings, b.key, b.sha["never"])["models"], [ASTRA])
        self.assertEqual(coordinator.recorded_authors(b.settings, b.key, b.sha["never"])["models"], [ASTRA])
        self.assertEqual(frozen(registry.view(b.settings, b.key)), view)
        self.assertEqual((b.folder / registry.CANDIDATES).read_bytes(), candidates)
        after = tree(reg)
        again = self.cli(b, "--record")  # a second run changes no byte
        self.assertEqual(tree(reg), after)
        self.assertIn("no change", again)
        self.assertEqual(frozen(registry.view(b.settings, b.key)), view)

    def test_a_changed_disposition_is_recorded_with_one_history_event(self):
        b = Backlog(self)
        dispositions.record(b.settings, dispositions.collect(b.settings, evidence=[b.evidence]), log=lambda m: None)
        stored = json.loads((b.folder / dispositions.DISPOSITIONS).read_text())
        events = len(registry.history(b.settings, b.key))
        # the never-offered hash is now reserved by a paired run that has not decided yet
        Backlog._json(b.evidence / "runs" / "toyknap" / "R7" / "budget.json",
                      {"contenders": {"historical_hashes": [b.sha["never"]]}})
        dispositions.record(b.settings, dispositions.collect(b.settings, evidence=[b.evidence]), log=lambda m: None)
        now = json.loads((b.folder / dispositions.DISPOSITIONS).read_text())
        self.assertEqual(now[b.sha["never"]]["run"], "toyknap/R7")
        self.assertEqual({s for s in now if now[s] != stored.get(s)}, {b.sha["never"]})  # only that row changed
        added = registry.history(b.settings, b.key)[events:]
        self.assertEqual([(e["action"], e["sha"]) for e in added], [("disposition", b.sha["never"])])


class ImportsNeverReplaceTheIncumbent(unittest.TestCase):
    def test_imports_and_recorded_dispositions_leave_eligibility_alone(self):
        root = Path(tempfile.mkdtemp(prefix="fora-dispositions-import-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        settings, problem = settings_at(root), toy_problem()
        key = registry.key_of(problem, settings)
        incumbent = complete(settings, problem, "# incumbent\nprint(1)\n", root)  # answers nothing: any solver beats it
        view = frozen(registry.view(settings, key))
        better = [engine.compose(GREEDY + f"\n# archived {n}\n") for n in range(3)]
        registry.import_candidate(settings, key, better[0].encode(), provenance={
            "source": "submission 2", "label": "submission 2", "authorship": KNOWN})
        (root / "one.py").write_text(better[1])
        registry.import_file(settings, problem, "toyknap", root / "one.py", label="a backup")
        package = root / "package"
        (package / "algorithms" / "toyknap").mkdir(parents=True)
        (package / "algorithms" / "toyknap" / "solve.py").write_text(better[2])
        (package / "manifest.json").write_text(json.dumps({"solvers": {"toyknap": {"sha256": releases.sha256(better[2])}}}))
        registry.import_package(settings, package, problems={"toyknap": problem}, label="submission 3",
                                log=lambda m: None)
        shas = [releases.sha256(t) for t in better]
        now = registry.view(settings, key)
        self.assertEqual(frozen(now), view)
        self.assertEqual(sorted(now["awaiting"]), sorted(shas))
        self.assertEqual(registry.contenders(settings, key), [])  # awaiting is never a contender
        for sha in shas:
            with self.assertRaises(registry.Refused):
                registry.publish(settings, key, sha, expected=now["token"], why="imported")
            with self.assertRaises(registry.Refused):
                registry.add_eligible(settings, key, sha, why="imported")
        rows = dispositions.collect(settings, evidence=[root])
        self.assertEqual({r["sha256"]: r["disposition"] for r in rows}, {sha: "deferred" for sha in shas})
        dispositions.record(settings, rows, log=lambda m: None)
        self.assertEqual(frozen(registry.view(settings, key)), view)
        self.assertEqual(registry.view(settings, key)["incumbent"], incumbent)


class AWinningArchiveStillNeedsTheApproval(unittest.TestCase):
    """The comparison path (tests.test_paired_archived): an archived entrant that wins the common comparison is
    qualified by it, but without the independent opposite-model approval it is not published."""

    def test_an_archived_winner_without_approval_is_not_published_and_its_disposition_names_the_decision(self):
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        sha = archive(h, "qwin", authors=(ASTRA,))
        h.values = {"qwin": 12.0}  # better than every other contender on the fresh suites
        llm.set_responder(responder(release=unavailable))  # the opposite-model approval never answers
        record = h.run()
        name = f"arch/{sha[:12]}"
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", name))
        self.assertEqual(row_of(record, sha)["outcome"], "qualified")
        self.assertIsNone(record["decision"]["released"])  # no independent approval: nothing published
        self.assertTrue(record["decision"].get("historical"))
        c5 = record["decision"]["c5"]
        self.assertEqual((c5["review"], c5["approval"]["decision"], c5["passed"]), ("PASS", "HOLD", False))
        self.assertIn("independent release approval", record["decision"]["why"])  # the checks passed, the approval not
        view = registry.view(h.base, key)
        self.assertEqual(view["incumbent"], incumbent)
        self.assertNotIn(sha, view["eligible"])
        decided = coordinator.load_state(h.run_dir / "final")["decisions"][-1]
        self.assertIn(sha, decided["contenders"])
        rows = {r["sha256"]: r for r in dispositions.collect(h.base, evidence=[h.tmp])}
        self.assertEqual(rows[sha]["disposition"], "qualified")
        self.assertEqual(rows[sha]["decision"]["id"], decided["id"])
        self.assertEqual(rows[sha]["run"], f"toyknap/{h.run_dir.name}")
        self.assertEqual(rows[sha]["authorship"]["models"], [ASTRA])


if __name__ == "__main__":
    unittest.main()


class EveryArchivedHashGetsOneRoute(unittest.TestCase):
    """Plan task 9, bullet 1: the ledger separates awaiting, qualified, suspended, diagnostic-only and ineligible
    archives (fora.dispositions.route), beside each disposition."""

    def test_each_archived_hash_gets_its_route_with_the_reason(self):
        b = Backlog(self)
        rows = b.collect()
        got = {tag: rows[sha]["route"] for tag, sha in b.sha.items()}
        self.assertEqual(got, {"file": "awaiting", "budget": "diagnostic-only", "never": "awaiting",
                               "reduced": "awaiting", "compared": "awaiting", "qualified": "qualified",
                               "suspended": "suspended", "failed": "ineligible", "damaged": "ineligible",
                               "inventory": "ineligible", "report": "ineligible"})
        self.assertIn("authorship", rows[b.sha["budget"]]["route_why"])
        self.assertIn("recorded failure", rows[b.sha["failed"]]["route_why"])
        out = io.StringIO()
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(registry.location(b.settings))}), \
                contextlib.redirect_stdout(out):
            registry.main(["dispositions", "toyknap", "--evidence", str(b.evidence), "--inventory",
                           str(b.inventory_file)])
        self.assertIn("routes: 4 awaiting, 1 qualified, 1 suspended, 1 diagnostic-only, 4 ineligible", out.getvalue())
        self.assertEqual(dispositions.route(b.settings, b.key, b.incumbent)["route"], "eligible")
