"""Qualification of archived candidates in the comparison (issue register 03: "each qualified version enters the same
comparison once"), offline: the paired fixture (tests.test_paired.Paired, the production C5 and release approval with
only the model transport faked), the coordinator harness for the release contest, temporary registries.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_archived.py' -v

An archived candidate imported as AWAITING qualification is never eligible through import. The paired run's common
comparison (and the release contest) measures it once, under the frozen protocol, with the same hard gates as every
contender; one that passes them and whose authorship is established is QUALIFIED whether it wins or not; one with a
confirmed feasibility failure is SUSPENDED; one whose authorship is unknown is measured but never qualified, eligible
or a winner. A qualified winner goes through the historical C5 path with the opposite-model release approval.
"""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, registry
from fora import release as releases
from fora.agents import a5_checker as a5
from fora.types import HOLD, OK, PASS, REGRESSION, REVISE, Candidate, Case, Report, RunResult
from tests.support import ROOT, make_ctx, registry_as_of
from tests.test_coord_flow import Harness
from tests.test_paired import ASTRA, OPUS, Paired, tagged
from tests.test_release_path import bindings


def archive(h: Paired, tag: str, *, authors: tuple = (ASTRA,), source: str = "submission 2") -> str:
    """Import a composed solver as an archived candidate awaiting qualification; `authors` empty: unknown."""
    key = registry.key_of(h.problem, h.base)
    text = engine.compose(tagged(tag))
    provenance = {"source": f"{source} ({tag})", "label": f"{source} {tag}"}
    if authors:
        provenance["authorship"] = registry._authorship(list(authors), [f"{source}: its author call records"])
    registry.import_candidate(h.base, key, text.encode(), provenance=provenance)
    sha = releases.sha256(text)
    view = registry.view(h.base, key)
    assert sha in view["awaiting"] and sha not in view["eligible"] and view["incumbent"] != sha  # never through import
    return sha


def row_of(record: dict, sha: str) -> dict:
    return next(r for r in record["archived"] if r["sha256"] == sha)


class ArchivedInThePairedComparison(unittest.TestCase):
    def setUp(self):
        self.h = Paired(self)
        self.inc = self.h.seed_incumbent("inc")
        self.key = registry.key_of(self.h.problem, self.h.base)

    def test_an_awaiting_candidate_qualifies_wins_and_passes_the_opposite_model_c5(self):
        h = self.h
        sha = archive(h, "qwin", authors=(ASTRA,))
        h.values = {"qwin": 12.0}  # better than every other contender on the fresh suites
        record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        self.assertEqual(budget["contenders"]["historical_hashes"].count(sha), 1)  # reserved once (issue 13)
        name = f"arch/{sha[:12]}"
        self.assertEqual(record["contenders"].count(name), 1)  # in the same comparison, once
        self.assertEqual(row_of(record, sha)["outcome"], "qualified", row_of(record, sha)["why"])
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", name))
        self.assertEqual((record["decision"]["released"], record["decision"]["historical"]), (name, True))
        approved = bindings(h.run_dir / "final" / "historical" / sha[:12], a5.APPROVAL)[0]
        self.assertEqual((approved["decision"], approved["author_models_used"], approved["reviewer_models_used"]),
                         (PASS, [ASTRA], [OPUS]))  # the model opposite its recorded authors
        self.assertEqual(approved["artifact_sha256"], sha)
        view = registry.view(h.base, self.key)
        self.assertEqual(view["incumbent"], sha)  # a comparison win and C5 published it, never the import
        self.assertIn("qualified", [e["action"] for e in registry.history(h.base, self.key)])

    def test_an_awaiting_candidate_that_passes_every_gate_is_qualified_even_when_it_loses(self):
        h = self.h
        sha = archive(h, "qlose")
        h.values = {"qlose": 9.9}  # feasible everywhere, a little worse: it loses
        record = h.run()
        self.assertEqual(row_of(record, sha)["outcome"], "qualified")
        self.assertNotEqual(record["outcome"]["winner"], f"arch/{sha[:12]}")
        view = registry.view(h.base, self.key)
        self.assertIn(sha, view["qualified"])
        self.assertNotIn(sha, view["eligible"])  # qualified for comparisons, not eligible for submission
        self.assertEqual(view["incumbent"], self.inc)
        listed = dict(registry.contenders(h.base, self.key))
        self.assertEqual(listed[sha]["status"], "qualified")  # the next comparison lists it once as qualified

    def test_an_awaiting_candidate_failing_a_restored_regression_is_suspended(self):
        h = self.h
        restored = Case("cordeau-like", h.variant("restored-1"), 5, REGRESSION, expected=h.witnessed("restored-1"))
        registry.add_regressions(h.base, self.key, [restored], why="restored from an earlier run's test kit")
        row_name = registry.regression_cases(h.base, self.key)[0].name
        sha = archive(h, "qbad")
        h.blocked = {"qbad": {row_name}}  # infeasible on the restored case only (issue 07: one required list, its id)
        h.values = {"qbad": 12.0, "inc-h": 11.0}  # it would win on quality; a nominee improves too
        record = h.run()
        row = row_of(record, sha)
        self.assertEqual(row["outcome"], "suspended", row["why"])
        self.assertIn("blocked", record["head_to_head"][record["contenders"].index(f"arch/{sha[:12]}")]["verdict"])
        view = registry.view(h.base, self.key)
        self.assertIn(sha, view["suspended"])
        self.assertNotIn(sha, view["awaiting"] + view["qualified"] + view["eligible"])
        self.assertEqual([f["name"] for f in registry.failures(h.base, self.key, sha)], [row_name])  # failed_by kept
        # the comparison's own settlement does not stop its winner's publication (issue 08 token)
        self.assertIsNotNone(record["decision"]["released"], record["decision"])
        self.assertEqual(view["incumbent"], record["decision"]["sha256"])

    def test_an_unknown_authorship_candidate_is_measured_but_never_qualified_eligible_or_a_winner(self):
        h = self.h
        sha = archive(h, "qanon", authors=())
        h.values = {"qanon": 12.0}  # the best on quality
        record = h.run()
        name = f"arch/{sha[:12]}"
        self.assertIn(name, record["contenders"])
        runs = coordinator.load_state(h.run_dir / "final")["decisions"][-1]
        self.assertIn(sha, runs["contenders"])  # measured in the common comparison
        self.assertNotEqual(record["outcome"]["winner"], name)
        self.assertIn(coordinator.UNKNOWN_AUTHORS, record["head_to_head"][record["contenders"].index(name)]["blockers"])
        self.assertEqual(row_of(record, sha)["outcome"], "measured only")
        view = registry.view(h.base, self.key)
        self.assertIn(sha, view["awaiting"])
        self.assertNotIn(sha, view["eligible"] + view["qualified"])
        self.assertEqual(view["incumbent"], self.inc)
        self.assertNotIn(sha, dict(registry.contenders(h.base, self.key)))


class ArchivedInTheReleaseContest(unittest.TestCase):
    """The release contest (a rebuilt version meets the registry's published one) qualifies awaiting candidates too,
    and its own qualification never blocks the publication of the version that won it."""

    def test_a_replacement_input_cannot_be_credited_to_an_earlier_archived_run(self):
        h = Harness(self)
        coordinator.save_state(h.ctx.run_dir, coordinator.new_state("toyknap", "r1"))
        run = coordinator._Run(h.problem, h.ctx)
        settings, key = h.ctx.settings, run.key
        authors = registry._authorship([ASTRA], ["test archive"])
        entry = registry.import_candidate(settings, key, b"# archived\n",
                                          provenance={"source": "test", "authorship": authors})
        case = Case("original", h.variant("original"), 60, REGRESSION, expected=h.witnessed("original"))
        run.kit = replace(h.kit, regression=[case])
        required = run.required_set()
        cases = [*h.problem.public, *required[0]]
        report = Report([RunResult(c.name, c.kind, OK, "", 10.0, None, 0.1, c.time_limit) for c in cases])
        Path(case.path).write_bytes(Path(h.variant("replacement")).read_bytes())
        registry.add_regressions(settings, key, [replace(case, name="new-regression", time_limit=5)])
        settled = run.settle_archived({"runs": {"old": [report]}}, cases, {"old": entry | {"authors": authors}},
                                      required=required)
        self.assertEqual(settled[0]["outcome"], "not qualified")
        self.assertIn("input content changed", settled[0]["why"])
        self.assertIn(entry["sha256"], registry.view(settings, key)["awaiting"])
        self.assertEqual(registry.authorizations(settings, key, entry["sha256"]), [])

    def test_the_release_contest_qualifies_an_awaiting_candidate_and_publishes_the_winner(self):
        h = Harness(self)
        self.assertEqual(coordinator.baseline_phase(h.problem, h.ctx)["status"], "released")
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        published = registry.view(settings, key)["incumbent"]
        text = engine.compose(tagged("arch-ok"))
        registry.import_candidate(settings, key, text.encode(), provenance={
            "source": "submission 2", "label": "submission 2",
            "authorship": registry._authorship([ASTRA], ["submission 2: its author call records"])})
        sha = releases.sha256(text)
        self.assertIn(sha, registry.view(settings, key)["awaiting"])
        h.outcome = lambda tag, c: (OK, 12.0) if tag.startswith("m1b2") else (OK, 10.0)  # a better rebuild
        ctx2 = make_ctx(None, tmp=h.tmp / "runs" / "toyknap" / "r2")
        ctx2.settings.root = h.tmp
        ctx2.memory = mock.MagicMock()
        state2 = coordinator.baseline_phase(h.problem, ctx2)
        self.assertEqual(state2["status"], "released")
        rows = state2.get("archived") or []
        self.assertEqual([(r["sha256"], r["outcome"]) for r in rows], [(sha, "qualified")], rows)
        view = registry.view(settings, key)
        self.assertIn(sha, view["qualified"])
        self.assertNotIn(sha, view["eligible"])
        self.assertNotIn(view["incumbent"], (published, sha))  # the rebuild won and was published


def designated_paired_run(test: unittest.TestCase) -> tuple[Paired, dict, dict, str]:
    """A first paired run whose every nominee fails a known-feasible gate: the finalize designates the best available
    solver (decision 3). Returns (fixture, record, the registry key, the designated hash)."""
    h = Paired(test)
    h.blocked = {"opus-author": {"o-tiny-a", "g-tiny-a"}, "gpt-author": {"o-tiny-a", "g-tiny-a"}}
    record = h.run()
    key = registry.key_of(h.problem, h.base)
    sha = record["fallback"]["sha256"]
    test.assertEqual(registry.fallback(h.base, key)["sha256"], sha)
    return h, record, key, sha


def track_run(h: Paired, track: str) -> coordinator._Run:
    """A later run's track (a paired track of the same key) over the fixture's registry."""
    ctx = make_ctx(None, tmp=h.tmp / "runs" / "toyknap" / "R2" / track, overrides={"run": {"track": track}})
    ctx.settings.root = h.tmp
    return coordinator._Run(h.problem, ctx)


class DesignationLineage(unittest.TestCase):
    """Plan task 2, bullet 2: a designation saves who made the bytes, where and under which code, with the hash-bound
    reviews; records designated before are backfilled by attachments (dry run by default, idempotent). An authorship
    record never upgrades a verdict, and nothing here changes eligibility."""

    def test_a_paired_designation_records_the_source_track_phase_revision_authors_and_bound_reviews(self):
        h, record, key, sha = designated_paired_run(self)
        entry = registry.record(h.base, key, sha)
        info = entry["info"]
        track = info["lineage"]["track"]
        self.assertIn(track, ("opus-author", "gpt-author"))
        self.assertEqual(info["run"], f"toyknap/R1/{track}")  # never "toyknap/R1/final": the author is kept
        self.assertEqual(info["lineage"]["paired_run"], "toyknap/R1")
        self.assertIn(info["lineage"]["phase"], ("baseline", "improve"))
        self.assertTrue(info["lineage"]["generation"]["code_digest"])
        self.assertEqual(info["provenance"]["generating_run"], f"toyknap/R1/{track}")
        self.assertNotIn("review_status", info["provenance"])  # a designation is no release approval
        authors = [OPUS] if track == "opus-author" else [ASTRA]
        self.assertEqual(info["authorship"]["models"], authors)
        self.assertEqual(registry.authorship(h.base, key, sha)["status"], "known")
        bound = [r for r in info["lineage"]["reviews"]]
        self.assertTrue(bound and all(r["artifact_sha256"] == sha for r in bound))
        self.assertTrue(set(entry["reviews"]) >= {r["binding"] for r in bound})  # the bound records were copied
        self.assertEqual(coordinator.recorded_authors(h.base, key, sha)["models"], authors)
        # the next run: the author's own track may repair it, the other track may not
        mine, other = (track, "gpt-author" if track == "opus-author" else "opus-author")
        self.assertTrue(track_run(h, mine).seed_allowed(sha))
        self.assertFalse(track_run(h, other).seed_allowed(sha))

    def old_style(self, h: Paired, key: dict, track: str) -> str:
        """A designation recorded the way it was before lineage existed: the track's own candidate, recorded as made
        in "<slug>/<run>/final" with no review and no authorship."""
        folder = h.run_dir / track
        for entry in reversed(h.state(track)["candidates"]):  # its newest candidate the registry holds no record of
            cand = Candidate.from_dict(json.loads((folder / entry["path"]).read_text()))
            text = (folder / "solutions" / cand.id / "solve.py").read_text()
            if registry.record(h.base, key, releases.sha256(text)) is None:
                break
        else:
            self.fail(f"every candidate of {track} is recorded already")
        registry.save_record(h.base, key, text.encode(), info={"candidate": cand.id, "origin": cand.origin,
                                                              "method": cand.method, "run": "toyknap/R1/final"},
                             parent={"candidate.json": folder / entry["path"]})
        return releases.sha256(text)

    def test_the_backfill_is_a_dry_run_by_default_idempotent_and_upgrades_no_verdict(self):
        from fora import lineage
        from tests.test_dispositions import tree

        h, _record, key, _sha = designated_paired_run(self)
        old = self.old_style(h, key, "gpt-author")
        registry.suspend(h.base, key, old, why="a confirmed failure (test)", actor="test")
        self.assertEqual(registry.authorship(h.base, key, old)["status"], "unknown")
        self.assertFalse(track_run(h, "gpt-author").seed_allowed(old))  # the lost author: refused everywhere
        view0, before = registry.view(h.base, key), tree(registry.location(h.base))
        rows = {r["sha256"]: r for r in lineage.backfill(h.base, ["toyknap"])}
        self.assertEqual(tree(registry.location(h.base)), before)  # the dry run writes nothing
        row = rows[old]
        self.assertEqual((row["outcome"], row["attach"]), ("would attach", ["lineage", "authorship"]))
        self.assertEqual(row["lineage"]["source_run"], "toyknap/R1/gpt-author")
        self.assertEqual(row["lineage"]["authors"]["models"], [ASTRA])
        rows = {r["sha256"]: r for r in lineage.backfill(h.base, ["toyknap"], apply=True)}
        self.assertEqual(rows[old]["outcome"], "attached")
        self.assertEqual(registry.authorship(h.base, key, old)["models"], [ASTRA])
        self.assertTrue(track_run(h, "gpt-author").seed_allowed(old))
        self.assertFalse(track_run(h, "opus-author").seed_allowed(old))
        after = tree(registry.location(h.base))
        again = {r["sha256"]: r for r in lineage.backfill(h.base, ["toyknap"], apply=True)}
        self.assertEqual(again[old]["outcome"], "already recorded")
        self.assertEqual(tree(registry.location(h.base)), after)  # repeated: no duplicate attachment
        view = registry.view(h.base, key)
        self.assertEqual({k: view[k] for k in ("generation", "token", "incumbent", "eligible", "suspended")},
                         {k: view0[k] for k in ("generation", "token", "incumbent", "eligible", "suspended")})
        self.assertIn(old, view["suspended"])  # never un-suspended
        reviews = [r["decision"] for r in lineage.recorded(h.base, key, old)[-1]["reviews"]]
        self.assertTrue(all(d in (PASS, REVISE, HOLD) for d in reviews))  # verdicts as recorded, nothing upgraded

    def test_a_changed_byte_or_a_mismatched_author_binding_establishes_nothing(self):
        from fora import lineage

        h, _record, key, _sha = designated_paired_run(self)
        old = self.old_style(h, key, "gpt-author")
        info = registry.record(h.base, key, old)["info"]
        # a changed byte: no run folder holds these bytes as that candidate
        self.assertEqual(lineage.lineage_of(h.base, "toyknap", "0" * 64, info["candidate"])["status"], "not found")
        # a binding bound to these bytes that names authors of another family than the run's author calls
        reviews = h.run_dir / "gpt-author" / "reviews"
        (reviews / "C9-1.binding.json").write_text(json.dumps({
            "checkpoint": "C2", "decision": PASS, "subject": info["candidate"], "artifact_sha256": old,
            "author_models_used": [OPUS], "reviewer_models_used": [ASTRA]}))
        found = lineage.lineage_of(h.base, "toyknap", old, info["candidate"])
        self.assertEqual(found["authors"]["status"], "unknown")
        self.assertTrue(any("mismatched author binding" in r["why"] for r in found["rejected"]))
        row = {r["sha256"]: r for r in lineage.backfill(h.base, ["toyknap"], apply=True)}[old]
        self.assertEqual(row["attach"], ["lineage"])  # the lineage is kept, no authorship is invented
        self.assertEqual(registry.authorship(h.base, key, old)["status"], "unknown")


LIVE_RUNS = ROOT.parent / "AgenticOR-five" / "runs"
LIVE_REGISTRY = ROOT.parent / "registry"
DESIGNATED = {  # plan task 2: the two designations whose authors were lost ("<slug>/final"), and what the runs show
    "hoffman1993": ("7264e2b0911e84fc58fdf16ebb575b16d8c26487e9009b601503487468378bfb",
                    "hoffman1993/20261222-045407/gpt-author", [ASTRA], [("C1", REVISE)]),
    "stocksim2026": ("ba44c6eddaac08633d4a763fa255c31a905be992926be3de1ac1348621e1ce89",
                     "stocksim2026/20261222-045427/opus-author", [OPUS], [("C2", PASS)]),
}


@unittest.skipUnless(all((LIVE_REGISTRY / s).is_dir() and (LIVE_RUNS / s).is_dir() for s in DESIGNATED),
                     "the live registry and runs snapshot are not beside this worktree")
class LiveDesignationBackfill(unittest.TestCase):
    """The Hoffman and StockSim designations, on a COPY of their registry keys (records, eligibility, designation;
    the large regression folders are left out); the live runs are only read."""

    def test_the_two_designations_recover_their_authors_in_a_copy_and_stay_as_they_were(self):
        import os
        import shutil
        import tempfile
        from pathlib import Path

        from fora import config, lineage
        from tests.test_dispositions import tree

        tmp = Path(tempfile.mkdtemp(prefix="fora-lineage-live-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        copy = tmp / "registry"
        for slug in DESIGNATED:
            shutil.copytree(LIVE_REGISTRY / slug, copy / slug, ignore=shutil.ignore_patterns("regression", "exposure*"))
        for path in copy.rglob("*"):  # records are made read-only; the copy must be writable to attach
            path.chmod(path.stat().st_mode | 0o200)
        registry_as_of(copy)  # the live keys have their authors since, and Hoffman another designation
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(copy)}):
            settings = config.load()
            self.assertEqual(registry.location(settings), copy)
            views = {s: registry.view(settings, registry.keys(settings, s)[0]) for s in DESIGNATED}
            before = tree(copy)
            rows = {r["sha256"]: r for r in lineage.backfill(settings, list(DESIGNATED))}
            self.assertEqual(tree(copy), before)  # dry run
            for slug, (sha, source, authors, reviews) in DESIGNATED.items():
                row = rows[sha]
                self.assertTrue(row["designated"])
                self.assertEqual((row["outcome"], row["attach"]), ("would attach", ["lineage", "authorship"]))
                self.assertEqual(row["lineage"]["source_run"], source)
                self.assertEqual(row["lineage"]["authors"]["models"], authors)
                self.assertEqual([(r["checkpoint"], r["decision"]) for r in row["lineage"]["reviews"]], reviews)
            lineage.backfill(settings, list(DESIGNATED), apply=True)
            after = tree(copy)
            again = {r["sha256"]: r for r in lineage.backfill(settings, list(DESIGNATED), apply=True)}
            self.assertEqual(tree(copy), after)  # idempotent: no duplicate
            for slug, (sha, _source, authors, _reviews) in DESIGNATED.items():
                key = registry.keys(settings, slug)[0]
                self.assertEqual(again[sha]["outcome"], "already recorded")
                self.assertEqual(registry.authorship(settings, key, sha)["models"], authors)
                view = registry.view(settings, key)
                self.assertEqual(view["suspended"], views[slug]["suspended"])  # suspended stay suspended
                self.assertEqual((view["generation"], view["token"], view["eligible"], view["incumbent"]),
                                 (views[slug]["generation"], views[slug]["token"], views[slug]["eligible"],
                                  views[slug]["incumbent"]))
                self.assertNotIn(sha, view["eligible"])  # a REVISE / C2-only verdict upgraded nothing
            sha, key = DESIGNATED["hoffman1993"][0], registry.keys(settings, "hoffman1993")[0]
            other = next(s for s in registry.records(settings, key) if s != sha)
            registry.set_fallback(settings, key, other, tier="fallback", why="another solver ranked first")
            row = {r["sha256"]: r for r in lineage.backfill(settings, ["hoffman1993"])}[sha]
            self.assertEqual((row["designated"], row["outcome"]), (False, "already recorded"))  # it moved: they stay


if __name__ == "__main__":
    unittest.main()
