"""The release path (issues 01, 07, 08, 10 and 17 of the FrontierOR issue register), offline: the production C5 checks
and the production release approval with only the model transport faked (tests.test_paired.Paired), the coordinator
harness (tests.test_coord_flow.Harness), temporary registries, Docker faked where a test needs it.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_release_path.py' -v

01  C5 keeps the deterministic checks and the independent approval apart: a clean winner (new or historical) is
    approved by the model opposite its actual authors; a missing, same-family, audit-only or other-bytes approval holds.
07  One immutable required regression list (both tracks and the registry; deduplicated by content; unique ids) runs
    natively, in Docker and in a rollback's recheck, on both winner paths; missing required evidence holds.
08  The comparison's token is carried through C5 into the publication: any registry change meanwhile holds it (the
    comparison's own suspension of its incumbent excepted, captured under the key's lock).
10  A first release is eligible only when qualified (the independent test minimum, complete references, reviews, C5),
    in every run mode; it records absolute results and claims no gain.
17  The submission manifest carries each solver's lineage from its registry record, the packaging commit apart, and
    verify() rechecks lineage, fallback flags and full SHA-256s.
"""

import json
import shutil
import tempfile
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, docker_gate, llm, registry, submission, suites
from fora import release as releases
from fora.agents import a5_checker as a5
from fora.types import (ADV_VALIDATION, HOLD, HOST_SLEPT, OK, PASS, REGRESSION, VALIDATION, Case, Kit, Report, Review,
                        RunResult)
from tests.support import toy_problem
from tests.test_coord_flow import Harness
from tests.test_paired import ASTRA, OPUS, Paired, approval, responder, tag_of
from tests.test_registry_submission import two_problem_data

CLAUDE_ALIAS = "claude-opus-5-5-20261201"  # a Claude model answering under another id: same family as Opus


def bindings(folder: Path, checkpoint: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((Path(folder) / "reviews").glob(f"{checkpoint}-*.binding.json"))]


def unavailable(role, messages, model):
    raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)


class Recording(Paired):
    """The paired fixture, recording every evaluation (tag, case names, folder) and giving each track its own A5
    regression cases (`track_regression`)."""

    def __init__(self, test, **kw):
        self.runs: list[tuple[str, list[str], str]] = []
        self.track_regression: dict[str, list[Case]] = {}
        self.replayed: list[list[str]] = []
        super().__init__(test, **kw)

    def evaluate(self, source, cases, *, slug, python, checker, workers=2, keep=None):
        self.runs.append((tag_of(source), [c.name for c in cases], str(keep or "")))
        return super().evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)

    def prepare(self, problem, ctx):
        ctx.ask("a5:verifier", [{"role": "user", "content": "kit"}])
        return replace(self.kit, regression=list(self.track_regression.get(ctx.run_dir.name, [])))

    def replay(self, problem, source, cases=None, *, root, keep=None, log=print):
        self.replayed.append([c.name for c in cases or []])
        return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="feasible", objective=10.0, claimed=10.0,
                                 seconds=1.0, limit=c.time_limit, checked=True) for c in cases or []])

    def c5_native(self, marker: str) -> list[str]:
        """The case names of the C5 native run whose folder contains `marker`."""
        found = [names for _, names, keep in self.runs if marker in keep and keep.endswith("native")]
        return found[-1] if found else []


# ------------------------------------------------------------------------------------------------- issue 01


class IndependentApprovalTests(unittest.TestCase):
    """Issue 01: after the deterministic C5 checks pass, the release review of the model opposite the actual authors
    approves the exact bytes; anything else holds. The production review code runs; only the transport is faked."""

    def paired(self, *, release=None, wrap=None):
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "opus-author-m1-h": 12.0, "gpt-author-m1-h": 11.5}
        llm.set_responder(responder(release=release))
        if wrap is None:
            record = h.run()
        else:
            with mock.patch.object(a5, "review_release", side_effect=wrap):
                record = h.run()
        return h, record, incumbent

    def held(self, h: Paired, record: dict, incumbent: str) -> dict:
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", "O/fresh"))
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["outcome"], "hold")
        self.assertIn("independent release approval", record["decision"]["why"])
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], incumbent)  # the eligible incumbent stays
        found = bindings(h.run_dir / "final", a5.APPROVAL)
        self.assertEqual([b["decision"] for b in found], [HOLD])
        return found[0]

    def test_a_new_winner_passes_the_real_c5_with_an_opposite_model_approval(self):
        h, record, _ = self.paired()
        self.assertEqual(record["decision"]["released"], "O/fresh")
        checks = bindings(h.run_dir / "final", "C5")[0]
        self.assertTrue(checks["deterministic"])
        self.assertEqual(checks["reviewer_models_used"], [])  # the checks made no model call: never an approval
        approved = bindings(h.run_dir / "final", a5.APPROVAL)[0]
        self.assertEqual((approved["decision"], approved["reviewer_models_used"], approved["author_models_used"]),
                         (PASS, [ASTRA], [OPUS]))
        self.assertTrue(approved["independent"])
        self.assertEqual(approved["artifact_sha256"], record["decision"]["sha256"])
        self.assertEqual(len(approved["artifact_sha256"]), 64)
        self.assertTrue(approved["replay"]["native"] and approved["environment"]["key_id"])
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], record["decision"]["sha256"])

    def test_a_missing_approval_holds(self):
        h, record, incumbent = self.paired(release=unavailable)
        approved = self.held(h, record, incumbent)
        self.assertEqual(approved["reviewer_models_used"], [])
        self.assertIn("no reviewer model answered", approved["not_independent"])
        kept = json.loads((h.run_dir / "final" / "reviews" / "C5A-1.json").read_text())
        self.assertFalse(kept["evidence"]["approval"]["answered"])

    def test_a_same_family_approval_holds(self):
        h, record, incumbent = self.paired(
            release=lambda role, messages, model: (approval(messages), {"answered_model": CLAUDE_ALIAS}))
        approved = self.held(h, record, incumbent)
        self.assertEqual(approved["reviewer_models_used"], [CLAUDE_ALIAS])
        self.assertFalse(approved["independent"])
        self.assertIn("self-review", approved["not_independent"])

    def test_an_audit_alone_never_stands_in_for_the_approval(self):
        original = a5.review_release

        def checks_with_an_audit(*args, **kw):  # a verifier dispute audited during the checks (role a5:audit)
            review = original(*args, **kw)
            args[5].ask("a5:audit", [{"role": "user", "content": "audit a verifier dispute"}])
            return review

        h, record, incumbent = self.paired(release=unavailable, wrap=checks_with_an_audit)
        checks = bindings(h.run_dir / "final", "C5")[0]
        self.assertEqual(checks["reviewer_models_used"], [ASTRA])  # A5's model DID answer during C5: the audit
        approved = self.held(h, record, incumbent)
        self.assertEqual(approved["reviewer_models_used"], [])  # ... which is no approval
        self.assertIn("no reviewer model answered", approved["not_independent"])

    def test_an_approval_of_other_bytes_holds(self):
        h, record, incumbent = self.paired(release=lambda role, messages, model: approval(messages, sha="0" * 64))
        self.held(h, record, incumbent)
        kept = json.loads((h.run_dir / "final" / "reviews" / "C5A-1.json").read_text())
        self.assertEqual((kept["evidence"]["approval"]["sha256"], kept["evidence"]["approval"]["bound"]), ("0" * 64, False))

    def test_the_coordinator_rejects_an_approval_naming_other_bytes_in_any_mode(self):
        h = Harness(self)  # single track: the coordinator's own check of the named hash, behind A5's
        h.reviews[a5.APPROVAL] = [Review(a5.APPROVAL, PASS, "subject", evidence={"approval": {"sha256": "0" * 64}})]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        first = state["releases"][0]
        self.assertEqual((first["passed"], first["outcome"], first["approval"]["decision"]), (False, "hold", HOLD))
        found = bindings(h.ctx.run_dir, a5.APPROVAL)[0]
        self.assertTrue(found["unbound"])
        self.assertEqual(found["decision"], HOLD)


class HistoricalApprovalTests(unittest.TestCase):
    """Issue 01 for a historical winner: its authorship is recovered from its registry record; the reviewer is the
    track whose A5 is the model opposite those authors; authorship that cannot be established holds."""

    def historical(self, authors, *, release=None):
        h = Paired(self)
        shas = {"old": h.seed_incumbent("old", authors=authors), "current": h.seed_incumbent("inc")}
        h.values = {"old": 12.0}
        llm.set_responder(responder(release=release))
        record = h.run()
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", f"hist/{shas['old'][:12]}"))
        return h, record, shas, registry.key_of(h.problem, h.base)

    def test_a_historical_winner_passes_the_real_c5_approved_opposite_its_recovered_authors(self):
        for authors, track, reviewer in (((OPUS,), "opus-author", ASTRA), ((ASTRA,), "gpt-author", OPUS)):
            with self.subTest(authors=authors):
                h, record, shas, key = self.historical(authors)
                self.assertEqual(record["decision"]["released"], f"hist/{shas['old'][:12]}")
                self.assertEqual(record["decision"]["reviewer_track"], track)
                folder = h.run_dir / "final" / "historical" / shas["old"][:12]
                approved = bindings(folder, a5.APPROVAL)[0]
                self.assertEqual((approved["decision"], approved["author_models_used"], approved["authorship"],
                                  approved["reviewer_models_used"]), (PASS, list(authors), "recovered", [reviewer]))
                self.assertTrue(approved["independent"])
                self.assertEqual(approved["artifact_sha256"], shas["old"])  # the exact historical bytes
                self.assertEqual(registry.view(h.base, key)["incumbent"], shas["old"])

    def test_a_historical_winner_without_recoverable_authorship_holds(self):
        h, record, shas, key = self.historical(())
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["outcome"], "hold")
        self.assertIn("authorship", record["decision"]["why"])
        self.assertEqual(registry.view(h.base, key)["incumbent"], shas["current"])
        self.assertFalse((h.run_dir / "final" / "historical" / shas["old"][:12] / "reviews").exists())  # no C5 ran

    def test_a_same_family_approval_of_a_historical_winner_holds(self):
        h, record, shas, key = self.historical(
            (OPUS,), release=lambda role, messages, model: (approval(messages), {"answered_model": CLAUDE_ALIAS}))
        self.assertIsNone(record["decision"]["released"])
        approved = bindings(h.run_dir / "final" / "historical" / shas["old"][:12], a5.APPROVAL)[0]
        self.assertEqual(approved["decision"], HOLD)
        self.assertIn("self-review", approved["not_independent"])
        self.assertEqual(registry.view(h.base, key)["incumbent"], shas["current"])


# ------------------------------------------------------------------------------------------------- issue 07


class RequiredRegressionTests(unittest.TestCase):
    """Issue 07: one immutable list of required regressions from both tracks and the registry."""

    def material(self, root: Path, settings, problem) -> dict:
        """Two same-name cases with different content (one per track), one input present in both tracks under two
        names (keys reordered), and a registry-only witness; every case known feasible with a witness."""
        base = json.loads(Path(problem.public[-1].path).read_text())
        folder = root / "regression-material"
        folder.mkdir(parents=True, exist_ok=True)

        def case(name: str, data: dict, file: str | None = None) -> Case:
            path = folder / f"{file or name}.json"
            path.write_text(json.dumps(data))
            witness = folder / f"{file or name}.witness.json"
            witness.write_text(json.dumps({"objective_value": 1.0, "chosen": []}))
            return Case(name, str(path), 5, REGRESSION, expected={"feasible": True, "witness": str(witness)})

        same = dict(base, capacity=base["capacity"] + 303)
        out = {"opus-author": [case("shared", dict(base, capacity=base["capacity"] + 101), "shared-o"),
                               case("input-c", same, "input-c-o")],
               "gpt-author": [case("shared", dict(base, capacity=base["capacity"] + 202), "shared-g"),
                              case("input-c-renamed", dict(reversed(list(same.items()))), "input-c-g")]}
        only = case("registry-only", dict(base, capacity=base["capacity"] + 404))
        registry.suspend(settings, registry.key_of(problem, settings), "f" * 64, why="a confirmed failure elsewhere",
                         witnesses=[only])
        return out

    def check(self, names: list[str], registry_names: list[str]) -> None:
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("shared", names)
        self.assertTrue(any(n.startswith("shared~") for n in names), names)  # the other track's same-name case
        self.assertEqual(sum(1 for n in names if n.startswith("input-c")), 1, names)  # an identical input runs once
        self.assertTrue(set(registry_names) <= set(names))  # the registry-only case runs too

    def test_the_list_is_deduplicated_by_content_with_unique_ids(self):
        root = Path(tempfile.mkdtemp(prefix="fora-required-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        settings = config.load()
        settings.root = root
        problem = toy_problem()
        kits = self.material(root, settings, problem)
        bare = Kit(invariants=[], verifier="", tiny=[], stress=[])
        required, record = coordinator.required_regressions(
            problem, settings, [(n, replace(bare, regression=kits[n])) for n in ("opus-author", "gpt-author")],
            reserved={c.name for c in problem.public})
        self.assertIsInstance(required, tuple)  # immutable
        names = [c.name for c in required]
        self.check(names, [c.name for c in registry.regression_cases(settings, registry.key_of(problem, settings))])
        self.assertEqual(len(required), 4)
        entry = next(e for e in record["cases"] if e["id"] == "input-c")
        self.assertEqual(sorted(entry["sources"]), ["gpt-author:input-c-renamed", "opus-author:input-c"])
        self.assertFalse(record["problems"])
        self.assertEqual(len(record["digest"]), 64)
        gone = replace(kits["opus-author"][0], expected={"feasible": True, "witness": str(root / "gone.json")})
        _, broken = coordinator.required_regressions(problem, settings, [("kit", replace(bare, regression=[gone]))])
        self.assertTrue(any("expected result" in p for p in broken["problems"]))

    def paired(self, *, historical: bool, missing: bool = False) -> tuple[Recording, dict]:
        h = Recording(self, sets=["run.docker=true"])
        kits = self.material(h.tmp, h.base, h.problem)
        if missing:  # a required expected result that is gone
            kits["opus-author"][1] = replace(kits["opus-author"][1], expected={"feasible": True,
                                                                               "witness": str(h.tmp / "gone.json")})
        h.track_regression = kits
        if historical:
            h.seed_incumbent("old")
            h.values = {"old": 12.0}
        h.seed_incumbent("inc")
        h.values |= {"inc-h": 11.0, "opus-author-m1-h": 12.0 if not historical else 10.0}
        with mock.patch.object(docker_gate, "available", return_value=True), \
                mock.patch.object(docker_gate, "replay", side_effect=h.replay):
            record = h.run()
        return h, record

    def test_both_winner_paths_run_the_same_complete_list_natively_and_in_docker(self):
        for historical in (False, True):
            with self.subTest(historical=historical):
                h, record = self.paired(historical=historical)
                self.assertTrue(record["decision"]["released"], record["decision"])
                marker = "/final/historical/" if historical else "/final/release/"
                native = h.c5_native(marker)
                key = registry.key_of(h.problem, h.base)
                registry_names = [c.name for c in registry.regression_cases(h.base, key)]
                required = [n for n in native if n in {"shared", "input-c", "input-c-renamed", *registry_names}
                            or n.startswith("shared~")]
                self.check(required, registry_names)
                self.assertEqual(len(required), 4)
                docker = h.replayed[-1]
                self.assertTrue(set(required) <= set(docker), (required, docker))  # the same list in the image
                c5 = record["release"]
                self.assertEqual(c5["required_regressions"]["count"], 4)

    def test_missing_required_evidence_holds(self):
        h, record = self.paired(historical=False, missing=True)
        self.assertIsNone(record["decision"]["released"])
        self.assertTrue(any("required regression evidence unavailable" in why for why in record["release"]["hold"]))
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], h.pin["sha256"])

    def test_a_partial_docker_report_cannot_approve_a_winner(self):
        replay = Recording.replay

        def partial(*args, **kwargs):
            report = replay(*args, **kwargs)
            return Report([r for r in report.results if r.kind != REGRESSION])

        with mock.patch.object(Recording, "replay", partial):
            h, record = self.paired(historical=False)
        self.assertIsNone(record["decision"]["released"])
        self.assertFalse(record["release"]["approval"]["requested"])
        self.assertIn("requested Docker cases and limits", " ".join(record["release"]["hold"]))
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], h.pin["sha256"])

    def test_replay_coverage_includes_limits_kind_and_multiplicity(self):
        case = Case("one", "", 5, REGRESSION)
        row = RunResult("one", REGRESSION, OK, "", 1, 1, 0.1, 5)
        for rows in ([], [row, row], [replace(row, limit=50)], [replace(row, kind=VALIDATION)]):
            self.assertFalse(coordinator._replay_matches([case], Report(rows)))

    def test_a_rollback_rechecks_the_same_list(self):
        h = Harness(self)
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        kits = self.material(h.tmp, settings, h.problem)
        earlier = registry.save_record(settings, key, b"def solve(i, t):\n    return {}\n", info={})["sha256"]
        registry.add_eligible(settings, key, earlier, why="an earlier verified version")
        run = coordinator._Run(h.problem, h.ctx)
        run.kit = Kit(invariants=[], verifier="", tiny=[], stress=[], regression=kits["opus-author"])
        run.regression_kits = [("gpt-author", Kit(invariants=[], verifier="", tiny=[], stress=[],
                                                  regression=kits["gpt-author"]))]
        seen = {}

        def recheck(settings_, slug, problem, python, text, *, extra=(), workers=2, required=None, **_):  # keep= (21)
            seen["required"] = required
            return {"ok": False, "failed": [], "unmeasured": ["(not run in this test)"]}

        with mock.patch.object(releases, "recheck", side_effect=recheck):
            run.fallback("a test of the rollback's recheck")
        required, record = run.required_set()
        # what recheck runs: the very list C5 runs (issue 07: passed as it is, never rebuilt by name)
        self.assertEqual([c.name for c in seen["required"][0]], [c.name for c in required])
        self.assertEqual(seen["required"][1]["digest"], record["digest"])
        run.kit = replace(run.kit, regression=[replace(kits["opus-author"][0], expected={
            "feasible": True, "witness": str(h.tmp / "gone.json")})])
        seen.clear()
        with mock.patch.object(releases, "recheck", side_effect=recheck):
            self.assertIsNone(run.fallback("required evidence is missing"))
        self.assertEqual(seen, {})  # held before any recheck


# ------------------------------------------------------------------------------------------------- issue 08


class ComparisonTokenTests(unittest.TestCase):
    """Issue 08: the comparison's registry token is carried through C5 into the atomic publication."""

    def paired(self, during_c5):
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "opus-author-m1-h": 12.0, "gpt-author-m1-h": 11.5}

        def release(role, messages, model):  # the approval is requested during C5, after its checks
            during_c5(h)
            return approval(messages)

        llm.set_responder(responder(release=release))
        return h, h.run(), incumbent

    def assert_held(self, h: Paired, record: dict, incumbent: str) -> dict:
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", "O/fresh"))
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["outcome"], "hold")
        self.assertIn("new comparison is required", record["decision"]["why"])
        key = registry.key_of(h.problem, h.base)
        view = registry.view(h.base, key)
        self.assertEqual(view["incumbent"], incumbent)  # the old winner stays: the incumbent hash never changed
        winner = next(s["sha256"] for s in record["shortlist"] if s["name"] == "O/fresh")
        self.assertIsNotNone(registry.record(h.base, key, winner))  # the frozen winner's bytes and evidence are kept,
        self.assertNotIn(winner, view["eligible"])  # never published or made eligible against a stale comparison
        decision = next(d for d in coordinator.load_state(h.run_dir / "final")["decisions"] if d["kind"] == "paired")
        store = suites.Store.of(h.base, h.problem.slug)
        self.assertTrue(all(store.suite(s)["status"] == "retired" for s in decision["suite_ids"]))  # fresh next time
        return record["release"]["registry_changed"]

    def test_another_eligible_solver_added_during_c5_prevents_publication(self):
        def add(h):
            key = registry.key_of(h.problem, h.base)
            if registry.view(h.base, key)["generation"] < 50:
                sha = registry.save_record(h.base, key, b"def solve(i, t):\n    return {}\n", info={"origin": "x"})["sha256"]
                registry.add_eligible(h.base, key, sha, why="verified in another worktree")

        h, record, incumbent = self.paired(add)
        moved = self.assert_held(h, record, incumbent)
        self.assertTrue(moved["changed"] and any(e.startswith("eligible") for e in moved["events"]))

    def test_a_regression_case_added_during_c5_prevents_publication(self):
        def add(h):
            key = registry.key_of(h.problem, h.base)
            registry.suspend(h.base, key, "e" * 64, why="a confirmed failure found in another worktree",
                             witnesses=[Case("found-elsewhere", h.variant("found-elsewhere"), 5, REGRESSION,
                                             expected={"feasible": True})])

        h, record, incumbent = self.paired(add)
        moved = self.assert_held(h, record, incumbent)
        self.assertTrue(any(e.startswith("suspend") for e in moved["events"]))

    def test_the_comparisons_own_suspension_of_its_incumbent_is_captured_and_publication_proceeds(self):
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        h.values = {"opus-author-m1": 10.0, "gpt-author-m1": 9.5}  # never above the tiny case's proven optimum
        h.blocked = {"inc": {"o-tiny-a", "g-tiny-a"}}  # the control (and its copies) fail a known-feasible case
        record = h.run()
        self.assertEqual(record["outcome"]["suspend"], "control")
        self.assertEqual(record["decision"]["released"], "O/fresh")
        self.assertTrue(record["token"]["own"])
        self.assertEqual(record["token"]["foreign"], [])
        view = registry.view(h.base, registry.key_of(h.problem, h.base))
        self.assertIn(incumbent, view["suspended"])
        self.assertEqual(view["incumbent"], record["decision"]["sha256"])

    def test_an_unrelated_change_beside_the_own_suspension_holds_before_c5(self):
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        h.values = {"opus-author-m1": 10.0, "gpt-author-m1": 9.5}  # never above the tiny case's proven optimum
        h.blocked = {"inc": {"o-tiny-a", "g-tiny-a"}}
        original = registry.suspend

        def suspend(settings, key, sha, **kw):  # another worktree adds an eligible solver right after our suspension
            out = original(settings, key, sha, **kw)
            if sha == incumbent:
                other = registry.save_record(settings, key, b"def solve(i, t):\n    return {}\n", info={})["sha256"]
                registry.add_eligible(settings, key, other, why="verified elsewhere")
            return out

        with mock.patch.object(registry, "suspend", side_effect=suspend):
            record = h.run()
        self.assertIsNone(record["decision"]["released"])
        self.assertIn("new comparison is required", record["decision"]["why"])
        self.assertTrue(record["token"]["own"] and record["token"]["foreign"])
        self.assertFalse(list((h.run_dir / "final" / "reviews").glob("C5-*.json")))  # held before C5


# ------------------------------------------------------------------------------------------------- issue 10


class FirstReleaseTests(unittest.TestCase):
    """Issue 10: every first eligible release is qualified, in every run mode."""

    def test_an_empty_validation_suite_never_makes_a_single_track_first_release_eligible(self):
        h = Harness(self)
        h.suite_names = {VALIDATION: [], ADV_VALIDATION: []}
        state = coordinator.baseline_phase(h.problem, h.ctx)
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        view = registry.view(settings, key)
        self.assertIsNone(view["incumbent"])
        self.assertEqual(view["eligible"], [])
        first = state["releases"][0]
        self.assertTrue(first["passed"])  # C5 passed ...
        self.assertFalse(first["published"])  # ... but an unqualified first release is never eligible
        self.assertFalse(first["qualification"]["qualified"])
        self.assertIn("insufficient independent cases", first["qualification"]["why"])
        sha = state["release"]["sha256"]
        info = registry.record(settings, key, sha)["info"]
        self.assertFalse(info["provenance"]["qualification"]["qualified"])
        self.assertEqual(state["status"], "fallback")  # always a solver: a clearly flagged fallback
        self.assertEqual(registry.fallback(settings, key)["sha256"], sha)

    def test_a_complete_single_track_first_release_records_absolute_results_without_a_gain(self):
        h = Harness(self)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        sha = state["release"]["sha256"]
        self.assertEqual(registry.view(settings, key)["incumbent"], sha)
        claim = [e for e in registry.history(settings, key) if e["action"] == "publish"][-1]["claim"]
        self.assertIn("qualified first release", claim)
        self.assertIn("no improvement claimed", claim)
        qual = registry.record(settings, key, sha)["info"]["provenance"]["qualification"]
        self.assertTrue(qual["qualified"])
        self.assertEqual(qual["counts"], {"ordinary": 3, "adversarial": 2})
        self.assertIsInstance(qual["scores"]["Q"], float)  # absolute results, no gain
        self.assertTrue(any(d["kind"] == "qualification" for d in state["decisions"]))
        store = suites.Store.of(settings, h.problem.slug)  # the suites frozen before search stay for the comparison
        self.assertIsNotNone(store.available(VALIDATION, run=coordinator._Run(h.problem, h.ctx).run_key, track=None))

    def test_an_empty_validation_suite_never_makes_a_paired_first_release_eligible(self):
        h = Paired(self)
        h.suite_names = {VALIDATION: [], ADV_VALIDATION: []}
        h.values = {"opus-author-m1-h": 11.0}
        record = h.run()
        self.assertIsNone(record["decision"]["released"])
        key = registry.key_of(h.problem, h.base)
        self.assertIsNone(registry.view(h.base, key)["incumbent"])
        self.assertEqual(record["fallback"]["tier"], "fallback")

    def test_a_paired_first_release_is_qualified_by_its_common_comparison(self):
        h = Paired(self)
        h.values = {"opus-author-m1-h": 11.0}
        record = h.run()
        self.assertEqual(record["decision"]["released"], "O/fresh")
        key = registry.key_of(h.problem, h.base)
        info = registry.record(h.base, key, record["decision"]["sha256"])["info"]
        qual = info["provenance"]["qualification"]
        self.assertTrue(qual["qualified"])
        self.assertTrue(qual["source"].startswith("paired decision"))
        self.assertIn("qualified first release", info["claim"])


# ------------------------------------------------------------------------------------------------- issue 17


class SubmissionLineageTests(unittest.TestCase):
    """Issue 17: the manifest says which architecture produced each solver, from the registry's records."""

    def test_a_paired_release_records_its_track_lineage(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"opus-author-m1-h": 12.0}
        with mock.patch.object(coordinator, "code_revision", return_value={"commit": "a" * 40, "dirty": False}):
            record = h.run()
        key = registry.key_of(h.problem, h.base)
        prov = registry.record(h.base, key, record["decision"]["sha256"])["info"]["provenance"]
        self.assertEqual((prov["run_mode"], prov["generating_run"], prov["release_run"], prov["generating_commit"]),
                         ("paired", "toyknap/R1/opus-author", "toyknap/R1/final", "a" * 40))
        self.assertTrue(prov["qualification"]["qualified"])
        frozen = json.loads((h.run_dir / "protocol.json").read_text())["digest"]  # issue 14's protocol, frozen at launch
        self.assertEqual((prov["protocol_digest"], prov["protocol_source"]), (frozen, "frozen at launch (protocol.json)"))

    def test_a_mixed_archive_records_and_verifies_each_solvers_lineage(self):
        h = Harness(self)
        settings = h.ctx.settings
        with mock.patch.object(coordinator, "code_revision", return_value={"commit": "a" * 40, "dirty": False}):
            state = coordinator.baseline_phase(h.problem, h.ctx)  # toyknap: a qualified single-track release
        data = two_problem_data(h.tmp)
        key2 = registry.key_of(registry._problem(data, "toyknap2"), settings)  # toyknap2: a legacy record, no provenance
        legacy = registry.save_record(settings, key2, b"def solve(i, t):\n    return {}\n",
                                      info={"origin": "legacy", "run": "old/run"})["sha256"]
        registry.set_fallback(settings, key2, legacy, tier="fallback", why="imported, never compared",
                              unresolved=["no C5 record"])
        toml = h.tmp / "frontieror.toml"
        toml.write_text("[submission]\n")
        out = h.tmp / "package"
        with mock.patch.object(coordinator, "code_revision", return_value={"commit": "b" * 40, "dirty": False}):
            manifest = submission.build(settings, ["toyknap", "toyknap2"], out, data_dir=data, toml=toml,
                                        log=lambda m: None)
        self.assertEqual(manifest["packaging"]["commit"], "b" * 40)  # the packaging commit, apart
        rows = {r["problem"]: r for r in manifest["problems"]}
        one = rows["toyknap"]
        self.assertEqual(one["sha256"], state["release"]["sha256"])
        self.assertEqual((one["provenance"]["generating_commit"], one["provenance"]["run_mode"]), ("a" * 40, "single"))
        self.assertTrue(one["provenance"]["protocol_digest"])
        self.assertTrue(one["provenance"]["qualification"]["qualified"])
        self.assertTrue(any(r["checkpoint"] == a5.APPROVAL and r["decision"] == PASS for r in one["provenance"]["reviews"]))
        two = rows["toyknap2"]
        self.assertEqual(two["status"], "fallback")
        self.assertIn("toyknap2", manifest["fallback_entries"])
        self.assertTrue(any(f.startswith("provenance unknown") for f in two["flags"]))
        self.assertIsNone(two["provenance"]["generating_commit"])  # never guessed

        def keys(value) -> set:
            if isinstance(value, dict):
                return set(value) | {k for v in value.values() for k in keys(v)}
            return {k for v in value for k in keys(v)} if isinstance(value, list) else set()

        self.assertNotIn("branch", keys(manifest))
        # verify(): lineage from the registry records, whatever code runs now
        with mock.patch.object(coordinator, "code_revision", return_value={"commit": "c" * 40, "dirty": True}):
            self.assertEqual(submission.verify(settings, out), {"ok": True, "problems": []})
        path = submission.manifest_path(out)
        original = path.read_text()
        for change, expected in (
                (lambda m: m["problems"][0]["provenance"].update(generating_commit="d" * 40), "lineage"),
                (lambda m: m["problems"][0].update(sha256=m["problems"][0]["sha256"][:12]), "full SHA-256"),
                (lambda m: m["problems"][1].update(flags=[f for f in m["problems"][1]["flags"]
                                                          if not f.startswith("FALLBACK")]), "not flagged")):
            tampered = json.loads(original)
            change(tampered)
            path.write_text(json.dumps(tampered))
            problems = submission.verify(settings, out)["problems"]
            self.assertTrue(any(expected in p for p in problems), (expected, problems))
        path.write_text(original)


# ------------------------------------------------------------------------------------------------- plan task 8


class HeldEverywhereTests(unittest.TestCase):
    """Plan task 8: every acceptance flag is derived from the final decision. A common comparison held for an
    incomplete measurement (one challenger's validation rows slept through every retry) reports a hold in paired.json,
    its generalization report, the final step's decision record and the registry; nothing reaches C5 or approval."""

    def test_a_held_comparison_stays_held_in_every_report(self):
        from tests.test_paired_protocol import during_finalize

        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}  # gains everywhere: without the hold a challenger would be promoted

        def rewrite(where, row):
            if "/final/runs/O-fresh/" in where and row.kind == VALIDATION:
                return replace(row, status=HOST_SLEPT, message="The host slept", objective=None)
            return row

        with during_finalize(h, rewrite):
            record = h.run()
        self.assertEqual(record["outcome"]["outcome"], "hold", record["outcome"]["why"])
        self.assertIn("incomplete measurement", record["outcome"]["why"])
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["outcome"], "hold")
        report = record["report"]
        self.assertEqual((report["decision"]["outcome"], report["decision"]["evidence"]), ("hold", "incomplete"))
        for name, entry in report["challengers"].items():
            self.assertFalse(entry["accepted"], name)
            self.assertTrue(entry["verdict"].startswith("hold"), entry["verdict"])
            self.assertFalse((entry.get("without_largest_family") or {}).get("accept"), name)
        decisions = [d for d in coordinator.load_state(h.run_dir / "final").get("decisions") or []
                     if d.get("kind") == "paired"]
        self.assertTrue(decisions)
        self.assertEqual(decisions[-1]["outcome"], "hold")
        self.assertFalse([n for n, e in (decisions[-1]["report"] or {}).get("challengers", {}).items()
                          if e.get("accepted")])
        self.assertFalse(bindings_of(h.run_dir / "final"))  # no C5 approval was asked for
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], incumbent)


def bindings_of(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(folder).rglob(f"{a5.APPROVAL}-*.binding.json"))]


if __name__ == "__main__":
    unittest.main()
