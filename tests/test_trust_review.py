"""Issue 23 of the FrontierOR issue register: independent review must not depend on the run mode, and the release
approval must name the parent. Offline: the production C5 checks and the production approval (a5.approve_release)
with only the model transport faked (tests.test_paired.Paired), the coordinator harness (tests.test_coord_flow.Harness)
and temporary registries.

    starter/.venv/bin/python -B -m unittest tests.test_trust_review -v

Acceptance: both author directions (a GPT-family author reviewed by Opus and the reverse) and a historical solver;
same-family, missing identity (no answered reviewer model, no author identity), omitted or wrong parent and
wrong-hash approval responses never qualify as an independent approval; a parentless (root) candidate with the correct
response (explicit null parent, the right hash, the opposite family) still passes. Single-model development stays
available: its releases are labelled (review_status) in the binding, state.json, the registry record and the manifest,
never presented as independent; `[release] independent_review = "require"` holds them instead.
"""

import json
import re
import shutil
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, llm, paired, registry, submission
from fora import release as releases
from fora.agents import a5_checker as a5
from fora.types import HOLD, PASS, Candidate, Kit, Review
from tests.support import algo_python, as_json, make_ctx, toy_problem
from tests.test_coord_flow import Harness
from tests.test_coord_flow import tagged as harness_tagged
from tests.test_paired import ASTRA, OPUS, Paired, responder

CLAUDE_ALIAS = "claude-opus-5-5-20261201"  # a Claude model answering under another id: the authors' family
ASTRA_ALIAS = "gpt-6.3-astra-20261201"  # a GPT model answering under another id (inside the pinned pair's prefix)
KEEP, OMIT = object(), object()
PARENT = re.compile(r'"parent": (null|"(?:[^"\\]|\\.)*")')
SHA = re.compile(r'"sha256": "([0-9a-f]{64})"')


def package_of(messages) -> dict:
    """The package block of the production approval prompt (a5.approve_release): its full SHA-256 and parent."""
    shown = next(m["content"] for m in messages if "# The package under release" in str(m.get("content")))
    text = shown.split("# The package under release", 1)[1]  # (a re-ask appends the rejection after it)
    return {"sha256": SHA.search(text).group(1), "parent": json.loads(PARENT.search(text).group(1))}


def reply(*, sha=None, parent=KEEP, decision="PASS", answered=None):
    """A release reviewer's reply (role a5:release): the package's own hash and parent unless told otherwise;
    `parent=OMIT` leaves the "parent" field out; `answered`: the model id the endpoint says answered."""
    def respond(role, messages, model):
        found = package_of(messages)
        body = {"decision": decision, "sha256": sha or found["sha256"]}
        if parent is not OMIT:
            body["parent"] = found["parent"] if parent is KEEP else parent
        text = as_json(body | {"findings": [], "untested": ["larger private instances"], "summary": "approved"})
        return (text, {"answered_model": answered}) if answered else text
    return respond


def bindings(folder: Path, checkpoint: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((Path(folder) / "reviews").glob(f"{checkpoint}-*.binding.json"))]


# ------------------------------------------------------------------------------- the approval reply (a5_checker)


class ApprovalReplyTests(unittest.TestCase):
    """a5.approve_release on its own: the reply must name the exact bytes and the exact parent; a root candidate's
    reply must state the absence of a parent explicitly ("parent": null)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-trust-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(llm.set_responder, None)
        sleep = mock.patch.object(llm.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        self.problem = toy_problem()
        self.kit = Kit(invariants=["I1"], verifier="", tiny=[], stress=[])

    def approve(self, respond, *, parent: str | None) -> Review:
        ctx = make_ctx(respond, tmp=self.tmp / f"run-{len(list(self.tmp.iterdir()))}")
        cand = Candidate(solver=harness_tagged("x"), origin="A2", method="m1", parent=parent)
        source = engine.compose(cand.solver, None)
        checks = Review("C5", PASS, cand.id, untested=["larger instances"])
        return a5.approve_release(self.problem, self.kit, cand, checks, ctx, sha256=releases.sha256(source),
                                  source=source, parent=parent, author_role="A2", author_models=[OPUS])

    def test_a_child_with_its_exact_parent_passes(self):
        review = self.approve(reply(), parent="p" * 12)
        self.assertEqual(review.decision, PASS)
        self.assertEqual(review.evidence["approval"]["parent"], "p" * 12)
        self.assertTrue(review.evidence["approval"]["bound"])

    def test_a_child_whose_reply_omits_its_parent_holds(self):
        for parent in (None, OMIT):  # "parent": null, or no "parent" field at all
            with self.subTest(parent="null" if parent is None else "omitted"):
                review = self.approve(reply(parent=parent), parent="p" * 12)
                self.assertEqual(review.decision, HOLD)
                self.assertIn("parent", " ".join(f.observation for f in review.findings))

    def test_a_child_whose_reply_names_another_parent_holds(self):
        review = self.approve(reply(parent="q" * 12), parent="p" * 12)
        self.assertEqual(review.decision, HOLD)
        self.assertFalse(review.evidence["approval"]["bound"])

    def test_a_root_with_an_explicit_null_parent_passes(self):
        review = self.approve(reply(parent=None), parent=None)
        self.assertEqual(review.decision, PASS)
        self.assertIsNone(review.evidence["approval"]["parent"])

    def test_a_root_whose_reply_leaves_the_parent_out_holds(self):
        review = self.approve(reply(parent=OMIT), parent=None)
        self.assertEqual(review.decision, HOLD)

    def test_a_root_whose_reply_names_a_parent_holds(self):
        review = self.approve(reply(parent="q" * 12), parent=None)
        self.assertEqual(review.decision, HOLD)
        self.assertIn("parent", " ".join(f.observation for f in review.findings))

    def test_a_reply_naming_other_bytes_holds(self):
        for sha in ("0" * 64, "0" * 12):
            with self.subTest(sha=sha[:12]):
                self.assertEqual(self.approve(reply(sha=sha), parent=None).decision, HOLD)


# ------------------------------------------------------------------------------- paired winners, both directions


class PairedDirectionTests(unittest.TestCase):
    """A paired winner of either author direction: approved by the model opposite its actual authors and labelled
    independent everywhere; every defective approval holds and the eligible incumbent stays."""

    WINS = {"opus-author": ("O/fresh", {"inc-h": 11.0, "opus-author-m1-h": 12.0, "gpt-author-m1-h": 11.5},
                            [OPUS], [ASTRA]),
            "gpt-author": ("G/fresh", {"inc-h": 11.0, "opus-author-m1-h": 11.5, "gpt-author-m1-h": 12.0},
                           [ASTRA], [OPUS])}

    def run_paired(self, track: str, release=None):
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        winner, values, _, _ = self.WINS[track]
        h.values = values
        llm.set_responder(responder(release=release or reply()))
        record = h.run()
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", winner))
        return h, record, incumbent

    def held(self, h, record, incumbent) -> dict:
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["outcome"], "hold")
        self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["incumbent"], incumbent)
        found = bindings(h.run_dir / "final", a5.APPROVAL)
        self.assertEqual([b["decision"] for b in found], [HOLD])
        self.assertNotEqual(found[0].get("review_status"), "independent")
        self.assertFalse(found[0].get("independent"))
        return found[0]

    def test_both_author_directions_are_approved_opposite_their_authors_and_labelled_independent(self):
        for track, (winner, _, authors, reviewer) in self.WINS.items():
            with self.subTest(track=track):
                h, record, _ = self.run_paired(track)
                self.assertEqual(record["decision"]["released"], winner)
                approved = bindings(h.run_dir / "final", a5.APPROVAL)[0]
                self.assertEqual((approved["decision"], approved["author_models_used"],
                                  approved["reviewer_models_used"]), (PASS, authors, reviewer))
                self.assertTrue(approved["independent"])
                self.assertEqual(approved["review_status"], "independent")
                sha = record["decision"]["sha256"]
                self.assertEqual(approved["artifact_sha256"], sha)
                self.assertTrue(approved["parent"])  # an evolved winner: its parent is named and matched
                key = registry.key_of(h.problem, h.base)
                self.assertEqual(registry.view(h.base, key)["incumbent"], sha)
                state = coordinator.load_state(h.run_dir / "final")
                self.assertEqual(state["releases"][-1]["approval"]["review_status"], "independent")
                prov = registry.record(h.base, key, sha)["info"]["provenance"]
                self.assertEqual(prov["review_status"], "independent")
                lineage, flags = submission.provenance_of(h.base, key, sha)
                self.assertEqual(lineage["review_status"], "independent")
                self.assertFalse(any("independently verified" in f for f in flags), flags)

    def test_a_reply_omitting_the_parent_of_a_winner_with_a_parent_holds(self):
        for parent in (None, OMIT):
            with self.subTest(parent="null" if parent is None else "omitted"):
                h, record, incumbent = self.run_paired("opus-author", reply(parent=parent))
                self.held(h, record, incumbent)

    def test_a_reply_naming_another_parent_holds(self):
        h, record, incumbent = self.run_paired("gpt-author", reply(parent="0" * 12))
        self.held(h, record, incumbent)

    def test_a_reply_naming_other_bytes_holds(self):
        h, record, incumbent = self.run_paired("gpt-author", reply(sha="0" * 64))
        self.held(h, record, incumbent)

    def test_a_same_family_approval_holds_in_both_directions(self):
        for track, alias in (("opus-author", CLAUDE_ALIAS), ("gpt-author", ASTRA_ALIAS)):
            with self.subTest(track=track):
                h, record, incumbent = self.run_paired(track, reply(answered=alias))
                approved = self.held(h, record, incumbent)
                self.assertEqual(approved["reviewer_models_used"], [alias])
                self.assertEqual(approved["review_status"], "same-family")

    def test_an_approval_no_model_answered_holds(self):
        def down(role, messages, model):
            raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)

        h, record, incumbent = self.run_paired("opus-author", down)
        approved = self.held(h, record, incumbent)
        self.assertEqual(approved["reviewer_models_used"], [])
        self.assertEqual(approved["review_status"], "unverified")

    def test_an_approval_without_author_identity_holds(self):
        """The winner's authors cannot be named (no binding, no author call): the configured author models never
        stand in for the models that actually wrote the bytes."""
        with mock.patch.object(paired, "nominee_authors", return_value=[]):
            h, record, incumbent = self.run_paired("opus-author")
        approved = self.held(h, record, incumbent)
        self.assertEqual(approved["author_models_used"], [])
        self.assertEqual(approved["review_status"], "unverified")
        self.assertIn("author", approved["not_independent"])


# ------------------------------------------------------------------------------- a historical winner


class HistoricalWinnerTests(unittest.TestCase):
    """A historical winner (a root candidate: no parent) in a paired run, both author directions, and its C5 in a
    single-track run (coordinator.historical_release)."""

    def historical(self, authors, release=None):
        h = Paired(self)
        shas = {"old": h.seed_incumbent("old", authors=authors), "current": h.seed_incumbent("inc")}
        h.values = {"old": 12.0}
        llm.set_responder(responder(release=release or reply()))
        record = h.run()
        self.assertEqual(record["outcome"]["winner"], f"hist/{shas['old'][:12]}")
        return h, record, shas, h.run_dir / "final" / "historical" / shas["old"][:12]

    def test_a_root_historical_winner_with_the_correct_reply_passes_in_both_directions(self):
        for authors, reviewer in (((OPUS,), ASTRA), ((ASTRA,), OPUS)):
            with self.subTest(authors=authors):
                h, record, shas, folder = self.historical(authors)
                self.assertEqual(record["decision"]["released"], f"hist/{shas['old'][:12]}")
                approved = bindings(folder, a5.APPROVAL)[0]
                self.assertEqual((approved["decision"], approved["reviewer_models_used"], approved["parent"]),
                                 (PASS, [reviewer], None))
                self.assertEqual(approved["review_status"], "independent")
                kept = json.loads((folder / "reviews" / "C5A-1.json").read_text())
                self.assertIsNone(kept["evidence"]["approval"]["parent"])  # stated explicitly as null
                self.assertEqual(record["decision"]["c5"]["approval"]["review_status"], "independent")

    def test_a_historical_reply_without_the_explicit_null_parent_or_naming_one_holds(self):
        for parent in (OMIT, "0" * 12):
            with self.subTest(parent="omitted" if parent is OMIT else "named"):
                h, record, shas, folder = self.historical((OPUS,), reply(parent=parent))
                self.assertIsNone(record["decision"]["released"])
                self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["incumbent"],
                                 shas["current"])
                self.assertEqual([b["decision"] for b in bindings(folder, a5.APPROVAL)], [HOLD])

    def test_a_historical_same_family_or_wrong_hash_reply_holds(self):
        for release in (reply(answered=CLAUDE_ALIAS), reply(sha="0" * 64)):
            h, record, shas, folder = self.historical((OPUS,), release)
            self.assertIsNone(record["decision"]["released"])
            approved = bindings(folder, a5.APPROVAL)[0]
            self.assertEqual(approved["decision"], HOLD)
            self.assertFalse(approved["independent"])

    def single_historical(self, authors, sets=()):
        """coordinator.historical_release in a single-track context (fora.toml [models]: GPT for every role)."""
        h = Paired(self, sets=list(sets))
        sha = h.seed_incumbent("old", authors=authors)
        llm.set_responder(responder(release=reply()))
        key = registry.key_of(h.problem, h.base)
        entry = {"name": "old", "sha256": sha, "origin": "A2", "text": registry.solver_bytes(h.base, key, sha).decode()}
        folder = h.tmp / "runs" / "toyknap" / "single" / "historical" / sha[:12]
        result = coordinator.historical_release(
            h.problem, h.base, folder, entry, kit=h.kit, formulation=None, python=algo_python(), log=lambda m: None,
            workers=2, deadline=time.time() + 900, token=registry.view(h.base, key)["token"], anchor=None,
            why="test")
        return result, folder

    def test_a_single_track_historical_release_is_labelled_by_its_actual_families(self):
        result, folder = self.single_historical((ASTRA,))  # a GPT-written solver, reviewed by the GPT A5
        self.assertTrue(result["passed"])  # single-model development stays available ...
        approved = bindings(folder, a5.APPROVAL)[0]
        self.assertEqual((approved["review_status"], approved["independent"]), ("same-family", False))
        self.assertEqual(result["approval"]["review_status"], "same-family")  # ... labelled, never independent
        result, folder = self.single_historical((OPUS,))  # an Opus-written solver reviewed by the GPT A5
        self.assertEqual(bindings(folder, a5.APPROVAL)[0]["review_status"], "independent")
        self.assertEqual(result["approval"]["review_status"], "independent")

    def test_a_single_track_historical_release_requiring_independence_holds_before_c5(self):
        result, folder = self.single_historical((ASTRA,), sets=["release.independent_review=require"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["outcome"], "hold")
        self.assertIn("independent", result["why"])
        self.assertFalse((folder / "reviews").exists())  # no C5 time spent on a review that cannot qualify


# ------------------------------------------------------------------------------- single-track labelling


class SingleTrackBindingTests(unittest.TestCase):
    """_Run.review of the release approval in a single-track run: the label follows the models that actually
    answered; the PASS stands (labelled) unless [release] independent_review = "require"."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-trust-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(llm.set_responder, None)

    def approval(self, *, author: bool = True, reviewer: bool = True, author_model: str | None = None,
                 overrides: dict | None = None) -> tuple[Review, dict]:
        ctx = make_ctx(lambda role, messages, model: "reply", tmp=self.tmp / f"r{len(list(self.tmp.iterdir()))}",
                       overrides={"run": {"literature": False, "docker": False, "track": ""}} | (overrides or {}))
        run = coordinator._Run(toy_problem(), ctx, state=coordinator.new_state("toyknap", "r1"))
        cand = Candidate(solver=harness_tagged("x"), origin="A2", method="m1")
        if author_model:
            ctx.settings.models_by_role = dict(ctx.settings.models_by_role) | {"a2": [author_model]}
        if author:
            ctx.ask("a2", [{"role": "user", "content": "build"}])
        time.sleep(0.01)

        def approve():
            if reviewer:
                ctx.ask(a5.APPROVAL_ROLE, [{"role": "user", "content": "approve"}])
            return Review(a5.APPROVAL, PASS, cand.id, evidence={"approval": {"sha256": run.exact_sha(cand),
                                                                             "parent": None}})

        review = run.review(a5.APPROVAL, approve, subject=cand.id, author="A2", artifact=cand)
        return review, bindings(ctx.run_dir, a5.APPROVAL)[0]

    def test_a_same_family_approval_is_labelled_and_never_independent(self):
        review, binding = self.approval()
        self.assertEqual(review.decision, PASS)  # single-model development stays available
        self.assertEqual((binding["review_status"], binding["independent"]), ("same-family", False))
        self.assertIn("self-review", binding["not_independent"])

    def test_requiring_independence_holds_a_same_family_approval(self):
        review, binding = self.approval(overrides={"release": {"independent_review": "require"}})
        self.assertEqual((review.decision, binding["decision"]), (HOLD, HOLD))
        self.assertEqual(binding["review_status"], "same-family")

    def test_an_opposite_family_approval_is_independent_in_a_single_track(self):
        review, binding = self.approval(author_model=OPUS)
        self.assertEqual(review.decision, PASS)
        self.assertEqual((binding["review_status"], binding["independent"]), ("independent", True))

    def test_missing_identities_are_unverified(self):
        for kw in ({"reviewer": False}, {"author": False}):
            with self.subTest(**kw):
                review, binding = self.approval(author_model=OPUS, **kw)
                self.assertEqual((binding["review_status"], binding["independent"]), ("unverified", False))
                review, binding = self.approval(author_model=OPUS, overrides={
                    "release": {"independent_review": "require"}}, **kw)
                self.assertEqual(review.decision, HOLD)


class SingleTrackReleaseTests(unittest.TestCase):
    """A single-track release end to end (Harness): state.json, the registry record and the manifest's lineage say
    that it was not independently verified; "require" holds it and the guaranteed chain still leaves a solver."""

    def harness(self, overrides: dict | None = None) -> Harness:
        h = Harness(self, overrides=overrides)
        llm.set_responder(lambda role, messages, model: "reply")
        self.addCleanup(llm.set_responder, None)
        build, approve = h.mock_build.side_effect, h.mock_approve_release.side_effect

        def asking_build(problem, f, m, ctx, gate=()):  # A2's model call: the authors' identity
            ctx.ask("a2:build", [{"role": "user", "content": "build"}])
            return build(problem, f, m, ctx, gate)

        def asking_approve(*args, **kw):  # the release reviewer's model call: the reviewer's identity
            args[4].ask(a5.APPROVAL_ROLE, [{"role": "user", "content": "approve"}])
            return approve(*args, **kw)

        h.mock_build.side_effect, h.mock_approve_release.side_effect = asking_build, asking_approve
        return h

    def test_a_same_family_single_track_release_is_published_labelled(self):
        h = self.harness()
        state = coordinator.baseline_phase(h.problem, h.ctx)
        first = state["releases"][0]
        self.assertTrue(first["passed"], first)
        self.assertEqual(first["approval"]["review_status"], "same-family")
        self.assertEqual(state["release"]["approval"]["review_status"], "same-family")
        settings, key = h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)
        sha = state["release"]["sha256"]
        self.assertEqual(registry.view(settings, key)["incumbent"], sha)
        self.assertEqual(registry.record(settings, key, sha)["info"]["provenance"]["review_status"], "same-family")
        lineage, flags = submission.provenance_of(settings, key, sha)
        self.assertEqual(lineage["review_status"], "same-family")
        self.assertTrue(any("NOT independently verified" in f for f in flags), flags)

    def test_requiring_independence_holds_a_single_track_release_and_keeps_a_solver(self):
        h = self.harness({"release": {"independent_review": "require"}})
        state = coordinator.baseline_phase(h.problem, h.ctx)
        first = state["releases"][0]
        self.assertEqual((first["passed"], first["outcome"], first["approval"]["decision"]), (False, "hold", HOLD))
        settings, key = h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)
        self.assertIsNone(registry.view(settings, key)["incumbent"])
        self.assertTrue(state.get("fallback"), "always a solver: the guaranteed chain designates a flagged fallback")

    def test_a_same_family_release_never_replaces_an_independently_verified_incumbent(self):
        h = self.harness()
        settings, key = h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)
        text = engine.compose(harness_tagged("independent"), None)
        sha = registry.save_record(settings, key, text.encode(), info={
            "origin": "A2", "run": "paired/run", "provenance": {"review_status": "independent"}})["sha256"]
        registry.publish(settings, key, sha, expected=registry.view(settings, key)["token"], why="a paired release")
        state = coordinator.baseline_phase(h.problem, h.ctx)
        first = state["releases"][0]
        self.assertEqual((first["passed"], first["outcome"]), (False, "hold"))
        self.assertTrue(any("independently verified incumbent" in w for w in first["hold"]), first["hold"])
        self.assertEqual(registry.view(settings, key)["incumbent"], sha)


# ------------------------------------------------------------------------------- plan task 8


class ApprovalBindingTests(unittest.TestCase):
    """Plan task 8: independent release approval binds the exact parent or explicit root, the solver hash, the actual
    author and reviewer identities and the protocol; a silent provider fallback, a missing expected parent or an
    unauthenticated protocol never earn "independent"."""

    BASE = {"reviewer_models_used": [ASTRA], "author_models_used": [OPUS], "artifact_sha256": "a" * 64,
            "parent": "p-1", "expected_parent": "p-1", "protocol_digest": "d" * 64}

    def test_a_complete_binding_is_independent(self):
        self.assertEqual(coordinator.review_status(dict(self.BASE)), ("independent", None))
        root = dict(self.BASE, parent=None, expected_parent=None)  # an explicit root
        self.assertEqual(coordinator.review_status(root)[0], "independent")

    def test_each_missing_binding_is_unverified(self):
        cases = {"missing expected parent": dict(self.BASE, parent=None),
                 "another parent": dict(self.BASE, parent="p-2"),
                 "silent provider fallback": dict(self.BASE, reviewer_fallback=[{"requested": ASTRA,
                                                                                "answered": "gpt-6.2-sol"}]),
                 "no protocol": dict(self.BASE, protocol_digest=None),
                 "other bytes": dict(self.BASE, artifact_sha256="a" * 12)}
        for label, binding in cases.items():
            with self.subTest(label):
                status, why = coordinator.review_status(binding)
                self.assertEqual(status, "unverified", label)
                self.assertTrue(why)
        self.assertEqual(coordinator.review_status(dict(self.BASE, reviewer_models_used=[CLAUDE_ALIAS]))[0],
                         "same-family")

    def test_a_binding_recorded_before_these_fields_keeps_its_old_reading(self):
        """Bindings written before plan task 8 carry no expected parent, fallback or protocol fields: legacy reading."""
        legacy = {k: v for k, v in self.BASE.items() if k not in ("expected_parent", "protocol_digest")}
        self.assertEqual(coordinator.review_status(legacy)[0], "independent")


class SilentFallbackTests(unittest.TestCase):
    """A reviewer endpoint answering with another model than the one requested is a silent provider fallback: even of
    the opposite family, it never earns independent approval (single-track development), and a paired run holds it."""

    setUp = SingleTrackBindingTests.setUp

    def approval(self, respond=None, **kw):
        """SingleTrackBindingTests.approval with the fake transport `respond` (its context installs the responder)."""
        if respond is None:
            return SingleTrackBindingTests.approval(self, **kw)
        real = make_ctx
        with mock.patch(f"{__name__}.make_ctx", side_effect=lambda fn, **k: real(respond, **k)):
            return SingleTrackBindingTests.approval(self, **kw)

    def test_a_silent_provider_fallback_is_unverified_in_a_single_track(self):
        review, binding = self.approval(lambda role, messages, model: ("reply", {"answered_model": "gpt-6.2-sol"})
                                        if role == a5.APPROVAL_ROLE else "reply", author_model=OPUS)
        self.assertEqual(binding["reviewer_models_used"], ["gpt-6.2-sol"])
        self.assertEqual(binding["reviewer_fallback"], [{"requested": "gpt-6.3-astra", "answered": "gpt-6.2-sol"}])
        self.assertEqual((binding["review_status"], binding["independent"]), ("unverified", False))
        self.assertIn("fallback", binding["not_independent"])

    def test_an_alias_of_the_requested_model_is_no_fallback(self):
        review, binding = self.approval(lambda role, messages, model: ("reply", {"answered_model": ASTRA_ALIAS})
                                        if role == a5.APPROVAL_ROLE else "reply", author_model=OPUS)
        self.assertEqual(binding.get("reviewer_fallback"), [])
        self.assertEqual(binding["review_status"], "independent")

    def test_the_approval_binds_the_protocol_and_the_expected_parent(self):
        review, binding = self.approval(author_model=OPUS)
        self.assertRegex(binding["protocol_digest"], r"^[0-9a-f]{64}$")
        self.assertIn("expected_parent", binding)
        self.assertIsNone(binding["expected_parent"])  # a root candidate, recorded as such


class PairedBindingTests(unittest.TestCase):
    WINS = PairedDirectionTests.WINS
    run_paired = PairedDirectionTests.run_paired
    held = PairedDirectionTests.held

    def test_a_silent_provider_fallback_holds_in_both_directions(self):
        for track, other in (("opus-author", "gpt-6.2-sol"), ("gpt-author", "claude-sonnet-5")):
            with self.subTest(track=track):
                h, record, incumbent = self.run_paired(track, reply(answered=other))
                approved = self.held(h, record, incumbent)
                self.assertEqual(approved["reviewer_models_used"], [other])
                self.assertNotEqual(approved["review_status"], "independent")

    def test_a_winner_whose_parent_was_stripped_after_nomination_never_reaches_approval(self):
        """The nominee record in the track's state names the parent; a candidate file that lost it (the bytes are the
        same: the parent is not part of them) is held at the shortlist, never approved as a root."""
        h = Paired(self)
        incumbent = h.seed_incumbent("inc")
        h.values = self.WINS["opus-author"][1]
        original = paired.finalize

        def strip_then_finalize(problem, run_dir, **kw):
            state = coordinator.load_state(Path(run_dir) / "opus-author")
            for nominee in (state.get("paired") or {}).get("nominees") or []:
                path = Path(run_dir) / "opus-author" / nominee["path"]
                data = json.loads(path.read_text())
                if data.get("parent"):
                    path.write_text(json.dumps(data | {"parent": None}))
            return original(problem, run_dir, **kw)

        with mock.patch.object(paired, "finalize", side_effect=strip_then_finalize):
            record = h.run()
        held = [x for x in record["held"] if x["track"] == "opus-author" and x["line"] == "fresh"]
        self.assertTrue(held, record["held"])
        self.assertTrue(any("parent" in why for why in held[0]["why"]), held[0]["why"])
        self.assertNotEqual(record["decision"].get("released"), "O/fresh")
        approvals = bindings(h.run_dir / "final", a5.APPROVAL)
        self.assertFalse([b for b in approvals if b.get("review_status") == "independent"
                          and b.get("parent") is None and b.get("expected_parent")])
        self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["incumbent"] != incumbent,
                         record["decision"].get("released") is not None)

    def test_the_winner_approval_binds_the_frozen_protocol_and_the_nominated_parent(self):
        h, record, _ = self.run_paired("opus-author")
        approved = bindings(h.run_dir / "final", a5.APPROVAL)[0]
        protocol = json.loads((h.run_dir / "protocol.json").read_text())
        self.assertEqual(approved["protocol_digest"], protocol["digest"])
        self.assertEqual(approved["expected_parent"], approved["parent"])
        self.assertTrue(approved["parent"])


class WeakerApprovalTests(unittest.TestCase):
    """Plan task 8: a weaker (same-family) approval of the SAME bytes never silently downgrades their independent
    release: it holds, and the independent publication stays the authorizing one."""

    harness = SingleTrackReleaseTests.harness

    def test_a_same_family_reapproval_of_identical_bytes_holds(self):
        h = self.harness()
        solver = harness_tagged("same-bytes")
        build = h.mock_build.side_effect

        def fixed(problem, f, m, ctx, gate=()):
            built = build(problem, f, m, ctx, gate)
            return Candidate(solver=solver, origin=built.origin, method=built.method,
                             formulation_version=built.formulation_version, uses_mip=built.uses_mip)

        h.mock_build.side_effect = fixed
        settings, key = h.ctx.settings, registry.key_of(h.problem, h.ctx.settings)
        text = engine.compose(solver, None)
        sha = registry.save_record(settings, key, text.encode(), info={
            "origin": "A2", "run": "paired/run", "provenance": {"review_status": "independent"}})["sha256"]
        registry.publish(settings, key, sha, expected=registry.view(settings, key)["token"], why="a paired release")
        before = registry.publication(settings, key, sha)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        releases_ = state.get("releases") or []
        self.assertTrue(releases_, state)
        self.assertEqual((releases_[0]["passed"], releases_[0]["outcome"]), (False, "hold"))
        self.assertTrue(any("same bytes" in w for w in releases_[0]["hold"]), releases_[0]["hold"])
        self.assertEqual(registry.view(settings, key)["incumbent"], sha)
        self.assertEqual(coordinator.release_review_status(settings, key, sha), "independent")
        self.assertEqual((registry.publication(settings, key, sha) or {}).get("id"), (before or {}).get("id"))


class DeferredC5Tests(unittest.TestCase):
    def test_a_track_records_its_deferred_c5_truthfully(self):
        """Plan task 8: inside a paired track C5 is deferred to the one winner: the record says deferred, never passed
        or released, and the track's incumbent is not released."""
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        h.pin, h.budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        ctx = h.ctx("opus-author")
        run = coordinator._Run(h.problem, ctx)
        run.st["incumbent"] = run.entry(Candidate(solver=harness_tagged("x"), origin="A2", method="m1"), verified=True)
        result = run.release(grace=True)
        self.assertEqual((result["passed"], result["deferred"], result["outcome"]), (False, True, "deferred"))
        self.assertTrue(run.st["incumbent"]["deferred"])
        self.assertFalse(run.st["incumbent"].get("released"))
        self.assertFalse(state_events(run.st, "C5", "passed"))


def state_events(state: dict, stage: str, word: str) -> list:
    return [e for e in state.get("history") or [] if e.get("stage") == stage and word in str(e.get("event"))]


if __name__ == "__main__":
    unittest.main()
