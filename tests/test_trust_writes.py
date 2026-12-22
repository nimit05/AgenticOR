"""Issue 08 of the FrontierOR issue register: no write may replace a newer registry decision. Offline: the coordinator
harness (tests.test_coord_flow.Harness), temporary registries, concurrent writers simulated inside the operation.

    starter/.venv/bin/python -B -m unittest tests.test_trust_writes -v

Every write carries the token its operation saw before its comparison or replay; the token advances only for the
operation's own changes (recognised under the key's lock); anything else holds the write, preserves the newer decision
and records that a new comparison is required. Paths: a fresh winner whose release contest also suspends the published
version, a historical winner of that contest, and the automatic rollback (fallback) after its recheck replay.
"""

import json
import re
import unittest
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, registry, selection
from fora import release as releases
from fora.types import OK, REGRESSION, Candidate, Case, Kit
from tests.support import make_ctx
from tests.test_coord_flow import Harness, tagged

FOREIGN = "coordinator another-worktree/r9"  # another run's actor


def foreign_record(settings, key, tag: str) -> str:
    """Bytes recorded by another worktree (a verified version there)."""
    text = engine.compose(tagged(tag))
    registry.save_record(settings, key, text.encode(), info={"origin": "A2", "candidate": tag})
    return registry.sha256(text)


def concurrent(kind: str, h: Harness):
    """A writer in another worktree: one registry change of `kind`, made once."""
    done = []

    def write(settings, key):
        if done:
            return
        done.append(kind)
        if kind == "publication":
            sha = foreign_record(settings, key, "foreign-pub")
            registry.publish(settings, key, sha, expected=registry.view(settings, key)["token"],
                             why="won a comparison in another worktree", actor=FOREIGN)
        elif kind == "eligible":
            sha = foreign_record(settings, key, "foreign-eligible")
            registry.add_eligible(settings, key, sha, why="verified in another worktree", actor=FOREIGN)
        elif kind == "regression":
            registry.add_regressions(settings, key, [Case("found-elsewhere", h.variant("found-elsewhere"), 5,
                                                          REGRESSION, expected={"feasible": True})],
                                     why="a confirmed failure found in another worktree", actor=FOREIGN)
        else:
            raise AssertionError(kind)
    return write


class ContestWrites(unittest.TestCase):
    """A second run's release contest against the published version, which fails a known-feasible case there: the
    contest suspends it (its own change) and, optionally, another worktree writes right after that suspension."""

    def run_contest(self, kind: str | None, *, history: bool = False):
        h = Harness(self)
        self.assertEqual(coordinator.baseline_phase(h.problem, h.ctx)["status"], "released")
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        published = registry.view(settings, key)["incumbent"]
        older = None
        if history:  # an earlier eligible version with recorded authorship: it wins the contest (amendment section 1)
            older_text = engine.compose(tagged("hist-old"))
            kept = h.tmp / "old-reviews" / "C2-1.json"
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps({"checkpoint": "C2", "decision": "PASS", "subject": "old"}))
            kept.with_name("C2-1.binding.json").write_text(json.dumps({"checkpoint": "C2", "subject": "old",
                                                                       "author_models_used": ["gpt-6.3-astra"]}))
            registry.save_record(settings, key, older_text.encode(), info={"origin": "A2", "candidate": "old"},
                                 reviews=[kept])
            registry.add_eligible(settings, key, registry.sha256(older_text), why="an earlier verified version")
            older = registry.sha256(older_text)
        values = {"hist-old": 14.0}
        first = "+".join(re.findall(r"# TAG:(\S+)", releases.source(settings, h.problem.slug, "v1")))

        def outcome(tag, case):  # the published bytes now fail a known-feasible case; a rebuild is better
            if tag == first and case.name == "tiny-a":
                return "infeasible", None
            if tag in values:
                return OK, values[tag]
            return (OK, 12.0) if tag.startswith("m1b") and tag != first else (OK, 10.0)

        h.outcome = outcome
        original = registry.suspend
        write = concurrent(kind, h) if kind else None

        def suspend(settings_, key_, sha, **kw):  # another worktree writes right after the contest's own suspension
            out = original(settings_, key_, sha, **kw)
            if sha == published and write is not None:
                write(settings_, key_)
                out = registry.view(settings_, key_)
            return out

        ctx2 = make_ctx(None, tmp=h.tmp / "runs" / "toyknap" / "r2")
        ctx2.settings.root = h.tmp
        ctx2.memory = mock.MagicMock()
        with mock.patch.object(registry, "suspend", side_effect=suspend):
            state2 = coordinator.baseline_phase(h.problem, ctx2)
        contest = [d for d in state2["decisions"] if d["kind"] == "release"][-1]
        self.assertTrue(contest["suspend"], contest)  # the contest suspended its own incumbent
        view = registry.view(settings, key)
        self.assertIn(published, view["suspended"])
        return h, state2, view, published, older

    @staticmethod
    def winner_sha(h: Harness) -> str:
        """The second run's C5-verified version (release/release.json of the run that passed C5)."""
        return json.loads((h.tmp / "runs" / "toyknap" / "r2" / "release" / "release.json").read_text())["sha256"]

    def assert_held(self, h: Harness, state2: dict, view: dict, kind: str, *, winner: str) -> dict:
        """The write against the newer registry state never happened; the newer decision stays; a new comparison is
        recorded. (The guaranteed chain may afterwards roll back to an eligible version: its own rechecked operation.)"""
        key = registry.key_of(h.problem, h.ctx.settings)
        published = [e for e in registry.history(h.ctx.settings, key) if e.get("action") == "publish"
                     and e.get("sha") == winner]
        self.assertEqual(published, [])  # never published against a stale comparison
        self.assertNotEqual(view["incumbent"], winner)
        if kind == "publication":  # the concurrent publication is preserved
            self.assertEqual(view["incumbent"], registry.sha256(engine.compose(tagged("foreign-pub"))))
        required = state2.get("comparisons_required") or []
        self.assertTrue(required, "the hold must record that a new comparison is required")
        self.assertTrue(required[-1]["foreign"], required[-1])
        self.assertEqual(required[-1]["sha256"], winner)
        return required[-1]

    def test_fresh_winner_holds_on_any_foreign_write_after_its_contests_suspension(self):
        for kind in ("publication", "eligible", "regression"):
            with self.subTest(kind=kind):
                h, state2, view, published, _ = self.run_contest(kind)
                winner = self.winner_sha(h)
                record = self.assert_held(h, state2, view, kind, winner=winner)
                self.assertNotIn(winner, view["eligible"])  # its bytes and evidence are recorded, never eligible
                self.assertIsNotNone(registry.record(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings), winner))
                self.assertEqual(record["operation"], "publication")
                self.assertFalse(state2["releases"][-1]["published"])

    def test_an_uncontested_own_suspension_lets_the_fresh_winner_publish(self):
        h, state2, view, published, _ = self.run_contest(None)
        self.assertEqual(state2["status"], "released")
        self.assertTrue(state2["releases"][-1]["published"])
        self.assertNotIn(view["incumbent"], (None, published))
        self.assertFalse(state2.get("comparisons_required"))

    def test_historical_winner_holds_on_a_foreign_write_after_its_contests_suspension(self):
        for kind in ("publication", "eligible", "regression"):
            with self.subTest(kind=kind):
                h, state2, view, published, older = self.run_contest(kind, history=True)
                contest = [d for d in state2["decisions"] if d["kind"] == "release"][-1]
                self.assertEqual(contest["winner"], older)
                record = self.assert_held(h, state2, view, kind, winner=older)
                self.assertEqual(record["operation"], "historical re-publication")
                self.assertFalse(any(e["event"] == "historical version re-published" for e in state2["history"]))

    def test_an_uncontested_own_suspension_lets_the_historical_winner_republish(self):
        h, state2, view, published, older = self.run_contest(None, history=True)
        self.assertEqual(view["incumbent"], older)
        self.assertTrue(any(e["event"] == "historical version re-published" for e in state2["history"]))
        self.assertFalse(state2.get("comparisons_required"))


class ImproveWrites(unittest.TestCase):
    """The improve phase's comparison winner (a new winner of this run): published against the token its comparison
    saw (advanced only by the comparison's own suspension of its anchor), never against one read after C5."""

    def run_improve(self, kind: str | None, *, suspend_anchor: bool = False):
        h = Harness(self)
        self.assertEqual(coordinator.baseline_phase(h.problem, h.ctx)["status"], "released")
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        published = registry.view(settings, key)["incumbent"]
        base_id = h.state()["incumbent"]["id"]
        base_tag = "+".join(re.findall(r"# TAG:(\S+)", releases.source(settings, h.problem.slug, "v1")))
        h.evolved = [Candidate(solver=tagged("H1"), origin="A3", method="m1", parent=base_id)]

        def outcome(tag, case):  # H1 is better; the anchor may fail a known-feasible validation case
            if suspend_anchor and tag == base_tag and case.name.startswith("validation-0"):
                return "infeasible", None
            return OK, 12.0 if tag == "H1" else 10.0

        h.outcome = outcome
        write = concurrent(kind, h) if kind else None
        real_h2h, real_suspend = selection.head_to_head, registry.suspend

        def head_to_head(*args, **kw):  # another worktree writes while the comparison runs
            out = real_h2h(*args, **kw)
            if write is not None and kw.get("label") is None and not suspend_anchor:
                write(settings, key)
            return out

        def suspend(settings_, key_, sha, **kw):  # ... or right after the comparison's own suspension of its anchor
            out = real_suspend(settings_, key_, sha, **kw)
            if write is not None and suspend_anchor and sha == published:
                write(settings_, key_)
            return out

        with mock.patch.object(selection, "head_to_head", side_effect=head_to_head), \
                mock.patch.object(registry, "suspend", side_effect=suspend):
            state = coordinator.improve_phase(h.problem, h.ctx)
        promotion = [d for d in state["decisions"] if d["kind"] == "promotion"][-1]
        self.assertEqual(promotion["winner"], registry.sha256(engine.compose(tagged("H1"))))
        return h, state, registry.view(settings, key), published

    def test_a_foreign_write_during_the_comparison_holds_its_winner(self):
        for kind in ("publication", "eligible", "regression"):
            for own in (False, True):
                with self.subTest(kind=kind, own_suspension=own):
                    h, state, view, published = self.run_improve(kind, suspend_anchor=own)
                    winner = registry.sha256(engine.compose(tagged("H1")))
                    key = registry.key_of(h.problem, h.ctx.settings)
                    self.assertFalse([e for e in registry.history(h.ctx.settings, key)
                                      if e.get("action") == "publish" and e.get("sha") == winner])
                    self.assertNotEqual(view["incumbent"], winner)
                    if kind == "publication":
                        self.assertEqual(view["incumbent"], registry.sha256(engine.compose(tagged("foreign-pub"))))
                    elif not own:
                        self.assertEqual(view["incumbent"], published)  # the anchor stays
                    required = state.get("comparisons_required") or []
                    self.assertTrue(required and required[-1]["foreign"], required)
                    self.assertEqual(required[-1]["sha256"], winner)

    def test_the_comparisons_own_suspension_of_its_anchor_lets_the_winner_publish(self):
        h, state, view, published = self.run_improve(None, suspend_anchor=True)
        self.assertIn(published, view["suspended"])
        self.assertEqual(view["incumbent"], registry.sha256(engine.compose(tagged("H1"))))
        self.assertFalse(state.get("comparisons_required"))


class CrossWrites(unittest.TestCase):
    """The two-track cross step's winner (fora.tracks.cross): its C5 publishes against the token the cross comparison
    saw before any contender ran, never against one read after C5."""

    def setUp(self):
        from tests.test_tracks import CrossTests

        self.fixture = CrossTests("test_better_reviewed_finalist_is_released_with_bindings")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_a_foreign_write_during_the_cross_comparison_holds_its_winner(self):
        from tests.test_tracks import ASTRA, IN_ORDER, OPUS, RATIO

        f = self.fixture
        f.published(IN_ORDER)  # v1 in the registry; the opus finalist beats it
        f.track("opus-author", RATIO, authors=OPUS)
        f.track("gpt-author", IN_ORDER, authors=ASTRA)
        settings = config.load()  # the fixture's settings (make_ctx would reset its fake model)
        settings.root = f.tmp
        key = registry.key_of(f.problem, settings)
        before = registry.sha256(engine.compose(IN_ORDER))  # v1 (the registry learns it on first touch)
        real = selection.head_to_head
        write = concurrent("eligible", Harness.__new__(Harness))

        def head_to_head(*args, **kw):  # another worktree adds an eligible solver while the comparison runs
            out = real(*args, **kw)
            if kw.get("label") == "compare":
                write(settings, key)
            return out

        with mock.patch.object(selection, "head_to_head", side_effect=head_to_head):
            record = f.cross()
        self.assertEqual(record["outcome"]["outcome"], "promote")
        self.assertNotIn("track", record["decision"], record["decision"])  # nothing released
        self.assertIsNone(record["decision"].get("released"), record["decision"])
        self.assertIn("new comparison is required", record["decision"]["why"])
        view = registry.view(settings, key)
        self.assertEqual(view["incumbent"], before)  # the newer state stays as it is
        self.assertNotIn(registry.sha256(engine.compose(RATIO)), view["eligible"])
        state = coordinator.load_state(f.run_dir / "cross")
        self.assertTrue(state.get("comparisons_required"))
        self.assertTrue(state["comparisons_required"][-1]["foreign"])


class RollbackWrites(unittest.TestCase):
    """The automatic rollback (_Run.fallback): an empty incumbent, a recheck replay of the most recent eligible
    version, then the registry rollback against the token read BEFORE the replay."""

    def setUp(self):
        self.h = Harness(self)
        self.settings = self.h.ctx.settings
        self.key = registry.key_of(self.h.problem, self.settings)
        self.earlier = foreign_record(self.settings, self.key, "earlier")
        registry.add_eligible(self.settings, self.key, self.earlier, why="an earlier verified version")
        self.run = coordinator._Run(self.h.problem, self.h.ctx)
        self.run.kit = Kit(invariants=[], verifier="", tiny=[], stress=[])

    def recheck(self, during=None, failing: set[str] = frozenset()):
        settings, key = self.settings, self.key

        def fake(settings_, slug, problem, python, text, *, extra=(), workers=2, **_):  # required=, keep= (07, 21)
            sha = releases.sha256(text)
            suite = registry.regression_suite(settings, key)
            out = {"ok": sha not in failing, "sha256": sha, "regression": suite["size"],
                   "regression_cases": [c.name for c in suite["cases"]], "public": 1, "cases": 1,
                   "failed": ["tiny-a"] if sha in failing else [], "unmeasured": []}
            if during is not None:  # another worktree writes while this replay runs
                during(settings, key)
            return out
        return fake

    def test_a_foreign_write_during_the_replay_holds_the_rollback(self):
        for kind in ("publication", "eligible", "regression"):
            with self.subTest(kind=kind):
                self.setUp()
                with mock.patch.object(releases, "recheck", side_effect=self.recheck(concurrent(kind, self.h))):
                    self.assertIsNone(self.run.fallback("the published version was suspended"))
                view = registry.view(self.settings, self.key)
                self.assertNotEqual(view["incumbent"], self.earlier)
                if kind == "publication":  # the newer decision is preserved
                    self.assertEqual(view["incumbent"], registry.sha256(engine.compose(tagged("foreign-pub"))))
                required = self.run.st.get("comparisons_required") or []
                self.assertTrue(required and required[-1]["operation"] == "rollback", required)
                self.assertTrue(required[-1]["foreign"])

    def test_the_rollbacks_own_suspension_of_a_failing_target_can_proceed(self):
        newer = foreign_record(self.settings, self.key, "newer-but-broken")
        registry.add_eligible(self.settings, self.key, newer, why="a later verified version")
        with mock.patch.object(releases, "recheck", side_effect=self.recheck(failing={newer})):
            entry = self.run.fallback("the published version was suspended")
        self.assertIsNotNone(entry)
        view = registry.view(self.settings, self.key)
        self.assertIn(newer, view["suspended"])  # its own change, recognised under the key's lock
        self.assertEqual(view["incumbent"], self.earlier)
        self.assertFalse(self.run.st.get("comparisons_required"))

    def test_a_registry_rollback_needs_the_token_read_before_its_recheck(self):
        p = self.h.problem
        check = self.recheck()(self.settings, p.slug, p, "python", engine.compose(tagged("earlier")))
        with self.assertRaises(releases.Conflict):  # no token: never read after the replay
            releases.rollback(self.settings, p.slug, why="back", to=self.earlier, problem=p, recheck=check)
        token = registry.view(self.settings, self.key)["token"]
        concurrent("publication", self.h)(self.settings, self.key)
        with self.assertRaises(releases.NoTarget):  # the token moved: the newer decision stays
            releases.rollback(self.settings, p.slug, why="back", to=self.earlier, problem=p, recheck=check,
                              token=token)
        self.assertNotEqual(registry.view(self.settings, self.key)["incumbent"], self.earlier)


class FirstReleaseWrites(unittest.TestCase):
    """Task 6 (bullet 3): a single-track release with no comparison token (the baseline's first release, a release
    contest) publishes only against the token read before C5 ran anything; a foreign write during C5 holds it, and the
    token is never reread to force the publication."""

    def run_baseline(self, kind: str | None):
        h = Harness(self)
        settings = h.ctx.settings
        key = registry.key_of(h.problem, settings)
        write = concurrent(kind, h) if kind else None

        def approve(*args, **kw):  # another worktree writes while C5 runs (before the independent approval answers)
            if write is not None:
                write(settings, key)
            return h.approve(*args, **kw)

        h.mock_approve_release.side_effect = approve
        state = coordinator.baseline_phase(h.problem, h.ctx)
        return h, state, registry.view(settings, key)

    def test_a_foreign_write_during_c5_holds_the_first_release(self):
        for kind in ("publication", "eligible", "regression"):
            with self.subTest(kind=kind):
                h, state, view = self.run_baseline(kind)
                published = [e for e in registry.history(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings))
                             if e.get("action") == "publish" and e.get("actor") != FOREIGN]
                self.assertEqual(published, [], kind)  # never published against a token read after C5
                if kind == "publication":
                    self.assertEqual(view["incumbent"], registry.sha256(engine.compose(tagged("foreign-pub"))))
                required = state.get("comparisons_required") or []
                self.assertTrue(required and required[-1]["operation"] == "publication", required)
                self.assertTrue(required[-1]["foreign"])

    def test_an_unchanged_registry_lets_the_first_release_publish(self):
        h, state, view = self.run_baseline(None)
        self.assertEqual(state["status"], "released")
        self.assertIsNotNone(view["incumbent"])
        self.assertFalse(state.get("comparisons_required"))


class DesignationWrites(unittest.TestCase):
    """Task 6 (bullet 3): the fallback designation is a registry write like any other: it carries the token and the
    designation serial its ranking saw, an eligible incumbent refuses it, a foreign write during the ranking holds it
    (the earlier designation stays; a new ranking is recorded as required), a stale designation write is refused."""

    def setUp(self):
        self.h = Harness(self)
        self.settings = self.h.ctx.settings
        self.key = registry.key_of(self.h.problem, self.settings)
        self.run = coordinator._Run(self.h.problem, self.h.ctx)
        self.run.kit = Kit(invariants=[], verifier="", tiny=[], stress=[])
        text = engine.compose(tagged("fb"))
        self.sha = registry.sha256(text)
        self.pool = [{"name": "fb", "sha256": self.sha, "text": text, "candidate": "fb", "origin": "A2",
                      "source": "test"}]

    def ranking(self, during=None):
        def rank_pool(pool, **kw):  # the measurement of the pool; another worktree may write meanwhile
            if during is not None:
                during(self.settings, self.key)
            return [{"name": "fb", "sha256": self.sha, "tier": "fallback", "unresolved": ["no Docker replay"],
                     "public_native": True, "public_docker": None, "public_failed": [], "blocking_count": 0, "Q": None,
                     "source": "test"}]
        return rank_pool

    def earlier(self) -> str:
        sha = foreign_record(self.settings, self.key, "earlier-fallback")
        registry.set_fallback(self.settings, self.key, sha, tier="last-resort", why="an earlier ranking")
        return sha

    def test_a_foreign_write_during_the_ranking_holds_the_designation(self):
        for kind in ("publication", "eligible", "regression"):
            with self.subTest(kind=kind):
                self.setUp()
                before = self.earlier()
                with mock.patch.object(self.run, "rank_pool", side_effect=self.ranking(concurrent(kind, self.h))):
                    record = self.run.chain(self.pool, "test chain")
                self.assertIn("registry_error", record)
                self.assertNotIn("registry", record)
                designated = registry.fallback(self.settings, self.key)
                if kind == "publication":  # the publication superseded the earlier designation: nothing replaces it
                    self.assertIsNone(designated)
                    self.assertIsNotNone(registry.view(self.settings, self.key)["incumbent"])
                else:
                    self.assertEqual(designated["sha256"], before)  # the earlier designation stays
                required = self.run.st.get("comparisons_required") or []
                self.assertTrue(required and required[-1]["operation"] == "fallback designation", required)
                self.assertEqual(required[-1]["sha256"], self.sha)

    def test_an_unchanged_registry_lets_the_ranking_designate(self):
        self.earlier()
        with mock.patch.object(self.run, "rank_pool", side_effect=self.ranking()):
            record = self.run.chain(self.pool, "test chain")
        self.assertTrue(record.get("registry"), record)
        self.assertEqual(registry.fallback(self.settings, self.key)["sha256"], self.sha)
        self.assertFalse(self.run.st.get("comparisons_required"))

    def test_the_registry_refuses_a_stale_or_unauthenticated_designation(self):
        sha = foreign_record(self.settings, self.key, "designated")
        view = registry.view(self.settings, self.key)
        token, serial = view["token"], view["fallback_serial"]
        other = self.earlier()  # another chain designated after this one read the serial
        with self.assertRaises(registry.Conflict):
            registry.set_fallback(self.settings, self.key, sha, tier="fallback", why="stale", expected=token,
                                  serial=serial)
        self.assertEqual(registry.fallback(self.settings, self.key)["sha256"], other)
        view = registry.view(self.settings, self.key)
        registry.set_fallback(self.settings, self.key, sha, tier="fallback", why="current", expected=view["token"],
                              serial=view["fallback_serial"])
        self.assertEqual(registry.fallback(self.settings, self.key)["sha256"], sha)
        concurrent("eligible", self.h)(self.settings, self.key)  # a later eligibility change: the old token is stale
        with self.assertRaises(registry.Conflict):
            registry.set_fallback(self.settings, self.key, other, tier="fallback", why="old token", expected=token)
        published = foreign_record(self.settings, self.key, "published")
        registry.publish(self.settings, self.key, published, expected=registry.view(self.settings, self.key)["token"],
                         why="a release")
        with self.assertRaises(registry.Conflict):  # never a designation beside an eligible incumbent
            registry.set_fallback(self.settings, self.key, sha, tier="fallback", why="beside an incumbent")
        self.assertIsNone(registry.fallback(self.settings, self.key))


if __name__ == "__main__":
    unittest.main()
