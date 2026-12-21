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
from unittest import mock

from fora import coordinator, engine, registry
from fora import release as releases
from fora.agents import a5_checker as a5
from fora.types import OK, PASS, REGRESSION, Case
from tests.support import make_ctx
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


if __name__ == "__main__":
    unittest.main()
