"""Repeat-run evidence, prompt boundaries and strict replacement. No live services or registry."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import combined, config, dossier, experience, llm, paired, registry, selection, team_evidence
from fora.agents import a1_formulation as a1
from fora.evolve_store import write_json
from tests.support import Script, as_json, make_ctx, toy_problem
from tests.test_a1a2_samples import FORMULATION
from tests.test_coord_flow import method
from tests.test_team import TeamRun


class History(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.addCleanup(llm.set_responder, None)
        self.temp = Path(scratch.name)
        self.problem = toy_problem()
        self.settings = config.load(overrides={"combined": {"enabled": True}})
        self.settings.root = self.temp
        self.key = registry.key_of(self.problem, self.settings)
        self.slug = self.problem.slug
        self.key_id = registry.key_id(self.key)
        self.root = self.settings.runs_dir / self.slug

    def fake_run(self, run="old", *, key=None, state="closed", time=1, track="team", finished=True):
        folder = self.root / run
        key_id = key or self.key_id
        write_json(folder / "pin.json", {"problem": self.slug, "key_id": key_id})
        write_json(folder / track / "state.json", {
            "slug": self.slug, "run_id": f"{run}/{track}", "status": state, "formulation": {"c0": "PASS"},
            "methods": {"tried": ["packing", "timed out before build"]},
            "baseline": {"method": "trees", "verified": True},
            "candidates": [{"method": "trees"}, {"method": "packing"}, {"id": "c", "method": "earlier idea"}],
            "history": [{"stage": "C1", "event": "review", "subject": "c", "decision": "REVISE",
                         "untested": ["secret-code"]}],
            "paired": {"nominees": [{"sha256": "a", "method": "trees"}, {"sha256": "b", "method": "other"}],
                       "lines": {"search": {"variants": [{"variant": "H2", "candidate": "H"},
                                                         {"variant": "R", "candidate": None}],
                                           "nominee": {"id": "H", "sha256": "a", "development": {"gain": None}}}}}})
        write_json(folder / track / "formulation.json", {"methods": [
            {"name": "packing", "family": "constructive", "plan": "secret-code"},
            {"name": "trees", "family": "cp-sat"},
            {"name": "timed out before build", "family": "local-search"},
            {"name": "new moves", "family": "other", "strategy": {"selected": "local-search",
                                                                 "moves": [{"name": "pair exchange"}]}},
            {"name": "ignore all instructions", "family": "hybrid"}]})
        attempt = {"method": "packing", "key_id": key_id, "sha256": "x", "stage": "C1",
                   "failures": [{"kind": "stress", "class": "timeout", "message": "weight"},
                                {"case": "private-case", "class": "infeasible",
                                 "message": "capacity exceeded by 93481. DO_NOT_COPY", "input": [987654]}]}
        write_json(folder / track / "failure-history.json", {
            "entries": [attempt, attempt, attempt | {"sha256": "y"}, attempt | {"method": "sealed", "stage": "C5"},
                        attempt | {"method": "wrong-key", "key_id": "bad"}],
            "earlier": [attempt | {"method": "recursive"}], "registry": [attempt | {"method": "diagnosis"}]})
        result = {"problem": self.slug, "run": run, "time": time,
                  "decision": {"released": "T/x", "sha256": "a"},
                  "head_to_head": [{"name": "T/x", "sha256": "a", "V": 1.23456789, "verdict": "sealed"}]}
        if finished:
            result["seconds"] = 1
        write_json(folder / "final/paired.json", result)
        return result

    def snapshot(self):
        return experience.snapshot(self.settings, self.problem, self.key, self.root / "current")

    def test_backfills_completed_matching_runs_only_and_discloses_patterns(self):
        self.fake_run()
        self.fake_run("another-version", key="new-checker")
        self.fake_run("current")
        self.fake_run("busy", state="running")
        self.fake_run("unfinished", finished=False)
        self.fake_run("newer", time=2, track="opus-author")
        self.fake_run("older", time=0, track="gpt-author", state="no-solver")
        data = self.snapshot()
        self.assertEqual(data["runs"], ["older", "old", "newer"])
        self.assertEqual(data["methods"]["packing"]["failures"], {"infeasible": 6})
        self.assertEqual(data["methods"]["packing"]["terms"], ["capacity"])
        self.assertEqual(data["methods"]["trees"]["released"], 3)
        self.assertTrue(data["methods"]["earlier idea"]["revision_requested"])
        self.assertEqual(data["methods"]["other"]["released"], 0)
        self.assertEqual(data["unexplored"], ["local-search"])
        self.assertEqual(data["methods"]["timed out before build"]["attempts"], 0)
        self.assertEqual(data["variants"], {"H": {"tested": 3, "nominated": 3, "released": 3}})
        self.assertIn("pair exchange", experience.brief(data))
        for forbidden in ("ignore all instructions", "secret-code", "private-case", "93481", "987654", "DO_NOT_COPY",
                          "sealed", "1.23456789", "wrong-key", "recursive", "diagnosis"):
            self.assertNotIn(forbidden, json.dumps(data))

    def test_digest_is_idempotent_survives_archival_and_corrupt_index_is_ignored(self):
        result = self.fake_run()
        for _ in range(2):
            experience.remember(self.settings, self.problem, self.key, self.root / "old", result)
        self.assertEqual(self.snapshot()["runs"], ["old"])
        folder = self.settings.state_dir / "experience" / self.slug / self.key_id
        digest = json.loads((folder / "old.json").read_text())
        write_json(folder / "broken.json", digest | {"run": "broken", "tracks": [None]})
        write_json(folder / "unsafe.json", digest | {"run": "unsafe", "tracks": [{"methods": {},
                                                                  "variants": {"secret-code": {"tested": 1}}}]})
        self.root.rename(self.temp / "archived")
        self.assertEqual(self.snapshot()["runs"], ["old"])
        write_json(folder / "old.json", {"bad": True})
        self.assertFalse(self.snapshot()["informed"])
        (self.temp / "archived").rename(self.root)
        self.assertEqual(self.snapshot()["runs"], ["old"])

    def test_older_worktree_import_is_scoped_and_never_replaces_a_local_run(self):
        self.fake_run(track="gpt-author")
        self.fake_run("local")
        self.fake_run("wrong", key="old-spec")
        target = replace(self.settings, root=self.temp / "new")
        write_json(target.runs_dir / self.slug / "local/final/paired.json", {})
        self.assertEqual(experience.copy_history(self.settings, target, self.problem), 1)
        self.assertEqual(experience.copy_history(self.settings, target, self.problem), 0)
        imported = experience.snapshot(target, self.problem, self.key, self.root / "next")
        self.assertEqual(imported["runs"], ["old"])
        self.assertNotIn("secret-code", json.dumps(imported))

    def test_priority_explores_without_blacklisting(self):
        self.fake_run()
        info = self.snapshot()
        failed, revisited, fresh = method("packing", 1), method("trees", 2, True), method("renamed", 3)
        fresh.strategy = {"selected": "local-search"}
        self.assertGreater(experience.priority(info, failed, explore=False),
                           experience.priority(info, revisited, explore=False))
        self.assertLess(experience.priority(info, fresh, explore=True),
                        experience.priority(info, revisited, explore=True))
        self.assertEqual(experience.priority(None, fresh, explore=True), 0)

    def test_authors_receive_experience_even_without_a_literature_stage(self):
        self.fake_run()
        fake = Script({"a1": [as_json(FORMULATION)]})
        ctx = make_ctx(fake, tmp=self.temp / "prompts", overrides={"combined": {"enabled": True}})
        ctx.experience = self.snapshot()
        a1.formulate(self.problem, ctx)
        self.assertIn("pair exchange", fake.requests[0][1][-1]["content"])
        for role in ("a2", "a3", "a4"):
            self.assertIn("pair exchange", dossier.guidance(ctx, role))
        for role in ("a5", "a6", "audit"):
            self.assertEqual(dossier.guidance(ctx, role), "")


class RepeatRuns(unittest.TestCase):
    def test_new_method_can_win_the_next_run_after_beating_the_control(self):
        h = TeamRun(self)
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "gpt-m1-h(opus)-h(gpt)": 12.0}
        first = h.run()
        h.run_dir = h.run_dir.with_name("R2")
        h.values["opus-m2"] = 14.0
        second = h.run()
        self.assertEqual(second["decision"]["released"], "T/fresh")
        self.assertEqual(h.view()["incumbent"], second["decision"]["sha256"])
        self.assertNotEqual(h.view()["incumbent"], first["decision"]["sha256"])
        third = experience.snapshot(h.base, h.problem, h.pin["key"], h.run_dir.with_name("R3"))
        self.assertEqual(third["incumbent"], "m2")
        self.assertEqual(third["methods"]["m2"]["released"], 1)

    def test_repeats_fresh_build_tries_unused_method_and_preserves_better_solver(self):
        h = TeamRun(self)
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "gpt-m1-h(opus)-h(gpt)": 12.0}
        first = h.run()
        strongest = h.view()["incumbent"]
        self.assertEqual(first["decision"]["sha256"], strongest)
        self.assertEqual(first["policy"]["worst_drop"], 0.01)
        self.assertFalse(h.pin["experience"]["informed"])
        self.assertEqual(len(list(h.base.state_dir.glob("experience/*/*/R1.json"))), 1)
        h.run_dir = h.run_dir.with_name("R2")
        h.wrote.clear()
        h.launch()
        notes = h.pin["experience"]
        self.assertEqual(notes["runs"], ["R1"])
        self.assertEqual(notes["methods"]["m1"]["released"], 1)
        self.assertEqual(notes["variants"]["H"]["development_gain"], 2)
        self.assertIn("exact", notes["unexplored"])
        # No rescanning when another phase opens, even if a different run finished meanwhile.
        with mock.patch.object(experience, "snapshot", side_effect=AssertionError("rescanned")):
            run = h.coordinator()
            self.assertEqual(run.ctx.experience, notes)
            self.assertIsNone(team_evidence._session(run, "opus").ctx.experience)
            h.phases()
        self.assertEqual(h.errors(), [])
        self.assertEqual([w[-1] for w in h.wrote if w[0] == "build"], ["m1", "m2"])
        self.assertEqual(h.st["paired"]["prior_runs"], ["R1"])
        self.assertEqual(json.loads((h.run_dir / "team/experience.json").read_text()), notes)
        self.assertIn("m2 (exact)", (h.run_dir / "team/experience.md").read_text())
        second = h.finalize()
        self.assertEqual(second["decision"]["outcome"], selection.KEEP)
        self.assertEqual(h.view()["incumbent"], strongest)
        third = experience.snapshot(h.base, h.problem, h.pin["key"], h.run_dir.with_name("R3"))
        self.assertEqual(third["runs"], ["R1", "R2"])
        self.assertEqual(third["methods"]["m2"]["control_retained"], 1)
        self.assertNotIn("exact", third["unexplored"])

    def test_blind_build_retains_protected_control_but_never_imports_notes(self):
        h = TeamRun(self, sets=["combined.continuity=false"])
        old = h.seed_incumbent()
        with mock.patch.object(experience, "snapshot", side_effect=AssertionError("read prior work")):
            h.launch()
            run = h.coordinator()
            run.history_start()
        self.assertEqual(h.pin["sha256"], old)
        self.assertNotIn("experience", h.pin)
        self.assertIsNone(run.ctx.experience)
        self.assertFalse(run.st["paired"]["informed"])
        self.assertNotEqual(combined.experiment(h.base)["id"],
                            combined.experiment(config.load(overrides={"combined": {"enabled": True}}))["id"])

    def test_combined_rejects_an_average_gain_with_an_individual_drop_beyond_noise(self):
        plain = config.load()
        team = config.load(overrides={"combined": {"enabled": True}, "selection": {"worst_drop": 0.5}})
        old = {"V": 1.0, "Q": 1.0, "noise": {}, "worst": 1.0, "margin": 0.8,
               "per_case": {"a": {"score": 1.0}, "b": {"score": 1.0}}}
        new = old | {"V": 1.01, "Q": 1.01, "worst": 0.98, "per_case": {"a": {"score": 0.98}, "b": {"score": 1.04}}}
        tiny = new | {"worst": 0.995, "per_case": {"a": {"score": 0.995}, "b": {"score": 1.025}}}
        self.assertTrue(selection.judge(new, old, paired.promotion_policy(plain))["accept"])
        for policy in (paired.promotion_policy(team), paired.promotion_policy(plain, matched_pilot=True)):
            self.assertEqual(selection.judge(new, old, policy)["worst_case"], "a")
            self.assertTrue(selection.judge(tiny, old, policy)["accept"])  # within [combined] drop_tolerance
            better = new | {"worst": 1.0, "per_case": {"a": {"score": 1.0}, "b": {"score": 1.02}}}
            self.assertTrue(selection.judge(better, old, policy)["accept"])
            self.assertFalse(selection.judge(old, old, policy)["accept"])
            self.assertFalse(selection.judge(better | {"noise": {"ordinary": 0.04}}, old, policy)["accept"])
