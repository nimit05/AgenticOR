"""No model, solver, network, live registry or historical archive needed."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fora import config, engine, evolution, evolve_run, experience, history, registry, research, run
from fora.types import Budget, Candidate, Context
from tests.search_fixtures import formulation, read, train_cases
from tests.support import toy_problem


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)
        self.source = self.workspace / "AgenticOR-old"
        self.root = self.workspace / "research-memory"
        self.problem = toy_problem()
        self.slug = self.problem.slug
        self.runs = self.source / "runs" / self.slug
        self.settings = replace(config.load(), root=self.source)
        env = mock.patch.dict(
            os.environ, {"FORA_HISTORY": str(self.root), "FORA_REGISTRY": str(self.workspace / "empty")}
        )
        env.start()
        self.addCleanup(env.stop)

    def write(self, path, obj):
        history.atomic(path, json.dumps(obj))

    def test_distinct_provenance_without_duplicating_code_or_exposing_evaluation(self):
        body = "def solve(instance, limit):\n    return 'never to authors'\n"
        sha = evolution.digest(body.encode())
        self.write(self.runs / "design/first/seed-1.json", {"code": body, "method": "greedy"})
        self.write(
            self.runs / "paired/gpt-author/solutions/one/candidate.json", {"solver": body, "method": "greedy"}
        )
        self.write(self.runs / "combined/team/state.json", {"status": "running", "slug": self.slug})
        self.write(self.runs / "solo/state.json", {"baseline": {"verified": True, "method": "local search"}})
        self.write(self.runs / "solo/formulation.json", {"methods": [{"name": "unexplored bounds"}]})
        self.write(
            self.runs / "solo/failure-history.json",
            {
                "entries": [
                    {
                        "failures": [
                            {"class": "infeasible", "kind": "train", "message": "private hidden detail"},
                            {"class": "infeasible", "kind": "stress"},
                        ]
                    }
                ]
            },
        )
        self.write(self.runs / "different/pin.json", {"key_id": "incompatible"})
        self.write(
            self.runs / "different/team/state.json", {"baseline": {"verified": True, "method": "wrong spec"}}
        )
        self.write(self.source / "state/scoring-day/portal.json", {self.slug: {sha[:12]: 0.99234}})
        alias = self.workspace / "another"
        alias.symlink_to(self.source, target_is_directory=True)

        def backfill():
            return history.backfill(self.workspace, [self.source, alias], [self.slug], self.root)[self.slug]

        first = backfill()
        self.assertEqual(first, backfill())
        self.assertEqual((first["records"], first["distinct_code_files"], first["scored_solvers"]), (5, 1, 1))
        self.assertEqual((self.root / self.slug / "solvers" / (sha + ".py")).read_text(), body)
        self.assertIn("0.99234", (self.root / self.slug / "overview.md").read_text())
        self.assertIn("unfinished", (self.root / self.slug / "overview.md").read_text())
        archive = history.projection(self.settings, self.slug, "key", "combined", sha)
        self.assertEqual(archive["architectures"], {"design": 1, "single": 1, "paired": 1})
        self.assertEqual(archive["failures"], {"infeasible": 1})
        agenda = research.text(research.agenda({"archive": archive}))
        for want in ("local search", "greedy", "unexplored bounds", "infeasible"):
            self.assertIn(want, agenda)
        for secret in ("private hidden", "0.99234", "wrong spec", sha, "never to authors"):
            self.assertNotIn(secret, agenda)
        notes = experience.snapshot(
            self.settings, self.problem, registry.key_of(self.problem, self.settings), Path("next")
        )
        self.assertIn("local search", experience.brief(notes, consumer="a3"))

    def test_mode_respects_unknown_explicit_and_frozen_work(self):
        self.assertEqual(run.research_mode(self.settings, self.problem, "auto", None), "discovery")
        self.write(self.runs / "old/team/state.json", {"status": "running"})
        history.backfill(self.workspace, [self.source], [self.slug], self.root)
        self.assertEqual(run.research_mode(self.settings, self.problem, "auto", None), "improvement")
        self.assertEqual(run.research_mode(self.settings, self.problem, "discovery", None), "discovery")
        self.write(self.runs / "old/protocol.json", {"configuration": {"combined": {"independent": True}}})
        self.assertEqual(run.research_mode(self.settings, self.problem, "auto", "old"), "discovery")

    def test_invalid_journal_or_doi_or_topic_is_never_counted(self):
        lib = mock.Mock()
        lib.available.return_value = True
        row = {"title": "Knapsack models", "venue": research.EJOR, "doi": "10.1234/test"}
        lib.crossref_search.return_value = [
            row,
            row | {"doi": "bad"},
            row | {"venue": "different journal", "doi": "10.1234/a"},
            row | {"doi": "10.1234/b", "title": "Unrelated biology"},
        ]
        audit = research.journal(lib, self.problem, {}, {})
        self.assertEqual([r["doi"] for r in audit["records"]], [row["doi"]])
        self.assertTrue(all(call.kwargs["issn"] == research.ISSN for call in lib.crossref_search.call_args_list))
        lib.available.return_value = False
        self.assertEqual(research.journal(lib, self.problem, {}, {})["status"], "unavailable")
        for topic, doi, _ in research.READING:
            found = research.journal(lib, SimpleNamespace(name=topic), {}, {})
            self.assertEqual(found["status"], "unavailable")
            self.assertEqual(found["live_hits"], 0)
            self.assertEqual(found["records"][0]["doi"], doi)
            self.assertTrue(found["records"][0]["reading_only"])

    def test_hypotheses_require_verified_sources(self):
        dossier = {
            "entries": [
                {"id": "L1", "status": "verified", "basis": "abstract"},
                {"id": "L2", "status": "unverified"},
            ],
            "ideas": {"repair": [{"sources": ["L1"], "text": "bounded swaps"}]},
            "methods": [{"sources": ["L2"], "fit": "ignored"}],
            "inequalities": [{"sources": ["L1"], "statement": "valid bound"}],
        }
        ideas = research.experiments(dossier, {"preserve": ["greedy"]})
        self.assertEqual({r["owner"] for r in ideas}, {"A3", "A4"})
        self.assertTrue(all(r["parent"] == "greedy" and r["test"] for r in ideas))


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = config.load(
            overrides={"combined": {"enabled": True, "independent": False, "iterative_search": True}}
        )
        self.ctx = Context(Path(tmp.name), settings, "fake", Budget({}), workers=1)
        self.p = toy_problem()
        self.train = train_cases(self.p)
        body = read("greedy.py")
        self.seed = Candidate(body, "A2")
        second = Candidate(body.replace("weight", "cost"), "A2")
        self.parents = {p.id: p for p in (self.seed, second)}
        self.state = {
            "status": "ready",
            "spent": 0,
            "slices": [],
            "models": ["a", "b"],
            "budget": 7200,
            "lessons": [],
            "agenda": research.agenda({}),
        }

    def conduct(self, dispatch):
        return evolution.conduct(
            self.ctx, self.p, formulation(), self.train, self.parents, self.state, dispatch=dispatch
        )

    def test_budget_rotation_crossover_and_no_automatic_promotion(self):
        jobs = []

        def fake(job, ctx, timeout):
            self.assertEqual(job["workers"], 1)
            self.assertTrue(job["rebase"] and job["iterative"])
            self.assertLess(job["session_memory_mb"], 4000)
            self.assertEqual({case["kind"] for case in job["cases"]}, {"public", "train"})
            jobs.append(job)
            return {"seconds": timeout, "status": "done", "phases": [{"stop": "flat"}], "calls": 3, "evaluated": 4}

        with mock.patch.object(evolution.registry, "protect", side_effect=AssertionError):
            result = self.conduct(fake)
            self.assertEqual(result["spent"], 7200)
            self.assertEqual(result["status"], "complete")
            self.assertEqual({r["stage"] for r in result["slices"]}, {s[0] for s in evolution.STAGES})
            self.assertNotEqual(jobs[0]["seed_program"], jobs[1]["seed_program"])
            self.assertTrue(any(r["donor"] for r in result["slices"]))
            self.assertEqual(self.conduct(None)["spent"], 7200)

    def test_remeasure_a_provisional_improvement_and_pause_on_outage(self):
        changed = self.seed.solver.replace('it["weight"]', '-it["value"]', 1)

        def fake(job, ctx, timeout):
            if self.state["slices"]:
                self.assertEqual(job["seed_program"], changed)
                return {"seconds": 1, "calls": 1, "phases": [{"stop": "provider unavailable"}]}
            return {
                "status": "done",
                "seconds": 42,
                "calls": 2,
                "seed": {"metrics": {"combined_score": 1}},
                "programs": [{"code": changed, "metrics": {"combined_score": 1.1, "failures": 0, "feasible": 1}}],
            }

        self.assertEqual(self.conduct(fake)["status"], "paused")
        self.assertEqual(self.state["spent"], 43)
        self.assertTrue(self.state["slices"][0]["draft"])
        self.assertNotIn("active", self.state)
        self.assertEqual(history.read(self.ctx.run_dir / evolution.CHECKPOINT)["spent"], 43)
        file = next((self.ctx.run_dir / "drafts").glob("*.json"))
        file.write_text("{}")
        with self.assertRaisesRegex(ValueError, "saved draft changed"):
            self.conduct(None)

    def test_interruption_charged_once_and_live_worker_stops_at_guard(self):
        self.state["active"] = {"started": 0, "limit": 15}
        evolution.recover(self.ctx, self.state)
        evolution.recover(self.ctx, self.state)
        self.assertEqual(self.state["spent"], 15)
        proc = SimpleNamespace(pid=10, poll=lambda: None)
        with mock.patch("fora.memwatch.footprint_mb", return_value=1200), mock.patch(
            "fora.evolve_store.descendants", return_value=[11]
        ):
            with self.assertRaises(MemoryError):
                evolve_run._bounded_wait(proc, 30, 3500)

    def test_session_snapshot_is_immutable_and_resume_checks_the_training_data(self):
        settings = self.ctx.settings
        folder = self.ctx.run_dir / "saved"
        src = (registry.key_of(self.p, settings), self.parents, {}, formulation(), None, self.train)
        with mock.patch.object(evolution, "sources", return_value=src), mock.patch.object(
            evolution.experience, "snapshot", return_value={"informed": False}
        ) as snapshot, mock.patch.object(evolution.history, "capture"), mock.patch.object(
            evolution, "conduct", return_value={"status": "paused"}
        ):
            evolution.session(settings, self.p, folder, "fake", 120, False)
            evolution.session(settings, self.p, folder, "fake", 120, True)
            snapshot.assert_called_once()
            self.train[0] = replace(self.train[0], time_limit=self.train[0].time_limit + 1)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                evolution.session(settings, self.p, folder, "fake", 120, True)

    def test_strip_only_known_packaging_and_reject_unsafe_solver(self):
        self.assertEqual(evolution.body(engine.compose(self.seed.solver).encode()), self.seed.solver.rstrip())
        with self.assertRaises(evolution.safety.Unsafe):
            evolution.body(engine.compose("import subprocess\n" + self.seed.solver).encode())
        with self.assertRaises(ValueError):
            evolution.body(self.seed.solver.encode())
