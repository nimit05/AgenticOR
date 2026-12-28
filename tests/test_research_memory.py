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

    def test_submission_results_reach_the_user_page_and_no_author(self):
        body = "def solve(instance, limit):\n    return 'uploaded'\n"
        for n, status, score in ((1, "completed", 1.04321), (2, "failed", 0.12345)):
            history.atomic(self.source / f"runs/submission-{n}/algorithms/{self.slug}/solve.py", body)
            history.atomic(self.source / f"runs/submission-{n}-manifest.txt",
                           f"{registry.sha256(body.encode())}  {self.slug}/solve.py\n")
            self.write(self.source / f"runs/submission-{n}-result.json",
                       {"id": "87eb25c5-f760", "status": status, "problems": [{"slug": self.slug, "score": score}]})
        for _ in range(2):  # again changes nothing
            found = history.backfill(self.workspace, [self.source], [self.slug], self.root)[self.slug]
            self.assertEqual(found["scored_solvers"], 1)
        page = (self.root / self.slug / "overview.md").read_text()
        self.assertIn("| 1.04321 | submission-1 (87eb25c5) |", page)
        self.assertNotIn("0.12345", page)
        self.assertNotIn("1.04321", json.dumps(history.projection(self.settings, self.slug, "key", "next")))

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
        self.confirm = [replace(c, name="confirm-" + c.name) for c in self.train[:2]]
        self.ids = list(self.parents)
        self.marks = {self.ids[0]: 10.0, self.ids[1]: 9.95}  # the toy problem maximizes
        self.state = {
            "status": "ready",
            "lanes": [{"model": "a", "spent": 0}, {"model": "b", "spent": 0}],
            "next": 0,
            "slices": [],
            "drafts": {},
            "references": {},
            "standings": {},
            "budget": 7200,
            "lessons": [],
            "agenda": research.agenda({}),
        }

    def conduct(self, dispatch):
        def measured(ctx, problem, cand, cases, workers):
            self.assertEqual([c.name for c in cases], [c.name for c in self.confirm])
            return {c.name: self.marks.get(cand.id, 10.0) for c in cases}

        return evolution.conduct(
            self.ctx, self.p, formulation(), self.train, self.confirm, self.parents, self.state, dispatch=dispatch,
            measured=measured
        )

    def improved(self, base, factor):
        """A changed program that wins its slice."""
        code = base.replace('it["weight"]', f'-{factor} * it["value"]', 1)
        return {
            "status": "done",
            "seconds": 1800,
            "calls": 2,
            "phases": [{"gain": 0.1, "attempts": [{"idea": "rank by value", "metrics": {"combined_score": 1.1}}]}],
            "seed": {"metrics": {"combined_score": 1}},
            "programs": [{"code": code, "metrics": {"combined_score": 1.1, "failures": 0, "feasible": 1}}],
        }

    def test_two_writers_spend_the_budget_mostly_on_the_leader(self):
        jobs = []

        def fake(job, ctx, timeout):
            self.assertEqual(job["workers"], evolution.LANE_WORKERS)
            self.assertTrue(job["rebase"] and job["iterative"] and job["edits"])
            self.assertLess(2 * job["session_memory_mb"], 4000)
            self.assertEqual({c["time_limit"] for c in job["cases"]}, {c.time_limit for c in self.train})  # full limits
            self.assertFalse({c["name"] for c in job["cases"]} & {c.name for c in self.confirm})
            jobs.append(job)
            return {"seconds": timeout, "status": "done", "phases": [{"stop": "flat"}], "calls": 3, "evaluated": 4}

        with mock.patch.object(evolution.registry, "protect", side_effect=AssertionError):
            result = self.conduct(fake)
            self.assertEqual(result["status"], "complete")
            for lane in result["lanes"]:
                self.assertAlmostEqual(lane["spent"], 7200, delta=15)
            self.assertEqual(result["leader"], self.ids[0])
            rows = result["slices"]
            self.assertEqual({r["model"] for r in rows}, {"a", "b"})
            self.assertEqual({r["stage"] for r in rows}, set(evolution.FOCUS))
            self.assertEqual(sum(r["parent"] == self.ids[0] for r in rows), 6)
            self.assertEqual(len(rows), 8)
            self.assertTrue(any(r["donor"] for r in rows))
            done = len(jobs)
            self.conduct(fake)
            self.assertEqual(len(jobs), done)

    def test_a_weak_starting_solver_only_lends_ideas(self):
        self.marks[self.ids[1]] = 9.0
        rows = self.conduct(lambda job, ctx, timeout: {"seconds": timeout, "status": "done", "calls": 1})["slices"]
        self.assertEqual({r["parent"] for r in rows}, {self.ids[0]})
        self.assertIn(self.ids[1], {r["donor"] for r in rows})

    def test_only_a_confirmed_draft_takes_the_lead(self):
        self.state["lanes"] = self.state["lanes"][:1]
        self.state["budget"] = 3 * evolution.SLICE
        seeds = []

        def fake(job, ctx, timeout):
            seeds.append(job["seed_program"])
            result = self.improved(self.seed.solver, len(seeds))
            draft = Candidate(result["programs"][0]["code"], "A3", parent=self.seed.id)
            self.marks[draft.id] = {1: 9.99, 2: 10.5}.get(len(seeds), 0)  # the first win was noise, the second is real
            return result

        state = self.conduct(fake)
        first, second, _ = state["slices"]
        self.assertNotIn("leads", first)
        self.assertIn("not confirmed", state["lessons"][0])
        self.assertTrue(second["leads"])
        self.assertEqual((state["leader"], state["start"]), (second["draft"], self.ids[0]))
        self.assertEqual(seeds[:2], [self.seed.solver] * 2)
        self.assertNotEqual(second["draft"], first["draft"])
        file = next((self.ctx.run_dir / "drafts").glob("*.json"))
        file.write_text("{}")
        with self.assertRaisesRegex(ValueError, "saved draft changed"):
            self.conduct(None)

    def test_one_writers_outage_leaves_the_other_working(self):
        def fake(job, ctx, timeout):
            if job["models"] == ["b"]:
                return {"seconds": 1, "calls": 1, "phases": [{"stop": "provider unavailable"}]}
            return {"seconds": timeout, "status": "done", "calls": 1}

        state = self.conduct(fake)
        self.assertEqual(state["status"], "paused")
        self.assertAlmostEqual(state["lanes"][0]["spent"], 7200, delta=15)
        self.assertLess(state["lanes"][1]["spent"], 15)
        saved = history.read(self.ctx.run_dir / evolution.CHECKPOINT)
        self.assertEqual(saved["lanes"][1]["paused"], "provider unavailable")
        self.assertFalse(any("active" in lane for lane in saved["lanes"]))

    def test_a_remainder_too_short_for_a_model_call_ends_the_session(self):
        left = 17

        def fake(job, ctx, timeout):
            self.assertGreater(timeout, evolution.RESERVE)
            return {"seconds": timeout - left, "status": "done", "calls": 1}

        self.state["budget"] = evolution.SLICE
        state = self.conduct(fake)
        self.assertEqual(state["status"], "complete")
        self.assertEqual(len(state["slices"]), 2)
        self.assertFalse(any("paused" in lane for lane in state["lanes"]))

    def test_drawn_cases_lose_their_answers_and_never_repeat(self):
        file = self.ctx.run_dir / "panels.json"
        rows = [c.to_dict() | {"kind": "validation", "expected": {"witness_objective": 3}} for c in self.train]
        self.write(file, {self.p.slug: {"train": rows[:1], "confirm": rows[1:2]}})
        train, confirm = evolution.supplied(file, self.p)
        self.assertEqual({(c.kind, c.expected) for c in [*train, *confirm]}, {("train", None)})
        self.write(file, {self.p.slug: {"train": rows, "confirm": rows[:1]}})
        with self.assertRaisesRegex(ValueError, "repeated"):
            evolution.supplied(file, self.p)

    def write(self, path, obj):
        history.atomic(path, json.dumps(obj))

    def test_interruption_charged_once_and_live_worker_stops_at_guard(self):
        self.state["lanes"][0]["active"] = {"started": 0, "limit": 15}
        evolution.recover(self.ctx, self.state)
        evolution.recover(self.ctx, self.state)
        self.assertEqual([lane["spent"] for lane in self.state["lanes"]], [15, 0])
        proc = SimpleNamespace(pid=10, poll=lambda: None)
        with mock.patch("fora.memwatch.footprint_mb", return_value=1200), mock.patch(
            "fora.evolve_store.descendants", return_value=[11]
        ):
            with self.assertRaises(MemoryError):
                evolve_run._bounded_wait(proc, 30, 3500)

    def test_session_snapshot_is_immutable_and_resume_checks_the_training_data(self):
        settings = self.ctx.settings
        folder = self.ctx.run_dir / "saved"
        for i in range(9):
            self.write(folder.parent / f"case-{i}.json", {"training": i})
        self.train = [replace(self.train[0], path=str(folder.parent / f"case-{i}.json"), name=f"case-{i}")
                      for i in range(9)]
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

    def test_a_small_public_case_does_not_take_a_training_slot(self):
        cases = []
        for i in range(12):
            file = self.ctx.run_dir / f"{i:02}.json"
            file.write_text(" " * 10**6 + "0" * i)
            cases.append(replace(self.train[0], name=file.stem, path=str(file)))
        first, second = (evolution.panel(self.p, cases, i) for i in (0, 1))
        self.assertEqual([c.name for c in first][:2], ["11", "07"])  # the largest and a middle one decide a stop
        self.assertEqual((len(first), len(second)), (evolution.PANEL,) * 2)
        self.assertFalse({c.name for c in first} & {c.name for c in second})

    def test_strip_only_known_packaging_and_reject_unsafe_solver(self):
        self.assertEqual(evolution.body(engine.compose(self.seed.solver).encode()), self.seed.solver.rstrip())
        with self.assertRaises(evolution.safety.Unsafe):
            evolution.body(engine.compose("import subprocess\n" + self.seed.solver).encode())
        with self.assertRaises(ValueError):
            evolution.body(self.seed.solver.encode())
