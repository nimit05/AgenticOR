"""Focused research, final comparisons and receipt integrity. No live jobs or shared registry."""
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fora import champions, config, engine, evolution, finalize, history, panel_worker, receipts, registry
from fora.types import ADV_VALIDATION, VALIDATION, Candidate, Case
from tests.search_fixtures import formulation, read
from tests.support import toy_problem


class Portfolio(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.settings = replace(config.load(), root=self.root)
        self.enterContext(patch.dict(os.environ, {"FORA_HISTORY": str(self.root / "memory")}))
        self.p = toy_problem()
        self.key = registry.key_of(self.p, self.settings)
        self.slug = self.p.slug
        self.start = Candidate(read("greedy.py").rstrip(), "registry")
        self.lead = Candidate(self.start.solver.replace('it["weight"]', '-it["value"]', 1), "A3")
        self.control = engine.compose(self.start.solver).encode()
        self.new = engine.compose(self.lead.solver).encode()
        self.cases = []
        for n in range(6):
            path = self.root / f"{n}.json"
            path.write_text(json.dumps({"test": n, "values": [1, 2]}))
            self.cases.append(Case(f"c{n}", str(path), 2, VALIDATION))
        self.session = self.root / "state/evolution" / self.slug / "round"
        self.session.mkdir(parents=True)
        self.state = {"status": "complete", "problem": self.slug, "key": registry.key_id(self.key),
                      "leader": self.lead.id, "leader_sha256": registry.sha256(self.new),
                      "standings": {self.lead.id: 1.1}, "development": [evolution.case_hash(self.cases[0])]}
        (self.session / evolution.CHECKPOINT).write_text(json.dumps(self.state))
        (self.session / "leader.py").write_bytes(self.new)
        self.final = self.root / "final.json"
        self.final.write_text(json.dumps({self.slug: [c.to_dict() for c in self.cases[1:]]}))
        champions.archive_control(self.settings, self.key, self.control, "fixture")
        registry.protect(self.settings, self.key, registry.sha256(self.control), why="fixture")

    def test_all_starting_solvers_failing_one_case_cannot_shrink_confirmation(self):
        cases = self.cases[:2]
        state = {"lanes": [{}], "drafts": {}, "references": {}}
        work = evolution.Session(None, self.p, None, [], cases, {self.start.id: self.start}, state, None,
                                 lambda *a: {"c0": 10, "c1": None})
        with self.assertRaisesRegex(ValueError, "every starting solver failed"):
            work.qualify()
        self.assertFalse(state["references"])
        state.update(leader=self.start.id, references={"c0": 1})
        with self.assertRaisesRegex(ValueError, "incomplete confirmation"):
            work.qualify()
        state["references"]["c1"] = 1
        self.assertIsNone(work.standing({"c0": 100, "c1": None}))

    def test_bound_worker_is_killed_when_monitor_stops(self):
        proc = Mock(pid=777)
        proc.poll.return_value = None
        with patch("subprocess.Popen", return_value=proc), patch.object(
            panel_worker.evolve_run, "_bounded_wait", side_effect=MemoryError
        ) as wait, patch.object(panel_worker.evolve_run, "kill_tree") as kill:
            with self.assertRaises(MemoryError):
                evolution.measure(SimpleNamespace(python="python"), self.p, self.start, self.cases, 2)
            kill.assert_called_once_with(777)
            proc.wait.assert_called_once()
            self.assertLess(2 * wait.call_args.args[-1], 3800)

    def test_registry_and_portable_panels_suffice_without_any_run_tree(self):
        prepared = {self.slug: (self.key, {}, {}, formulation(), None, self.cases[:4], self.cases[4:])}
        bundle = self.root / "portable"
        evolution.export_inputs(bundle, prepared)
        path = bundle / "panels.json"
        key, parents, _, model, _, train, confirm = evolution.inputs(self.settings, self.p, path)
        self.assertEqual((key, len(parents), model.text()), (self.key, 1, formulation().text()))
        self.assertEqual((len(train), len(confirm)), (4, 2))
        Path(train[0].path).write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            evolution.inputs(self.settings, self.p, path)

    def test_archive_lookup_rechecks_real_pin(self):
        run = self.root / "sibling/runs" / self.slug / "previous"
        history.atomic(run / "pin.json", json.dumps({"key_id": registry.key_id(self.key)}))
        history.atomic(run / "team/state.json", json.dumps({"slug": self.slug}))
        with history.database(history.home(self.settings)) as db:
            history.Archive(history.home(self.settings), db).run(self.slug, run)
        self.assertEqual(list(history.combined_states(self.settings, self.slug, registry.key_id(self.key))),
                         [run / "team/state.json"])
        self.assertEqual(list(history.combined_states(self.settings, self.slug, "other")), [])
        history.atomic(run / "pin.json", json.dumps({"key_id": "changed"}))
        with self.assertRaisesRegex(ValueError, "compatible formulation"):
            evolution.sources(self.settings, self.p)

    def prepare(self, name="output"):
        return finalize.prepare(self.settings, {self.slug: self.p}, "round", self.final, self.root / name, "fake")

    def test_export_is_controlled_replayable_and_never_promotes(self):
        def simulate(raw, spec, cases, python):
            return {case.name: 10 if raw == self.control else 11 for case in cases}

        with patch.object(finalize, "measure", side_effect=simulate) as evaluate:
            answers = self.prepare()
            self.assertEqual(answers[self.slug]["reason"], "improved")
            self.assertEqual(self.prepare("replay"), answers)
            self.assertEqual(evaluate.call_count, 2)
            with self.assertRaisesRegex(ValueError, "unused"):
                self.prepare()
            Path(self.cases[1].path).write_text('{"different":1}')
            with self.assertRaisesRegex(ValueError, "panel or controls changed"):
                self.prepare("altered")
        self.assertEqual((self.root / "output/algorithms" / self.slug / "solve.py").read_bytes(), self.new)
        self.assertEqual(registry.view(self.settings, self.key)["incumbent"], registry.sha256(self.control))
        self.assertEqual((self.root / "output/manifest.txt").read_text().strip(),
                         f"{registry.sha256(self.new)}  {self.slug}/solve.py")

    def test_unclear_challenger_retained_but_not_selected(self):
        with patch.object(finalize, "measure", side_effect=lambda raw, spec, cases, python: {c.name: 1 for c in cases}):
            answers = self.prepare()
        self.assertEqual(answers[self.slug]["reason"], "inconclusive")
        self.assertEqual((self.root / "output/algorithms" / self.slug / "solve.py").read_bytes(), self.control)
        self.assertEqual((self.root / "output/evidence" / self.slug / "leader.py").read_bytes(), self.new)

    def test_public_failure_overrides_mean_gain(self):
        def simulate(raw, spec, cases, python):
            return {c.name: 10 if raw == self.control else (None if c in spec.public else 11) for c in cases}
        with patch.object(finalize, "measure", side_effect=simulate):
            answers = self.prepare()
        self.assertEqual(answers[self.slug]["reason"], "failed public cases")
        self.assertEqual(answers[self.slug]["selected"], registry.sha256(self.control))

    def test_advisory_failure_is_not_a_veto(self):
        a = {c.name: 10 for c in self.cases}
        b = {c.name: 20 for c in self.cases} | {"c1": None}
        self.assertEqual(finalize.decision(self.cases, "maximize", a, b)["ordinary_failures"], ["c1"])
        self.cases[1] = replace(self.cases[1], kind=ADV_VALIDATION)
        result = finalize.decision(self.cases, "maximize", a, b)
        self.assertEqual((result["ordinary_failures"], result["advisory_failures"]), ([], ["c1"]))

    def test_reformatted_development_input_and_modified_leader_rejected(self):
        Path(self.cases[1].path).write_text('{"values":[1,2],"test":0}')
        with self.assertRaisesRegex(ValueError, "previously exposed"):
            self.prepare()
        (self.session / "leader.py").write_bytes(self.control)
        with self.assertRaisesRegex(ValueError, "altered leader"):
            self.prepare()

    def test_scores_require_the_original_upload_manifest(self):
        file = self.root / "submission-9-result.json"
        file.write_text(json.dumps({"status": "completed", "id": "sample",
                                    "problems": [{"slug": self.slug, "score": 1.1}]}))
        path = self.root / "submission-9/algorithms" / self.slug / "solve.py"
        history.atomic(path, self.control)
        manifest = self.root / "submission-9-manifest.txt"
        with self.assertRaisesRegex(ValueError, "missing upload"):
            receipts.verified(file)
        line = f"{registry.sha256(self.control)}  {self.slug}/solve.py\n"
        manifest.write_text(line)
        self.assertEqual(receipts.verified(file)[1][self.slug][1], self.control)
        manifest.write_text(line + line)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            receipts.verified(file)
        manifest.write_text(line)
        path.write_bytes(self.new)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            receipts.verified(file)
