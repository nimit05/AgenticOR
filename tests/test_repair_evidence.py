"""Reuse of applicable verification evidence (reviewer item P2). Owner: five-fx4-repair.

    starter/.venv/bin/python -m unittest tests.test_repair_evidence -v

fora.evidence (keys on hashes only: solver bytes, input bytes, time limit, checker, interpreter; resource-dependent and
unmeasured outcomes never stored; the trail of every reused row), the coordinator's C1 -> C2 reuse, reuse across runs
(a paired run's tracks and final step share the store) and the reuse of A5's REVISE for identical failures.
"""

import hashlib
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, evidence
from fora.types import (CHECKER_ERROR, HOST_SLEPT, INFEASIBLE, INVALID_JSON, OK, REGRESSION, TIMEOUT, Candidate, Case,
                        Report, RunResult)
from tests.test_coord_flow import Harness, tagged

REUSE_ON = {"reuse_evidence": True, "reuse_reviews": True, "feasibility": False}


def judged(solution: str | None) -> dict:
    """The engine's record of the output it judged: the file's length and SHA-256 (fora.engine._attempt)."""
    if not solution or not Path(solution).is_file():
        return {}
    data = Path(solution).read_bytes()
    return {"output_bytes": len(data), "output_sha256": hashlib.sha256(data).hexdigest()}


def row(case: str, status: str = OK, solution: str | None = None) -> RunResult:
    return RunResult(case=case, kind="regression", status=status, message="feasible" if status == OK else "x",
                     objective=10.0 if status == OK else None, claimed=10.0, seconds=1.5, limit=5, solution=solution,
                     checked=True, **judged(solution))


def engine_sha(source: str) -> str:
    return evidence.sha256_text(source)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-evidence-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.checker = self.root / "check.py"
        self.checker.write_text("# checker v1\n")
        self.store = evidence.Store(self.root / "store", python="/py", checker=str(self.checker))
        self.a = self.file("a.json", {"n": 1})
        self.solution = self.file("kept/a.json", {"objective_value": 10, "x": [1]})

    def file(self, name: str, data) -> str:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return str(path)

    def test_keys_on_bytes_content_limit_checker_and_interpreter_only(self):
        case = Case("reg-a", self.a, 5, REGRESSION)
        self.assertTrue(self.store.put("S1", case, row("reg-a", OK, self.solution), {"run": "p/r1", "label": "C1-1"}))
        self.assertFalse(self.store.put("S1", case, row("reg-a", OK, self.solution), {"run": "p/r2"}))  # written once
        renamed = Case("block-a", self.file("copy/a.json", {"n": 1}), 5, REGRESSION)  # same content, other name
        hit = self.store.get("S1", renamed)
        self.assertEqual(hit["origin"]["run"], "p/r1")
        self.assertIsNone(self.store.get("S2", case))  # never across different solver bytes
        self.assertIsNone(self.store.get("S1", Case("reg-b", self.file("b.json", {"n": 2}), 5, REGRESSION)))
        self.assertIsNone(self.store.get("S1", replace(case, time_limit=60)))
        other = evidence.Store(self.root / "store", python="/py", checker=str(self.file("c2.py", "v2")))
        self.assertIsNone(other.get("S1", case))  # another checker
        self.assertIsNone(evidence.Store(self.root / "store", python="/other", checker=str(self.checker)).get("S1", case))
        Path(self.solution).unlink()  # an output-judged result without its kept output no longer applies
        self.assertIsNone(self.store.get("S1", case))

    def test_a_changed_cached_answer_is_a_miss_and_runs_again(self):
        """Plan task 7: change a cached answer from 10 to 0 while keeping its path: the stored result no longer
        verifies against the judged output's length and SHA-256, the case runs again and the fresh result replaces
        the stale record, which is kept with its origin."""
        case = Case("reg-a", self.a, 5, REGRESSION)
        calls = []

        def run(batch):
            calls.append([c.name for c in batch])
            kept = self.file(f"run{len(calls)}/{batch[0].name}.json", {"objective_value": 10, "x": [1]})
            return Report([row(c.name, OK, kept) for c in batch])

        evidence.evaluate("SOURCE", [case], store=self.store, run=run, origin={"run": "p/r1", "label": "C1-1"})
        stored = self.store.get(engine_sha("SOURCE"), case)
        self.assertIsNotNone(stored)
        kept = Path(stored["row"]["solution"])
        kept.write_text(json.dumps({"objective_value": 99, "x": [1]}))  # the same path and length, another answer
        self.assertEqual(self.store.lookup(engine_sha("SOURCE"), case), (None, "the kept output's SHA-256 changed"))
        kept.write_text(json.dumps({"objective_value": 0, "x": [1]}))  # 10 -> 0
        hit, why = self.store.lookup(engine_sha("SOURCE"), case)
        self.assertIsNone(hit)
        self.assertIn("changed", why)
        report, reused = evidence.evaluate("SOURCE", [case], store=self.store, run=run, origin={"run": "p/r2"})
        self.assertEqual((len(calls), reused), (2, {}))  # a rerun, nothing adopted
        fresh = self.store.get(engine_sha("SOURCE"), case)
        self.assertEqual(fresh["origin"]["run"], "p/r2")
        record = json.loads(Path(self.store.path_of(fresh["key"])).read_text())
        (gone,) = record["supersedes"]
        self.assertEqual(gone["origin"]["run"], "p/r1")  # the original source is preserved
        self.assertIn("changed", gone["why"])
        self.assertTrue((Path(self.store.path_of(fresh["key"])).parent / gone["file"]).is_file())
        _again, reused = evidence.evaluate("SOURCE", [case], store=self.store, run=run, origin={"run": "p/r3"})
        self.assertEqual((len(calls), reused[case.name]["from"]["run"]), (2, "p/r2"))

    def test_corrupt_edited_or_unverifiable_records_are_misses(self):
        case = Case("reg-a", self.a, 5, REGRESSION)
        self.assertTrue(self.store.put("S1", case, row("reg-a", OK, self.solution), {"run": "p/r1"}))
        path = Path(self.store.path_of(self.store.key("S1", case)))
        data = json.loads(path.read_text())
        edited = dict(data, row=dict(data["row"], objective=99.0))  # valid JSON, edited content
        path.write_text(json.dumps(edited))
        self.assertIsNone(self.store.get("S1", case))
        self.assertIn("seal", self.store.lookup("S1", case)[1])
        path.write_text("{not json")
        self.assertIn("corrupt", self.store.lookup("S1", case)[1])
        self.assertTrue(self.store.put("S1", case, row("reg-a", OK, self.solution), {"run": "p/r2"}))  # refreshed
        self.assertEqual(self.store.get("S1", case)["origin"]["run"], "p/r2")
        self.assertEqual(len(list(path.parent.glob(f"{path.stem}.stale-*.json"))), 1)
        unverifiable = replace(row("reg-b", OK, self.solution), output_sha256=None)
        self.assertFalse(self.store.put("S1", Case("reg-b", self.file("b.json", {"n": 2}), 5), unverifiable, {}))
        bad_json = replace(row("reg-c", INVALID_JSON, None))  # judged on an output file it no longer has
        self.assertFalse(self.store.put("S1", Case("reg-c", self.file("c.json", {"n": 3}), 5), bad_json, {}))

    def test_the_key_covers_seed_run_settings_and_environment(self):
        case = Case("reg-a", self.a, 5, REGRESSION)
        self.assertTrue(self.store.put("S1", case, row("reg-a", OK, self.solution), {"run": "p/r1"}))
        self.assertIsNotNone(self.store.get("S1", case))
        self.assertIsNone(self.store.get("S1", case, seed=7))  # another seed
        for other in (dict(slug="other"), dict(workers=4)):
            store = evidence.Store(self.root / "store", python="/py", checker=str(self.checker), **other)
            self.assertIsNone(store.get("S1", case), other)
        with mock.patch.object(engine, "MEMORY_MB", 8192):  # another sandbox
            self.assertIsNone(self.store.get("S1", case))
        with mock.patch.object(evidence, "_code", lambda: {"engine": "x" * 64}):  # another engine
            self.assertIsNone(self.store.get("S1", case))
        venv = self.root / "env" / "venv"
        (venv / "bin").mkdir(parents=True)
        python = venv / "bin" / "python"
        python.write_text("#!")
        (self.root / "env" / "requirements.lock").write_text("numpy==2.1.0\n")
        site = venv / "lib" / "python3.14" / "site-packages"
        site.mkdir(parents=True)
        store = evidence.Store(self.root / "store", python=str(python), checker=str(self.checker))
        self.assertTrue(store.put("S1", case, row("reg-a", OK, self.solution), {"run": "p/env"}))
        self.assertIsNotNone(store.get("S1", case))
        (site / "scipy-1.15.0.dist-info").mkdir()  # a package installed into the environment
        self.assertIsNone(store.get("S1", case))
        (site / "scipy-1.15.0.dist-info").rmdir()
        self.assertIsNotNone(store.get("S1", case))
        (self.root / "env" / "requirements.lock").write_text("numpy==2.2.0\n")  # another lock
        self.assertIsNone(store.get("S1", case))

    def test_an_input_or_checker_changed_while_it_ran_is_not_stored(self):
        case = Case("reg-a", self.a, 5, REGRESSION)

        def run(batch):
            Path(self.a).write_text(json.dumps({"n": 99}))  # the input is rewritten during the run
            return Report([row(c.name, OK, self.solution) for c in batch])

        evidence.evaluate("SOURCE", [case], store=self.store, run=run, origin={})
        self.assertFalse(any(self.store.folder.rglob("*.json")))

        def checker_changes(batch):
            self.checker.write_text("# checker v2\n")
            return Report([row(c.name, OK, self.solution) for c in batch])

        evidence.evaluate("SOURCE", [case], store=self.store, run=checker_changes, origin={})
        self.assertFalse(any(self.store.folder.rglob("*.json")))

    def test_adoption_checks_the_copy_and_keeps_the_trail(self):
        case = Case("reg-a", self.a, 5, REGRESSION)
        calls = []

        def run(batch):
            calls.append(1)
            kept = self.file(f"run{len(calls)}/{batch[0].name}.json", {"objective_value": 10, "x": [1]})
            return Report([row(c.name, OK, kept) for c in batch])

        evidence.evaluate("SOURCE", [case], store=self.store, run=run, origin={"run": "p/r1", "label": "C1-1"})
        keep = self.root / "keep2"
        _report, reused = evidence.evaluate("SOURCE", [case], store=self.store, run=run, keep=keep,
                                            origin={"run": "p/r2", "label": "C2-1"})
        self.assertEqual(reused[case.name]["output_sha256"], judged(str(keep / "reg-a.json"))["output_sha256"])
        _report, reused = evidence.evaluate("SOURCE", [case], store=self.store, run=run, keep=self.root / "keep3",
                                            origin={"run": "p/r3", "label": "C2-1"})
        self.assertEqual(reused[case.name]["from"]["run"], "p/r1")  # a chain of reuses names the run that measured it
        trail = Path(self.store.path_of(reused[case.name]["key"])).with_suffix(".trail.jsonl")
        self.assertEqual([json.loads(line)["run"] for line in trail.read_text().splitlines()], ["p/r2", "p/r3"])

        def damaged_copy(src, dst, *a, **kw):  # the copy made into the new run's folder differs from what was judged
            Path(dst).write_text(json.dumps({"objective_value": 0, "x": [1]}))
            return dst

        with mock.patch.object(evidence.shutil, "copyfile", side_effect=damaged_copy):
            _report, reused = evidence.evaluate("SOURCE", [case], store=self.store, run=run, keep=self.root / "keep4",
                                                origin={"run": "p/r4"})
        self.assertEqual((reused, len(calls)), ({}, 2))

    def test_resource_dependent_and_unmeasured_outcomes_are_never_stored(self):
        case = Case("reg-a", self.a, 5, REGRESSION)
        for status in (TIMEOUT, "memory", HOST_SLEPT, CHECKER_ERROR):
            self.assertFalse(self.store.put("S1", case, row("reg-a", status), {}), status)
        self.assertFalse(self.store.put("S1", case, row("reg-a", OK, None), {}))  # no kept output to judge
        self.assertTrue(self.store.put("S1", case, row("reg-a", "crash"), {}))
        self.assertEqual(self.store.get("S1", case)["row"]["status"], "crash")

    def test_evaluate_runs_only_the_rest_and_keeps_the_trail(self):
        cases = [Case("reg-a", self.a, 5, REGRESSION), Case("reg-b", self.file("b.json", {"n": 2}), 5, REGRESSION)]
        calls = []

        def run(batch):
            calls.append([c.name for c in batch])
            out = []
            for c in batch:
                kept = self.file(f"run{len(calls)}/{c.name}.json", {"objective_value": 10, "x": [1]})
                Path(kept).with_suffix(".log").write_text("log")
                out.append(row(c.name, INFEASIBLE if c.name == "reg-b" else OK, kept))
            return Report(out)

        first, reused = evidence.evaluate("SOURCE", cases, store=self.store, run=run, origin={"label": "C1-1"})
        self.assertEqual((calls, reused), ([["reg-a", "reg-b"]], {}))
        keep = self.root / "keep"
        second, reused = evidence.evaluate("SOURCE", [*cases, Case("new", self.file("n.json", {"n": 3}), 5)],
                                           store=self.store, run=run, keep=keep, origin={"label": "C2-1"})
        self.assertEqual(calls[-1], ["new"])
        self.assertEqual(sorted(reused), ["reg-a", "reg-b"])
        self.assertEqual(reused["reg-a"]["from"]["label"], "C1-1")
        self.assertEqual([r.case for r in second.results], ["reg-a", "reg-b", "new"])
        self.assertEqual([r.status for r in second.results][:2], [OK, INFEASIBLE])
        self.assertEqual(second.results[0].solution, str(keep / "reg-a.json"))  # copied into the new folder
        self.assertTrue((keep / "reg-a.log").is_file())
        _third, reused = evidence.evaluate("OTHER BYTES", cases, store=self.store, run=run, origin={})
        self.assertEqual(reused, {})  # different bytes: everything runs again


class CoordinatorReuseTest(unittest.TestCase):
    def harness(self, overrides=None) -> Harness:
        h = Harness(self, overrides=(overrides or {}) | {"repair": REUSE_ON})
        original = h.evaluate

        def writing(source, cases, **kw):  # the harness's engine keeps a real output file per ok row and records
            report = original(source, cases, **kw)  # its length and SHA-256, as fora.engine does
            for r in report.results:
                if r.solution:
                    Path(r.solution).parent.mkdir(parents=True, exist_ok=True)
                    Path(r.solution).write_text(json.dumps({"objective_value": 10.0, "chosen": [1]}))
            return Report([replace(r, **judged(r.solution)) for r in report.results])

        h.mock_evaluate.side_effect = writing
        return h

    def test_c2_reuses_the_same_candidates_c1_results(self):
        h = self.harness(overrides={"data": {"gate": 0}})
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        (tag1, c1), (tag2, c2) = h.evaluations[0], h.evaluations[1]
        self.assertEqual(tag1, tag2)
        self.assertNotIn(h.problem.public[0].name, [c.name for c in c2])  # C1 ran it on the same bytes
        cand = state["incumbent"]["id"]
        saved = json.loads((h.ctx.run_dir / "solutions" / cand / "C2-1.json").read_text())
        self.assertEqual(saved["reused"][h.problem.public[0].name]["from"]["label"], "C1-1")
        self.assertEqual(saved["reused"][h.problem.public[0].name]["from"]["run"], "toyknap/r1")
        self.assertTrue(state["evidence_reused"])
        # C5 is a clean rerun: the release check ran the public cases again
        self.assertTrue(any(h.problem.public[0].name in [c.name for c in cases] for _t, cases in h.evaluations[2:]))

    def test_another_run_of_the_same_bytes_reuses_through_the_shared_store(self):
        h = self.harness()
        run1 = coordinator._Run(h.problem, h.ctx)
        cand = Candidate(solver=tagged("same"), origin="A2", method="m1")
        case = h.problem.public[-1]
        run1.evaluate(cand, [case], "C1-1", reuse=True)
        from tests.support import make_ctx

        ctx2 = make_ctx(None, tmp=h.ctx.run_dir.parent / "r2" / "final", overrides={"repair": REUSE_ON})
        ctx2.settings.root = h.ctx.settings.root
        run2 = coordinator._Run(h.problem, ctx2)
        report = run2.evaluate(cand, [case], "fallback", reuse=True)
        self.assertEqual(len(h.evaluations), 1)  # the second run did not run it again
        self.assertTrue(report.results[0].ok)
        saved = json.loads((ctx2.run_dir / "solutions" / cand.id / "fallback.json").read_text())
        self.assertEqual(saved["reused"][case.name]["from"]["run"], "toyknap/r1")
        other = Candidate(solver=tagged("other"), origin="A2", method="m1")
        run2.evaluate(other, [case], "C1-1", reuse=True)
        self.assertEqual(len(h.evaluations), 2)  # different bytes always run
        run2.evaluate(cand, [case], "C5", reuse=False)
        self.assertEqual(len(h.evaluations), 3)  # without reuse (C5, comparisons) it always runs

    def second_run(self, h: Harness):
        from tests.support import make_ctx

        ctx2 = make_ctx(None, tmp=h.ctx.run_dir.parent / "r2" / "final", overrides={"repair": REUSE_ON})
        ctx2.settings.root = h.ctx.settings.root
        return coordinator._Run(h.problem, ctx2)

    def test_a_changed_cached_answer_runs_again_in_the_next_run(self):
        """Plan task 7 acceptance: a cached answer changed from 10 to 0 at the same path is not adopted; the case runs
        again and the refresh is recorded."""
        h = self.harness()
        run1 = coordinator._Run(h.problem, h.ctx)
        cand = Candidate(solver=tagged("same"), origin="A2", method="m1")
        case = h.problem.public[-1]
        run1.evaluate(cand, [case], "C1-1", reuse=True)
        kept = h.ctx.run_dir / "solutions" / cand.id / "C1-1" / f"{case.name}.json"
        self.assertEqual(json.loads(kept.read_text())["objective_value"], 10.0)
        kept.write_text(json.dumps({"objective_value": 0.0, "chosen": [1]}))  # the same path, another answer
        run2 = self.second_run(h)
        report = run2.evaluate(cand, [case], "C2-1", reuse=True)
        self.assertEqual(len(h.evaluations), 2)  # measured again
        self.assertEqual(report.results[0].objective, 10.0)
        saved = json.loads((run2.ctx.run_dir / "solutions" / cand.id / "C2-1.json").read_text())
        self.assertNotIn("reused", saved)
        (refresh,) = run2.st["evidence_refreshed"]
        self.assertIn("kept output's length changed", refresh["why"][0])
        run3 = self.second_run(h)  # the refreshed record is reused by the next run
        run3.evaluate(cand, [case], "C2-2", reuse=True)
        self.assertEqual(len(h.evaluations), 2)

    def test_run_settings_seeds_and_fresh_measurements(self):
        """Another concurrency is another key; a seeded run keys on its seed; a comparison, a timing reference and a
        release check (reuse off) always measure."""
        h = self.harness()
        run1 = coordinator._Run(h.problem, h.ctx)
        cand = Candidate(solver=tagged("same"), origin="A2", method="m1")
        case = h.problem.public[-1]
        run1.evaluate(cand, [case], "C1-1", reuse=True)
        run1.evaluate(cand, [case], "C1-2", reuse=True)
        self.assertEqual(len(h.evaluations), 1)
        record = json.loads(next(run1.evidence_store().folder.rglob("*/*.json")).read_text())
        self.assertEqual(record["detail"]["settings"]["slug"], h.problem.slug)
        self.assertEqual(record["detail"]["settings"]["workers"], h.ctx.workers)
        self.assertEqual(record["material"]["seed"], None)
        for label, kw in (("compare-1", {"seed": 1}), ("reference", {}), ("C5", {"reuse": False})):
            run1.evaluate(cand, [case], label, **kw)
        self.assertEqual(len(h.evaluations), 4)  # each of them measured
        run1.evaluate(cand, [case], "line-1", seed=3, reuse=True)
        run1.evaluate(cand, [case], "line-2", seed=4, reuse=True)
        run1.evaluate(cand, [case], "line-3", seed=3, reuse=True)
        self.assertEqual(len(h.evaluations), 6)  # seeds 3 and 4 measured once each
        h.ctx.workers = h.ctx.workers + 2  # other concurrent case runs: other run settings
        run2 = coordinator._Run(h.problem, h.ctx)
        run2.evaluate(cand, [case], "C1-3", reuse=True)
        self.assertEqual(len(h.evaluations), 7)

    def blocking(self, h: Harness, message=None) -> Case:
        case = Case("reg-hard", h.variant("reg-hard"), 5, REGRESSION, expected=h.witnessed("reg-hard"))
        h.kit = replace(h.kit, regression=[case])
        h.outcome = lambda tag, c: (INFEASIBLE, None) if c.name == "reg-hard" else (OK, 10.0)
        return case

    def test_identical_failures_reuse_the_previous_revise_without_an_a5_call(self):
        h = self.harness(overrides={"data": {"gate": 0}, "budget": {"same_failure_limit": 3, "repairs": 3}})
        self.blocking(h)
        coordinator.baseline_phase(h.problem, h.ctx)
        reviews = sorted((h.ctx.run_dir / "reviews").glob("C1-*.binding.json"),
                         key=lambda p: int(p.stem.split("-")[1].split(".")[0]))
        bindings = [json.loads(p.read_text()) for p in reviews]
        reused = [b for b in bindings if b.get("reused_from")]
        self.assertTrue(reused)
        self.assertEqual(len(bindings) - len(reused), [o[0] for o in h.order].count("review_first_run"))
        first = reused[0]
        self.assertEqual(first["decision"], "REVISE")
        self.assertEqual(len(first["artifact_sha256"]), 64)
        record = json.loads((h.ctx.run_dir / first["record"]).read_text())
        self.assertEqual(record["reused"]["from"], first["reused_from"])
        n = first["record"].split("-")[-1].split(".")[0]
        feedback = json.loads((h.ctx.run_dir / "a2" / f"feedback-C1-{n}.json").read_text())
        self.assertIn("is reused for", feedback["action"])
        self.assertTrue(any(e["event"] == "review reused" for e in h.state()["history"]))

    def test_different_failures_get_a_new_review(self):
        h = self.harness(overrides={"data": {"gate": 0}, "budget": {"same_failure_limit": 3, "repairs": 3}})
        self.blocking(h)

        def outcome(tag, c):
            if c.name == "reg-hard":
                return (INFEASIBLE, None) if "r" not in tag.split("b", 1)[-1] else (TIMEOUT, None)
            return OK, 10.0

        h.outcome = outcome
        coordinator.baseline_phase(h.problem, h.ctx)
        bindings = [json.loads(p.read_text()) for p in (h.ctx.run_dir / "reviews").glob("C1-*.binding.json")]
        # the first build fails as infeasible, its repairs time out: a new failure, a new A5 review; the repairs
        # after that fail identically and may reuse it
        self.assertGreaterEqual(sum(1 for b in bindings if not b.get("reused_from")), 2)


if __name__ == "__main__":
    unittest.main()
