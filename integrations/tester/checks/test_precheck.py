"""The pre-submission check with scripted runs. No Docker, generators, network or model calls."""

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from frontieror.data import Instance
from frontieror.testing import InstanceResult

from practice import ROOT, fresh, judge, precheck
from practice.rounds import released
from practice.source import fetch

SLUG = "toy"
CASES = [
    {"name": f"c{i}", "kind": "extreme" if i == 3 else "ordinary", "path": "", "time_limit_s": 60, "witness": 10.0}
    for i in range(4)
]


def rows(*values):
    return {
        c["name"]: {"status": "ok" if v is not None else "crash", "objective": v}
        for c, v in zip(CASES, values, strict=True)
    }


class Comparison(unittest.TestCase):
    def test_direction_and_best_known_reference(self):
        q = precheck.compare(CASES, rows(8, 8, 8, 8), rows(10, 10, 10, 10), "minimize")
        self.assertEqual((q["verdict"], q["new"], q["old"], q["cases_better"]), ("better", 1.0, 0.8, 4))
        q = precheck.compare(CASES, rows(8, 8, 8, 8), rows(10, 10, 10, 10), "maximize")
        self.assertEqual((q["verdict"], q["new"], q["old"], q["cases_worse"]), ("worse", 0.8, 1.0, 4))

    def test_the_generators_answer_counts_when_it_is_best(self):
        q = precheck.compare(CASES, rows(20, 20, 20, 20), rows(20, 20, 20, 20), "minimize")
        self.assertEqual((q["verdict"], q["new"], q["change"]), ("unclear", 0.5, 0))

    def test_mixed_results_are_unclear(self):
        q = precheck.compare(CASES, rows(9, 11, 9, 11), rows(10, 10, 10, 10), "minimize")
        self.assertEqual(q["verdict"], "unclear")

    def test_a_new_failure_on_an_ordinary_case_is_worse_whatever_the_mean(self):
        q = precheck.compare(CASES, rows(None, 1, 1, 1), rows(10, 10, 10, 10), "minimize")
        self.assertGreater(q["change"], 0)
        self.assertEqual((q["verdict"], q["new_failures_only"]), ("worse", ["c0"]))
        q = precheck.compare(CASES, rows(1, 1, 1, None), rows(10, 10, 10, 10), "minimize")
        self.assertEqual(q["new_failures_only"], [])  # an extreme case only counts in the mean

    def test_overall_advice(self):
        def row(verdict=None, changed=True, errors=()):
            return {"changed": changed, "errors": list(errors), "quality": {"verdict": verdict} if verdict else None}

        same = row(changed=False)
        for expected, problems, errors in [
            ("SUBMIT", {"a": row("better"), "b": row("unclear"), "c": same}, []),
            ("DO NOT SUBMIT", {"a": row("better"), "b": row("worse")}, []),
            ("DO NOT SUBMIT", {"a": row("better"), "b": row(errors=["crash"])}, []),
            ("DO NOT SUBMIT", {"a": row("better")}, ["b: no solve.py"]),
            ("NOT FULLY TESTED", {"a": row("better"), "b": row()}, []),
            ("NO CLEAR GAIN", {"a": row("unclear"), "b": same}, []),
            ("NOTHING CHANGED", {"a": same}, []),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(precheck.decide(problems, errors)[0], expected)


class Packages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve()

    def solver(self, root, slug, text="print(1)\n"):
        (root / slug).mkdir(parents=True)
        (root / slug / "solve.py").write_text(text)

    def test_folder_and_archive_give_the_same_solvers(self):
        source = self.path / "submission"
        for slug in ("a", "b", "unreleased"):
            self.solver(source / "algorithms", slug)
        (source / "frontieror.toml").write_text('[environment]\nrequirements = ["numba>=0.67"]\n')
        first = precheck.load(source, self.path / "one", {"a", "b", "c"})
        self.assertEqual(list(first["solvers"]), ["a", "b"])
        self.assertEqual(first["requirements"], ["numba>=0.67"])
        second = precheck.load(self.path / "one/submission.zip", self.path / "two", {"a", "b", "c"})
        self.assertEqual((first["solvers"], first["archive"]), (second["solvers"], second["archive"]))
        self.solver(self.path / "bare", "a")
        self.assertEqual(list(precheck.load(self.path / "bare", self.path / "three", {"a"})["solvers"]), ["a"])

    def test_a_helper_file_changes_the_solver(self):
        source = self.path / "s"
        self.solver(source, "a")
        before = precheck.load(source, self.path / "one", {"a"})["solvers"]
        (source / "a/helper.py").write_text("x = 1\n")
        self.assertNotEqual(before, precheck.load(source, self.path / "two", {"a"})["solvers"])

    def test_scan(self):
        for text, errors, warnings in [
            ("import numpy\nfrom ortools.sat.python import cp_model\n", 0, 0),
            ("import gurobipy as gp\n", 1, 0),
            ("def f(:\n", 1, 0),
            ("import urllib.request\nP = '/Users/me/x'\n", 0, 2),
        ]:
            folder = self.path / f"{len(text)}"
            self.solver(folder, "a", text)
            found = precheck.scan(folder / "a")
            self.assertEqual((len(found[0]), len(found[1])), (errors, warnings), text)

    def test_best_submission_needs_the_same_problems_and_its_files(self):
        for n, score, slugs, files in [(1, 1.0, "ab", 1), (2, 1.2, "ab", 1), (3, 1.5, "ab", 0), (4, 1.9, "abc", 1)]:
            data = {"status": "completed", "score": score, "problems": [{"slug": s} for s in slugs]}
            (self.path / f"submission-{n}-result.json").write_text(json.dumps(data))
            if files:
                folder = self.path / f"submission-{n}"
                manifest = []
                for slug in slugs:
                    self.solver(folder / "algorithms", slug)
                    digest = precheck._digest(folder / "algorithms" / slug)
                    manifest.append(f"{digest}  {slug}/solve.py")
                (self.path / f"submission-{n}-manifest.txt").write_text("\n".join(manifest))
        folder, receipt = precheck.best_submission({"a", "b"}, self.path)
        self.assertEqual((folder.name, receipt["score"]), ("submission-2", 1.2))
        self.assertEqual(precheck.best_submission({"z"}, self.path), (None, None))
        (folder / "algorithms/a/solve.py").write_text("print('other')")
        self.assertEqual(precheck.best_submission({"a", "b"}, self.path)[0].name, "submission-1")


class Checks(unittest.TestCase):
    """The whole command, with the runner and the generators replaced."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve()
        self.calls = []
        self.outcome = lambda who, case, docker, nth: ("ok", 8.0 if who == "new" else 10.0)
        for slug in ("a", "b"):
            for name, text in (("old", "old"), ("new", "new" if slug == "a" else "old")):
                (self.path / name / slug).mkdir(parents=True)
                (self.path / name / slug / "solve.py").write_text(f"print('{text}')\n")
        case = self.path / "case.json"
        case.write_text("{}")
        self.cases = [{**c, "path": str(case)} for c in CASES]
        problems = [
            SimpleNamespace(slug=s, objective="minimize", instances=[Instance("tiny_instance", case, 60)])
            for s in ("a", "b")
        ]
        self.enterContext(patch.object(precheck, "load_problems", return_value=problems))
        self.enterContext(patch.object(precheck, "_emulated", return_value=True))
        self.enterContext(patch.object(precheck, "Runner", side_effect=lambda *a, **k: _Fake(k["docker"])))
        self.enterContext(patch.object(judge, "attempt", side_effect=self.attempt))
        self.draw = self.enterContext(patch.object(fresh, "draw", side_effect=lambda *a, **k: (self.cases, {})))
        self.enterContext(patch("builtins.print"))

    def attempt(self, runner, algorithm, problem, case, keep):
        who = algorithm.parents[1].name
        key = (problem.slug, who, case.name, runner.docker)
        self.calls.append(key)
        status, value = self.outcome(who, case.name, runner.docker, self.calls.count(key))
        return InstanceResult(case.name, status, "why", 5.0, 60, value if status == "ok" else None, checked=True)

    def check(self, **options):
        options = {"name": "t", "against": self.path / "old", "home": self.path / "out", **options}
        return precheck.check(self.path / "new", **options)

    def test_only_the_changed_solver_is_run_and_the_tested_archive_is_kept(self):
        result, text, folder = self.check()
        self.assertEqual(result["verdict"], "SUBMIT")
        self.assertEqual({c[0] for c in self.calls}, {"a"})
        self.assertEqual(sum(c[3] for c in self.calls), 2)  # the published case and the largest fresh one
        self.assertEqual(sum(not c[3] for c in self.calls), 8)
        self.assertAlmostEqual(result["local_change"], 0.1)  # +0.2 on one of two problems
        self.assertIn("same solver", text)
        partial = self.check(name="partial", only=["b"])
        self.assertIn("changed, not tested", partial[1])
        self.assertIn("Direct checks were limited to b", partial[1])
        with zipfile.ZipFile(folder / "new/submission.zip") as z:
            self.assertEqual(z.read("a/solve.py"), (self.path / "new/a/solve.py").read_bytes())
        with self.assertRaisesRegex(ValueError, "exists"):
            self.check()

    def test_partial_checks_require_matching_direct_evidence_for_every_change(self):
        result, _, _ = self.check(only=["b"], cases=4)
        self.assertEqual(result["verdict"], "NOT FULLY TESTED")
        self.assertIsNone(result["local_change"])
        self.check(name="full", cases=4)
        result, text, _ = self.check(name="covered", only=["b"], cases=4)
        self.assertEqual(result["verdict"], "SUBMIT")
        self.assertIn("reused from full", text)
        self.assertFalse(result["problems"]["a"]["tested"])
        self.assertEqual(self.check(name="more", only=["b"], cases=5)[0]["verdict"], "NOT FULLY TESTED")
        (self.path / "old/a/solve.py").write_text("print('new reference')")
        self.assertEqual(self.check(name="stale", only=["b"], cases=4)[0]["verdict"], "NOT FULLY TESTED")
        (self.path / "new/a/solve.py").write_text("def broken(:")
        self.assertEqual(self.check(name="bad", only=["b"], cases=4)[0]["verdict"], "DO NOT SUBMIT")

    def test_a_published_failure_stops_the_problem(self):
        self.outcome = lambda who, case, docker, nth: ("crash", None) if docker else ("ok", 1.0)
        result, text, _ = self.check()
        self.assertEqual(result["verdict"], "DO NOT SUBMIT")
        self.assertEqual(len(self.calls), 1)
        self.assertIn("published case tiny_instance: crash", text)

    def test_a_single_timeout_is_repeated_and_reported(self):
        self.outcome = lambda who, case, docker, nth: (
            ("timeout", None) if docker and case == "tiny_instance" and nth == 1 else ("ok", 8.0)
        )
        result, _, _ = self.check()
        self.assertEqual(result["problems"]["a"]["errors"], [])
        self.assertIn("timeout at first", " ".join(result["problems"]["a"]["warnings"]))

    def test_resume_repeats_nothing_and_refuses_another_package(self):
        broken = {"on": True}

        def outcome(who, case, docker, nth):
            if broken["on"] and case == "c2" and not docker:
                raise KeyboardInterrupt
            return "ok", 8.0 if who == "new" else 10.0

        self.outcome = outcome
        with self.assertRaises(KeyboardInterrupt):
            self.check()
        done = len((self.path / "out/t/runs.jsonl").read_text().splitlines())
        broken["on"] = False
        self.calls.clear()
        result, _, _ = self.check(resume=True)
        self.assertEqual(result["verdict"], "SUBMIT")
        self.assertEqual(done + len(self.calls), 10)
        self.draw.assert_called_once()
        (self.path / "new/a/solve.py").write_text("print('other')\n")
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.check(resume=True)

    def test_missing_solver_and_missing_generator(self):
        self.draw.side_effect = lambda *a, **k: ([], {})
        self.assertEqual(self.check()[0]["verdict"], "NOT FULLY TESTED")
        shutil.rmtree(self.path / "new/b")
        result, _, _ = self.check(name="second")
        self.assertEqual(result["verdict"], "DO NOT SUBMIT")
        self.assertIn("b: no solve.py", result["reasons"][0])


class _Fake:
    def __init__(self, docker):
        self.docker = docker

    def setup(self):
        pass

    setup_checker = setup


class Fresh(unittest.TestCase):
    def test_pick_takes_turns_and_keeps_a_third_extreme(self):
        batches = {
            ("x", "validation"): ["x1", "x2", "x3", "x4"],
            ("y", "validation"): ["y1", "y2", "y3", "y4"],
            ("x", "adversarial_validation"): ["X1", "X2"],
            ("y", "adversarial_validation"): ["Y1", "Y2"],
        }
        self.assertEqual(fresh.pick(batches, 4), ["x4", "y4", "x3", "X2"])
        self.assertEqual(len(fresh.pick(batches, 12)), 12)
        self.assertEqual(len(fresh.pick(batches, 99)), 12)
        self.assertEqual(fresh.pick({}, 4), [])

    def test_every_known_problem_has_its_four_generators(self):
        for slug in json.loads((fresh.PACK / "track-record.json").read_text())["problems"]:
            for side in ("opus", "gpt"):
                for kind in ("validation", "adversarial_validation"):
                    source, knobs = fresh.generators(slug, side, kind)
                    self.assertTrue(source.is_file() and knobs, (slug, side, kind))

    def test_a_new_problem_uses_its_newest_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            self.assertEqual(fresh.generators("new", "gpt", "validation", runs, runs), (None, None))
            path = runs / "new/r1/verify-gpt/a5_private/suites/validation/generator.py"
            path.parent.mkdir(parents=True)
            path.touch()
            self.assertEqual(fresh.generators("new", "gpt", "validation", runs, runs), (path, None))

    def test_benchmark_files_of_released_problems_are_refused(self):
        self.assertTrue({p.name for p in (ROOT / "data/problems").iterdir() if p.is_dir()} <= released())
        with tempfile.TemporaryDirectory() as tmp, patch("practice.source.urlopen") as web:
            with self.assertRaisesRegex(ValueError, "off limits"):
                fetch(Path(tmp), ["tasks/cordeau2006/instance/large_instance_1.json"], closed=released())
            web.assert_not_called()


if __name__ == "__main__":
    unittest.main()
