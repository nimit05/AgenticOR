"""Run with starter/.venv/bin/python -m unittest -v main_track_checks."""

import io
import json
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from frontieror.config import Project
from frontieror.data import Image, Instance, Problem
from frontieror.testing import InstanceResult, Report
from frontieror.tools import Tools

import harness
import release
from harness import ask as request_model
from orienteering import suites, verify_tour
from policy import (
    Rejected,
    digest,
    executable,
    model_source,
    require_environment,
    score,
    verified_results,
)

# Strings for the mocked solver runner. No candidate is imported or run on the host.
SEED = 'def solve(instance, time_limit_s):\n    return {"objective_value": 1}'
CHILD = SEED.replace(": 1", ": 2")
BUDGET = {"seeds": 1, "repairs": 0, "iterations": 0}
ACCOUNT = {
    "team": {"track": "main", "id": "team"},
    "stage": {"id": "test", "status": "active"},
    "round": {
        "status": "open",
        "number": 1,
        "start_date": "2020-01-01T00:00:00Z",
        "end_date": "2099-01-01T00:00:00Z",
    },
    "submissions_left_today": 1,
}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = Project(self.root, [], {})
        self.image = Image(
            "python-3.14", "3.14", "solver", [], "locked", 50, 10240, "checker"
        )
        self.runner = Mock(image=self.image, docker=True)
        self.runner.run.side_effect = self.fake_run
        instance = self.root / "public.json"
        instance.write_text("{}")
        checker = self.root / "checker" / "feasibility_check.py"
        checker.parent.mkdir()
        checker.write_text("# test checker placeholder")
        self.problem = Problem(
            "test123",
            "Demo",
            "maximize",
            "Demo objective",
            "{}",
            "{}",
            "{}",
            [Instance("public", instance, 60)],
            checker,
        )
        self.tools = Tools(self.project, self.problem, self.runner, lambda _: None)
        self.enterContext(
            patch.dict(
                os.environ,
                FRONTIEROR_MODEL="test-model",
                FRONTIEROR_MODEL_URL="http://localhost/model",
                FRONTIEROR_TOKEN="fo_testsecret",
            )
        )
        self.ask = self.enterContext(patch("harness.ask", return_value=SEED))

    def fake_run(self, algorithm, problem, instance, keep):
        value = 2 if (algorithm / "solve.py").read_bytes() == executable(CHILD) else 1
        keep.mkdir(parents=True)
        (keep / "solution.json").write_text(json.dumps({"objective_value": value}))
        return InstanceResult(
            instance.name, "ok", "", 1, 60, value, output_dir=keep, checked=True
        )

    def generate(self, **budget):
        harness.find_algorithm(self.problem, self.tools, BUDGET | budget)
        return self.tools.algorithm_folder / "solve.py"

    def test_repair_evolution_and_provenance(self):
        self.ask.side_effect = ["POWER = 1", SEED, CHILD]
        path = self.generate(repairs=1, iterations=1)
        self.assertEqual(self.ask.call_count, 3)
        self.assertIn(SEED, self.ask.call_args.args[1])
        self.assertEqual(path.read_bytes(), executable(CHILD))
        self.assertEqual(
            release.checked_source(self.project, self.problem, self.image),
            path.read_bytes(),
        )
        for log in self.tools.runs_dir.rglob("*.json"):
            self.assertNotIn("fo_testsecret", log.read_text())
        path.write_text(path.read_text() + "# changed")
        with self.assertRaises(Rejected):
            release.checked_source(self.project, self.problem, self.image)

    def test_preserve_first_seed_when_challenger_regresses(self):
        self.ask.side_effect = [CHILD, SEED]
        self.assertEqual(self.generate(seeds=2).read_bytes(), executable(CHILD))

    def test_training_feedback_and_serialization(self):
        self.problem.instances[0].path.write_text('{"costs":{"(1,2)":987654321}}')
        prompt = harness.task(self.problem)
        self.assertIn('"(1,2)"', prompt)
        self.assertNotIn("987654321", prompt)
        for status, detail in (("crash", "KeyError"), ("infeasible", "empty tour")):
            result = InstanceResult(
                "public",
                status,
                "empty tour",
                0.1,
                60,
                None,
                log="x" * 1000 + "KeyError",
            )
            with self.assertRaises(Rejected) as error:
                verified_results(self.problem, Report([result]), feedback=True)
            self.assertIn(detail, str(error.exception))
            self.assertLess(len(str(error.exception)), 650)
            with self.assertRaises(Rejected) as error:
                verified_results(self.problem, Report([result]))
            self.assertNotIn(detail, str(error.exception))
        with self.assertRaisesRegex(Rejected, "line 1"):
            model_source("def solve(x, t)")

    def test_no_pilot_or_parameter_fallback(self):
        self.ask.return_value = "POWER = 1\nBIAS = 1"
        with self.assertRaises(Rejected):
            self.generate()
        self.assertFalse(self.tools.algorithm_folder.exists())
        self.runner.run.assert_not_called()
        with self.assertRaises(Rejected):
            model_source(Path("solve.py").read_text())

    def test_no_native_execution_or_missing_checks(self):
        self.runner.docker = False
        with self.assertRaises(Rejected):
            self.generate()
        self.runner.docker = True
        for bad in (
            replace(self.problem, checker=None),
            replace(self.problem, instances=[]),
            replace(
                self.problem,
                instances=[replace(self.problem.instances[0], time_limit_s=100)],
            ),
        ):
            with self.assertRaises(Rejected):
                require_environment(bad, self.tools)
        self.project.requirements.append("gurobipy")
        with self.assertRaises(Rejected):
            self.generate()
        self.ask.assert_not_called()

    def test_failure_in_final_replay_preserves_previous_file(self):
        path = self.generate()
        self.ask.return_value = CHILD

        def fail_public(algorithm, problem, instance, keep):
            row = self.fake_run(algorithm, problem, instance, keep)
            return replace(row, status="timeout") if "final" in keep.parts else row

        self.runner.run.side_effect = fail_public
        with self.assertRaises(Rejected):
            self.generate()
        self.assertEqual(path.read_bytes(), executable(SEED))

    def test_report_gate(self):
        (self.root / "solution.json").write_text('{"objective_value":1}')
        good = InstanceResult(
            "public", "ok", "", 0.2, 60, 1, output_dir=self.root, checked=True
        )
        for rows in (
            [],
            [good, good],
            [replace(good, instance="other")],
            [replace(good, checked=False)],
            [replace(good, wall_s=60)],
            [replace(good, objective=123)],
            [replace(good, status="infeasible")],
        ):
            with self.assertRaises(Rejected):
                verified_results(self.problem, Report(rows))

    def test_import_and_structure_guard(self):
        self.assertEqual(model_source("```python\n" + SEED + "\n```"), SEED)
        for line in (
            "import socket",
            "import gurobipy",
            "from pyomo.environ import SolverFactory\nSolverFactory('gurobi')",
            "from os import getenv",
            "open('case')",
            "eval('1')",
            "import subprocess",
            "import requests",
        ):
            with self.assertRaises(Rejected):
                model_source(line + "\n" + SEED)

    def test_changed_checker_and_links(self):
        path = self.generate()
        checker = self.problem.checker
        checker.write_text("updated")
        with self.assertRaises(Rejected):
            release.checked_source(self.project, self.problem, self.image)
        checker.write_text("# test checker placeholder")
        alias = self.root / "extra"
        alias.hardlink_to(path)
        with self.assertRaises(Rejected):
            release.checked_source(self.project, self.problem, self.image)
        path.unlink()
        path.symlink_to(alias)
        with self.assertRaises(Rejected):
            release.checked_source(self.project, self.problem, self.image)

    def test_local_release(self):
        path = self.generate()
        self.enterContext(patch.object(release.api, "me", return_value=ACCOUNT))
        upload = self.enterContext(patch.object(release.api, "submit_main"))
        self.enterContext(
            patch.object(
                release,
                "download_data",
                return_value=[self.problem, replace(self.problem, slug="other")],
            )
        )
        self.enterContext(patch.object(release, "load_image", return_value=self.image))
        self.enterContext(patch.object(release, "Runner", return_value=self.runner))
        with self.assertRaises(Rejected):
            release.prepare(self.project, False)
        release.prepare(self.project, True)
        (archive,) = (self.project.runs_dir / "releases").glob("*/submission.zip")
        manifest = json.loads((archive.parent / "review.json").read_text())
        self.assertEqual(manifest["missing"], ["other"])
        self.assertEqual(manifest["sha256"], digest(archive.read_bytes()))
        with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as z:
            self.assertEqual(z.namelist(), ["test123/solve.py"])
            self.assertEqual(z.read("test123/solve.py"), path.read_bytes())
        upload.assert_not_called()

    def test_quota_and_track(self):
        for change in (
            {"team": {"track": "self_hosted"}},
            {"round": None},
            {"stage": None},
            {"submissions_left_today": 0},
            {"submissions_left_today": None},
            {"round": ACCOUNT["round"] | {"end_date": "2021-01-01T00:00:00Z"}},
        ):
            with self.assertRaises(Rejected):
                release.round_status(ACCOUNT | change)

    def test_model_credentials_are_separate(self):
        with patch("harness.httpx.Client") as client:
            post = client.return_value.__enter__.return_value.post
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": SEED}}]
            }
            with patch.dict(os.environ, FRONTIEROR_MODEL_KEY="model-secret"):
                self.assertEqual(request_model("test-model", "spec"), SEED)
                self.assertNotIn("fo_testsecret", str(post.call_args))
                with self.assertRaises(Rejected):
                    request_model("test-model", "fo_testsecret")
                with self.assertRaises(Rejected):
                    request_model("test-model", "model-secret")
            with (
                patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fo_testsecret"),
                self.assertRaises(Rejected),
            ):
                request_model("test-model", "spec")
            post.assert_called_once()

    def test_blind_failure_stops_search_without_feedback(self):
        self.problem = replace(self.problem, slug="fischetti1998")
        self.tools = Tools(self.project, self.problem, self.runner, lambda _: None)
        seen = []

        def replay(algorithm, problem, instance, keep):
            seen.append(instance.name)
            result = self.fake_run(algorithm, problem, instance, keep)
            if instance.name.startswith("blind"):
                return replace(result, status="infeasible")
            return result

        self.runner.run.side_effect = replay
        self.ask.side_effect = [SEED, CHILD]
        with (
            patch("orienteering.verify_tour"),
            self.assertRaisesRegex(Rejected, "blind"),
        ):
            self.generate(iterations=1)
        self.assertFalse(self.tools.algorithm_folder.exists())
        self.assertEqual(seen.count("blind-60"), 1)
        self.assertEqual(seen.count("blind-500"), 1)
        self.assertNotIn("public", seen)
        self.assertEqual(self.ask.call_count, 2)
        prompt = self.ask.call_args.args[1]
        self.assertIn("train-25", prompt)
        self.assertNotIn("blind-", prompt)
        self.assertNotIn("select-", prompt)

    def test_archive_checks(self):
        for bad in (
            {},
            {"../test": b"x"},
            {"invalid/slug": b"x"},
            {"test": os.urandom(4194304)},
        ):
            with self.assertRaises(Rejected):
                release.build_archive(bad)

    def test_local_ratios(self):
        for v, r, high, low in [
            (0, 0, 1, 1),
            (2, 0, 2, 0),
            (0, 3, 0, 2),
            (-2, 3, 0, 2),
            (-3, -2, 2 / 3, 1.5),
            (5, 2, 2, 0.4),
            (3, 4, 0.75, 4 / 3),
        ]:
            self.assertEqual(score(v, r, "maximize"), high)
            self.assertEqual(score(v, r, "minimize"), low)

    def test_synthetic_cases_and_independent_verifier(self):
        groups = suites(self.root, 123, 60)
        self.assertEqual(
            len(
                {
                    digest(c.path.read_bytes())
                    for cases in groups.values()
                    for c in cases
                }
            ),
            6,
        )
        data = {
            "n": 3,
            "depot": 1,
            "t0": 4,
            "prizes": {"1": 0, "2": 2, "3": 3},
            "travel_times": {"(1,2)": 1, "(2,3)": 1, "(1,3)": 2},
        }
        valid = {
            "tour": [1, 2, 3, 1],
            "visited_nodes": [1, 2, 3],
            "edges": [[1, 2], [2, 3], [1, 3]],
            "objective_value": 5,
        }
        verify_tour(data, valid)
        with self.assertRaisesRegex(Rejected, "closing depot"):
            verify_tour(data, valid | {"visited_nodes": valid["tour"]})
        for change in (
            {"tour": [1, 2, 1]},
            {"visited_nodes": [1, 2]},
            {"edges": []},
            {"objective_value": 10},
        ):
            with self.assertRaises(Rejected):
                verify_tour(data, valid | change)
