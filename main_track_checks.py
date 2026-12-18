"""Run with starter/.venv/bin/python -m unittest -v main_track_checks."""

import io
import json
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from random import Random
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

from frontieror.config import Project
from frontieror.data import Image, Instance, Problem
from frontieror.testing import InstanceResult, Report
from frontieror.tools import Tools

import codex_budget as budget
import crew
import harness
import release
from harness import ask as request_model
from orienteering import check_growth, graph_metric, suites, verify_tour
from policy import (
    Rejected,
    digest,
    executable,
    model_source,
    rank,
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


class WeeklyBudgetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(budget, "STATE_DIR", self.root))
        self.meter = self.enterContext(patch.object(budget, "_read_meter"))
        self.clock = self.enterContext(
            patch("codex_budget.time.time", return_value=1000)
        )
        self.url = urlsplit("http://127.0.0.1:8317/v1/chat/completions")
        self.meter.return_value = ("user", 4, 2000)
        budget._snapshot(initialize=True)
        self.meter.reset_mock()

    def test_cutoff_across_calls_restarts_and_older_readings(self):
        self.meter.side_effect = [("user", 13, 1999), ("user", 14, 2001)]
        with budget.guard(self.url):
            pass
        self.meter.side_effect = None
        self.meter.return_value = ("user", 12, 2000)
        self.assertEqual(budget._snapshot(initialize=True), (14, 14, 2000))
        with self.assertRaisesRegex(budget.BudgetStop, "14%"), budget.guard(self.url):
            self.fail("Request passed the cutoff")

    def test_unavailable_account_or_changed_week(self):
        for bad in [
            ("other", 1, 2000),
            ("user", 5, 2400),
            ("user", 120, 2000),
            ("user", None, 2000),
            ("user", 10, 999),
        ]:
            self.meter.return_value = bad
            with self.assertRaises(budget.BudgetStop):
                budget._snapshot()
        self.meter.side_effect = FileNotFoundError()
        with self.assertRaises(budget.BudgetStop):
            budget._snapshot()
        with budget.guard(urlsplit("http://localhost:11434/v1/chat/completions")):
            pass
        self.meter.side_effect = None
        self.clock.return_value = 2001
        self.meter.return_value = ("user", 2, 3000)
        self.assertEqual(budget._snapshot(), (2, 10, 3000))

    def test_proxy_rechecks_even_after_failed_request(self):
        self.meter.side_effect = [
            ("user", 9, 2000),
            ("user", 15, 2000),
            ("user", 15, 2000),
        ]
        with (
            patch.dict(
                os.environ,
                FRONTIEROR_MODEL_URL=self.url.geturl(),
                FRONTIEROR_MODEL_KEY="test-key",
                FRONTIEROR_REASONING="high",
            ),
            patch("harness.httpx.Client") as client,
        ):
            post = client.return_value.__enter__.return_value.post
            post.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                request_model("gpt-6.3-astra", "spec")
            with self.assertRaises(budget.BudgetStop):
                request_model("gpt-6.3-astra", "spec")
            self.assertEqual(post.call_args.kwargs["json"]["reasoning_effort"], "high")
            post.assert_called_once()
            self.assertEqual(self.meter.call_count, 3)


class CrewTests(unittest.TestCase):
    def test_generated_partitions_are_feasible_and_reproducible(self):
        for bases, singletons in ((0, False), (3, True), (4, False)):
            args = (48, 900, bases, singletons)
            data, selected = crew.make_case(Random(17), *args)
            self.assertEqual((data, selected), crew.make_case(Random(17), *args))
            self.assertNotIn("witness", data)
            cols = data["constraint_matrix_A"]["columns"]
            self.assertEqual(len(cols), len(data["cost_vector"]))
            self.assertEqual(any(len(c) == 1 for c in cols), singletons)
            legs = [i for j in selected for i in cols[j]]
            self.assertEqual(sorted(legs), list(range(48)))
            if bases:
                base = data["base_constraints"]
                for i, weights in enumerate(base["D_matrix"]["rows"]):
                    total = sum(weights[j] for j in selected)
                    self.assertLessEqual(base["lower_bounds_d1"][i], total)
                    self.assertLessEqual(total, base["upper_bounds_d2"][i])

    def test_rotation_fields_agree(self):
        data = {"dimensions": {"num_cols": 4}}
        solution = {"selected_rotations": [1, 2], "variable_values": {"1": 1, "2": 1}}
        self.assertEqual(crew.verify_rotations(data, solution), {"rotations": 2})
        for change in (
            {"selected_rotations": [1, 1, 2]},
            {"selected_rotations": [True, 2]},
            {"selected_rotations": [1, 4]},
            {"variable_values": {"1": 1}},
            {"variable_values": {"1": 1, "2": 1, "3": 1}},
            {"variable_values": {"1": 1, "2": 0.5}},
            {"variable_values": {"1": 1, "2": 1, "03": 0}},
        ):
            with self.assertRaises(Rejected):
                crew.verify_rotations(data, solution | change)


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
            instance.name,
            "ok",
            "",
            1,
            instance.time_limit_s,
            value,
            output_dir=keep,
            checked=True,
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

    def test_budget_stop_keeps_verified_seed_and_skips_repairs(self):
        self.ask.side_effect = [SEED, budget.BudgetStop("weekly allowance")]
        self.assertEqual(
            self.generate(seeds=2, repairs=1, iterations=3).read_bytes(),
            executable(SEED),
        )
        self.assertEqual(self.ask.call_count, 2)
        self.assertTrue(list(self.tools.runs_dir.rglob("budget-stop.json")))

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

    def test_round_guidance_is_scoped_to_the_current_problem(self):
        generic = harness.task(self.problem)
        self.assertEqual(generic, harness.task(self.problem, extended=True))
        flow = replace(self.problem, slug="barnhart2000")
        self.assertIn("artificial_arc_cost * demand", harness.task(flow, extended=True))
        for slug, guidance in harness.ROUND_GUIDANCE.items():
            with self.subTest(slug=slug):
                problem = replace(self.problem, slug=slug)
                base = harness.task(problem)
                extended = harness.task(problem, extended=True)
                self.assertNotIn(guidance, base)
                self.assertTrue(extended.startswith(base))
                self.assertIn(guidance, extended)
                self.assertIn("in-process solvers", extended)
                for other, text in harness.ROUND_GUIDANCE.items():
                    if other != slug:
                        self.assertNotIn(text, extended)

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
        with self.assertRaisesRegex(Rejected, "ordinary indexing.*line 1"):
            model_source("sorted(ids, key=row.__getitem__)\n" + SEED)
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
            patch(
                "orienteering.verify_tour",
                return_value={"stops": 4, "available_prize": 10},
            ),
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
        self.assertIn('"stops": 4', prompt)

    def test_crew_runs_all_phases_and_keeps_holdouts_out_of_prompts(self):
        self.problem = replace(self.problem, slug="hoffman1993", objective="minimize")
        self.tools = Tools(self.project, self.problem, self.runner, lambda _: None)
        seen = []

        def replay(algorithm, problem, instance, keep):
            seen.append((instance.name, instance.time_limit_s))
            return self.fake_run(algorithm, problem, instance, keep)

        self.runner.run.side_effect = replay
        self.ask.side_effect = [SEED, CHILD]
        with patch("crew.verify_rotations", return_value={"rotations": 4}):
            path = self.generate(iterations=1)
        self.assertEqual(path.read_bytes(), executable(SEED))
        self.assertEqual(seen.count(("public", 60)), 3)
        self.assertEqual(seen.count(("train-crew-2200", 10)), 2)
        self.assertEqual(seen.count(("select-crew-42000", 15)), 2)
        self.assertEqual(seen.count(("blind-crew-50000", 60)), 1)
        prompt = self.ask.call_args.args[1]
        self.assertIn("train-crew-3200", prompt)
        self.assertNotIn("select-crew", prompt)
        self.assertNotIn("blind-crew", prompt)

    def test_selection_skips_failed_baseline_and_preserves_goal(self):
        self.problem = replace(self.problem, slug="fischetti1998")
        self.tools = Tools(self.project, self.problem, self.runner, lambda _: None)
        splits = {
            name: [replace(self.problem.instances[0], name=name)]
            for name in ("train", "select", "blind")
        }

        def fail_first(algorithm, problem, instance, keep):
            row = self.fake_run(algorithm, problem, instance, keep)
            if instance.name == "select" and row.objective == 1:
                return replace(row, status="timeout")
            return row

        self.runner.run.side_effect = fail_first
        self.ask.side_effect = ["invalid", SEED, CHILD]
        with (
            patch("orienteering.suites", return_value=splits),
            patch(
                "orienteering.verify_tour",
                return_value={"stops": 3, "available_prize": 20},
            ),
        ):
            path = self.generate(seeds=2, repairs=1)
        self.assertEqual(path.read_bytes(), executable(CHILD))
        first, repair, second = (call.args[1] for call in self.ask.call_args_list)
        self.assertIn("BOTH directions", first)
        self.assertIn("forward greedy", first)
        self.assertIn("forward greedy", repair)
        self.assertIn("one route per power", second)
        self.assertNotIn(SEED, second)

    def test_archive_checks(self):
        for bad in (
            {},
            {"../test": b"x"},
            {"invalid/slug": b"x"},
            {"test": os.urandom(4194304)},
        ):
            with self.assertRaises(Rejected):
                release.build_archive(bad)

    def test_full_testing_archive_has_one_unchanged_file_per_problem(self):
        slugs = ("fischetti1998", *harness.ROUND_GUIDANCE)
        self.assertEqual(len(set(slugs)), 8)
        files = {slug: executable(f"# Fixture {slug}\n{SEED}") for slug in slugs}
        payload = release.build_archive(files)
        self.assertEqual(payload, release.build_archive(dict(reversed(files.items()))))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(
                archive.namelist(), [f"{slug}/solve.py" for slug in sorted(slugs)]
            )
            for slug, content in files.items():
                self.assertEqual(archive.read(f"{slug}/solve.py"), content)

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

    def test_prize_ranking_does_not_saturate_at_twice_the_seed(self):
        def rows(prize, seconds=1):
            return {
                "case": {
                    "objective": prize,
                    "seconds": seconds,
                    "limit": 60,
                    "available_prize": 20000,
                }
            }

        seed = rows(200)
        strong = rank(rows(15000, 10), seed, "maximize")
        self.assertGreater(strong, rank(rows(500), seed, "maximize"))
        self.assertGreater(rank(rows(15000), seed, "maximize"), strong)
        self.assertEqual(strong[0], 0.75)
        self.assertEqual(score(15000, 200, "maximize"), 2)

    def test_growth_feedback_only_for_a_profitable_affordable_insertion(self):
        data = {
            "n": 4,
            "depot": 1,
            "t0": 4,
            "prizes": {"1": 0, "2": 10, "3": 5, "4": 20},
            "travel_times": {
                "(1,2)": 1,
                "(1,3)": 2,
                "(2,3)": 1,
                "(1,4)": 1,
                "(2,4)": 2,
                "(3,4)": 1,
            },
        }
        solution = {
            "tour": [1, 2, 3, 1],
            "visited_nodes": [1, 2, 3],
            "edges": [[1, 2], [2, 3], [3, 1]],
            "objective_value": 15,
        }
        # The only profitable insertion splits the closing edge at zero extra cost.
        stats = verify_tour(data, solution)
        self.assertEqual(stats["travel"], data["t0"])
        with self.assertRaisesRegex(Rejected, "two non-depot"):
            check_growth(data, solution, stats)
        data["prizes"]["4"] = 0
        check_growth(data, solution, stats)
        data["prizes"]["4"] = 20
        data["travel_times"]["(1,4)"] = 2
        check_growth(data, solution, stats)

    def test_graph_metric_matches_all_pairs_shortest_paths(self):
        rng = Random(123)
        n = 20
        expected = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                expected[i][j] = expected[j][i] = rng.randint(1, 100)
        for k in range(n):
            for row in expected:
                for j in range(n):
                    row[j] = min(row[j], row[k] + expected[k][j])
        times = graph_metric(Random(123), n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(times[f"({i + 1},{j + 1})"], expected[i][j])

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
