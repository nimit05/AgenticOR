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
import docker_replay
import harness
import incumbents
import release
import routing
import tune_crew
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
    def test_sol_only_extension_is_bounded_and_does_not_roll_over(self):
        self.clock.return_value = budget.DEC22_RESET - 3600
        path = self.root / "codex-weekly.json"
        saved = {
            "account": "user",
            "reset": budget.DEC22_RESET,
            "start": 4,
            "peak": 49,
            "extra_points": 35,
            "overlap": {"base": 22, "peak": 27},
        }
        path.write_text(json.dumps(saved))
        self.meter.return_value = ("user", 27, budget.DEC27_RESET)
        with self.assertRaises(budget.BudgetStop), budget.guard(self.url, budget.SOL):
            self.fail("No extension yet")
        for _ in range(2):
            self.assertEqual(
                budget._snapshot(extra_points=45), (49, 59, budget.DEC22_RESET)
            )
        self.assertEqual(json.loads(path.read_bytes()), saved | {"extra_points": 45})
        with self.assertRaises(budget.BudgetStop), budget.guard(self.url):
            self.fail("Astra cannot spend the Sol extension")
        with self.assertRaises(budget.BudgetStop):
            budget._snapshot(extra_points=55)
        with budget.guard(self.url, budget.SOL):
            self.meter.return_value = ("user", 37, budget.DEC27_RESET)
        with (
            self.assertRaisesRegex(budget.BudgetStop, "59%"),
            budget.guard(self.url, budget.SOL),
        ):
            self.fail("Sol exceeded the limit")
        self.clock.return_value = budget.DEC22_RESET + 1
        with self.assertRaises(budget.BudgetStop), budget.guard(self.url, budget.SOL):
            self.fail("Sol extension carried over")
        self.assertEqual(budget._snapshot(), (37, 10, budget.DEC27_RESET))

    def test_december_ten_more_points_preserve_overshoot_and_expire(self):
        self.clock.return_value = budget.DEC22_RESET - 3600
        path = self.root / "codex-weekly.json"
        saved = {
            "account": "user",
            "reset": budget.DEC22_RESET,
            "start": 4,
            "peak": 40,
            "extra_points": 25,
            "overlap": {"base": 22, "peak": 18},
        }
        path.write_text(json.dumps(saved))
        self.meter.return_value = ("user", 17, budget.DEC27_RESET)
        self.assertEqual(budget._snapshot(), (40, 39, budget.DEC22_RESET))
        for _ in range(2):
            self.assertEqual(
                budget._snapshot(extra_points=35), (40, 49, budget.DEC22_RESET)
            )
        self.assertEqual(json.loads(path.read_bytes()), saved | {"extra_points": 35})
        with self.assertRaises(budget.BudgetStop):
            budget._snapshot(extra_points=45)
        self.meter.return_value = ("user", 27, budget.DEC27_RESET)
        with self.assertRaisesRegex(budget.BudgetStop, "49%"), budget.guard(self.url):
            self.fail("Request passed the extended cutoff")
        self.clock.return_value = budget.DEC22_RESET + 1
        self.assertEqual(budget._snapshot(), (27, 10, budget.DEC27_RESET))
        self.assertEqual(json.loads(path.read_bytes())["extra_points"], 0)

    def test_december_fifteen_point_increase_expires_without_transferring(self):
        self.clock.return_value = budget.DEC22_RESET - 3600
        path = self.root / "codex-weekly.json"
        saved = {
            "account": "user",
            "reset": budget.DEC22_RESET,
            "start": 4,
            "peak": 24,
            "extra_points": 10,
            "overlap": {"base": 22, "peak": 2},
        }
        path.write_text(json.dumps(saved))
        self.meter.return_value = ("user", 2, budget.DEC27_RESET)
        for _ in range(2):
            self.assertEqual(
                budget._snapshot(extra_points=25), (24, 39, budget.DEC22_RESET)
            )
        with self.assertRaises(budget.BudgetStop):
            budget._snapshot(extra_points=30)
        self.meter.return_value = ("user", 17, budget.DEC27_RESET)
        with self.assertRaises(budget.BudgetStop), budget.guard(self.url):
            self.fail()
        self.clock.return_value = budget.DEC22_RESET + 1
        self.assertEqual(budget._snapshot(), (17, 10, budget.DEC27_RESET))
        self.assertEqual(json.loads(path.read_bytes())["extra_points"], 0)

    def test_early_december_change_charges_both_windows(self):
        self.clock.return_value = budget.DEC22_RESET - 1000
        path = self.root / "codex-weekly.json"
        saved = {
            "account": "user",
            "reset": budget.DEC22_RESET,
            "start": 4,
            "peak": 22,
            "extra_points": 10,
        }
        path.write_text(json.dumps(saved))
        self.meter.return_value = ("user", 1, budget.DEC27_RESET)
        self.assertEqual(budget._snapshot(), (23, 24, budget.DEC22_RESET))
        with self.assertRaises(budget.BudgetStop):
            budget._snapshot(extra_points=15)
        self.meter.return_value = ("user", 2, budget.DEC27_RESET + 1)
        self.assertEqual(budget._snapshot(), (24, 24, budget.DEC22_RESET))
        self.assertEqual(
            budget._snapshot(extra_points=15), (24, 29, budget.DEC22_RESET)
        )
        self.meter.return_value = ("user", 7, budget.DEC27_RESET)
        with self.assertRaises(budget.BudgetStop), budget.guard(self.url):
            self.fail()
        self.meter.return_value = ("user", 1, budget.DEC22_RESET)
        with self.assertRaises(budget.BudgetStop):
            budget._snapshot()
        self.meter.return_value = ("user", 1, budget.DEC27_RESET)
        self.assertEqual(budget._snapshot(), (29, 29, budget.DEC22_RESET))
        self.clock.return_value = budget.DEC22_RESET + 1
        self.assertEqual(budget._snapshot(), (7, 10, budget.DEC27_RESET))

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

    def test_extra_points_apply_once_and_expire_without_moving_the_meter(self):
        self.meter.return_value = ("user", 15, 2003)
        for _ in range(2):
            self.assertEqual(budget._snapshot(extra_points=10), (15, 24, 2000))
        self.meter.return_value = ("user", 12, 2000)
        self.assertEqual(budget._snapshot(), (15, 24, 2000))
        self.meter.return_value = ("user", 24, 2000)
        with self.assertRaisesRegex(budget.BudgetStop, "24%"), budget.guard(self.url):
            self.fail("Request passed the new cutoff")
        self.clock.return_value = 2001
        self.meter.return_value = ("user", 3, 3000)
        self.assertEqual(budget._snapshot(), (3, 10, 3000))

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

    def test_failed_request_and_meter_outage_abort_together(self):
        self.meter.side_effect = [("user", 9, 2000), FileNotFoundError()]
        with (
            self.assertRaisesRegex(RuntimeError, "both failed") as error,
            budget.guard(self.url),
        ):
            raise Rejected("Credential found in model content")
        self.assertNotIsInstance(error.exception, budget.BudgetStop)
        self.assertEqual(self.meter.call_count, 2)


class CrewTests(unittest.TestCase):
    def test_paired_groups_need_the_link_and_have_a_feasible_schedule(self):
        data, selected = crew.paired_groups(5)
        cols = data["constraint_matrix_A"]["columns"]
        links = [j for j, (a, b) in enumerate(cols) if a < 5 <= b]
        self.assertEqual(len(links), 1)
        self.assertIn(links[0], selected)
        self.assertEqual(sorted(i for j in selected for i in cols[j]), list(range(10)))
        with self.assertRaises(ValueError):
            crew.paired_groups(6)

    def test_relabelled_pairs_preserve_the_required_rotation(self):
        data, selected = crew.paired_groups(9, rng=Random(93))
        self.assertEqual((data, selected), crew.paired_groups(9, rng=Random(93)))
        self.assertNotEqual(data, crew.paired_groups(9, rng=Random(94))[0])
        cols = data["constraint_matrix_A"]["columns"]
        self.assertIn(data["cost_vector"].index(120), selected)
        self.assertEqual(sorted(i for j in selected for i in cols[j]), list(range(18)))
        self.assertTrue(all(i < j for i, j in cols))

    def test_crew_regressions_retain_known_crash_inputs(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cases = crew.regression_cases(folder, 60)
        self.assertEqual(len({c.name for c in cases}), 7)
        self.assertTrue(all(c.time_limit_s == 60 for c in cases))
        hashes = {c.name: digest(c.path.read_bytes()) for c in cases}
        self.assertEqual(
            hashes["stress-paired-groups"],
            "9c7be6112eda9fafe4332ff232808a916116c79cb91a512fff57f9fc628e9632",
        )
        self.assertEqual(
            hashes["stress-linked-triples"],
            "46c26290362a5f3aee050d6cef04a38e58a05a93d34cd32b6ac7aeff5398aa6f",
        )
        self.assertEqual(
            hashes["stress-four-leg-link"],
            "4b1140e50539263e0f9af858ce35cef40f5db97e21e154a27ab0ccec5841fe13",
        )
        for make, legs, cost in (
            (crew.linked_triples, 120, 900),
            (crew.four_leg_link, 334, 5145),
        ):
            data, chosen = make()
            cols = data["constraint_matrix_A"]["columns"]
            covered = sorted(i for j in chosen for i in cols[j])
            self.assertEqual(covered, list(range(legs)))
            self.assertEqual(sum(data["cost_vector"][j] for j in chosen), cost)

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


class DockerReplayTests(unittest.TestCase):
    def test_archive_requires_complete_coverage_and_identical_bytes(self):
        problems = [Mock(slug="first"), Mock(slug="second")]
        raw = {"first": executable(SEED), "second": executable(CHILD)}
        archive = release.build_archive(raw)
        self.assertEqual(docker_replay.archive_sources(archive, problems), raw)
        with self.assertRaises(Rejected):
            docker_replay.archive_sources(archive, problems[:1])
        with self.assertRaises(Rejected):
            docker_replay.archive_sources(archive, problems + [Mock(slug="third")])

    def test_rejects_incorrect_limits_architecture_and_packages(self):
        expected = {
            "machine": "x86_64",
            "cpus": 2,
            "memory": 4 * 1024**3,
            "swap": 0,
            "pids": 256,
            "nofile": 1024,
            "interfaces": ["lo"],
            "read_only": True,
            "tmp_bytes": 64 * 1024**2,
            "python": "3.14.7",
            "uid": 501,
            "packages": {"numpy": "2.5.3"},
        }
        lock = "# pinned\nnumpy==2.5.3\n"
        docker_replay.check_probe(expected, "3.14", lock)
        for key, value in {
            "machine": "arm64",
            "cpus": 3,
            "memory": 2 * 1024**3,
            "swap": 1,
            "pids": 512,
            "nofile": 2048,
            "interfaces": ["lo", "eth0"],
            "read_only": False,
            "tmp_bytes": 0,
            "python": "3.12.14",
            "uid": 0,
            "packages": {"numpy": "1.0"},
        }.items():
            with self.subTest(key=key), self.assertRaises(Rejected):
                docker_replay.check_probe(expected | {key: value}, "3.14", lock)

    def test_portal_failure_applies_only_to_matching_file(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "review.json").write_text(
            json.dumps({"problems": {"demo": {"file_sha256": digest(b"old")}}})
        )
        (root / "submission.json").write_text('{"id":"run-1"}')
        (root / "submission-result.json").write_text(
            json.dumps(
                {
                    "id": "run-1",
                    "status": "completed",
                    "problems": [
                        {
                            "slug": "demo",
                            "instances": [
                                {"name": "large", "error": "Exited with code 1"}
                            ],
                        }
                    ],
                }
            )
        )
        self.assertEqual(docker_replay.previous_failures(root, {"demo": b"new"}), [])
        self.assertEqual(
            docker_replay.previous_failures(root, {"demo": b"old"}),
            ["demo/large failed in run-1: Exited with code 1"],
        )


class SelectionTests(unittest.TestCase):
    def test_overrides_are_scoped_and_preserve_unspecified_settings(self):
        defaults = {"seeds": 2, "repairs": 1, "iterations": 3, "shortlist": 3}
        crew_budget = {"seeds": 4, "iterations": 1, "shortlist": 2}
        configured = defaults | {"overrides": {"hoffman1993": crew_budget}}
        self.assertEqual(
            harness.search_settings("hoffman1993", configured), defaults | crew_budget
        )
        self.assertEqual(harness.search_settings("fischetti1998", configured), defaults)
        for invalid in (True, {"seeds": True}, {"iterations": -1}, {"short": 1}):
            with self.assertRaises(Rejected):
                harness.search_settings(
                    "hoffman1993", defaults | {"overrides": {"hoffman1993": invalid}}
                )

    def setUp(self):
        values = {"base": 10, "low": 9, "high": 13, "middle": 11, "next": 12}
        self.population = dict.fromkeys(values)
        self.training = {
            key: {"case": {"objective": value, "seconds": 1, "limit": 60}}
            for key, value in values.items()
        }

    def test_shortlist_keeps_baseline_and_training_leaders(self):
        args = self.population, self.training, "maximize"
        expected = ["base", "high", "next", "middle", "low"]
        self.assertEqual(harness.shortlist(*args), expected[:4])
        # The baseline ranks fourth and must not be counted twice or replaced.
        for size, count in ((1, 2), (2, 3), (3, 4), (4, 4), (5, 5), (20, 5)):
            with self.subTest(size=size):
                self.assertEqual(harness.shortlist(*args, size), expected[:count])
        self.assertEqual(
            harness.shortlist(self.population, self.training, "minimize", 2),
            ["base", "low"],
        )

    def test_shortlist_rejects_empty_or_incomplete_training_and_bad_sizes(self):
        for size in (0, -1, 1.5, True, "3", None):
            with self.subTest(size=size), self.assertRaises(Rejected):
                harness.shortlist(self.population, self.training, "minimize", size)
        with self.assertRaisesRegex(Rejected, "No feasible"):
            harness.shortlist({}, {}, "minimize")
        with self.assertRaisesRegex(Rejected, "Missing training"):
            harness.shortlist(self.population, {}, "minimize")

    def test_selection_uses_only_survivors_and_breaks_ties_by_runtime(self):
        slow = self.training["low"]
        fast = {"case": slow["case"] | {"seconds": 0.5}}
        passed = {"slow": slow, "fast": fast, "high": self.training["high"]}
        self.assertEqual(harness.selection_winner(passed, "minimize"), "fast")
        self.assertEqual(harness.selection_winner(passed, "maximize"), "high")
        with self.assertRaisesRegex(Rejected, "No shortlisted candidate"):
            harness.selection_winner({}, "minimize")
        with self.assertRaisesRegex(Rejected, "Inconsistent evaluation"):
            harness.selection_winner(passed | {"partial": {}}, "minimize")


class CrewTuningTests(unittest.TestCase):
    def setUp(self):
        def cost(value):
            return {"case": {"objective": value, "seconds": 1, "limit": 10}}

        self.block = {
            "id": 0,
            "selection": {
                "base": {"rows": cost(10), "seconds": 2},
                "child": {"rows": cost(8), "seconds": 3},
                "seed": {"rows": cost(9), "seconds": 4},
            },
            "validation": {
                "base": {"bounded": 12, "single": 12},
                "child": {"bounded": 15, "single": 15},
                "seed": {"bounded": 6, "single": 24},
            },
        }
        self.data = {
            "current": [1, 2],
            "slots": 2,
            "training": {"base": cost(10), "child": cost(11), "seed": cost(9)},
            "paths": {
                str(n): {
                    "complete": True,
                    "seeds": n,
                    "iterations": 2 - n,
                    "accepted": ["base", label],
                    "calls": 2,
                }
                for n, label in [(1, "child"), (2, "seed")]
            },
            "blocks": [self.block],
        }

    def test_ranks_on_separate_cases_and_charges_unique_shortlist(self):
        grid = tune_crew.sweep(self.data)
        self.assertEqual(grid["choice"], (1, 1))
        self.assertEqual(len(grid["grid"]), 4)
        cheap, default, wide, _ = grid["grid"]
        self.assertEqual(cheap["winners"], ["base"])
        self.assertEqual(cheap["selection_seconds"], 2)
        self.assertEqual(default["winners"], ["child"])
        self.assertEqual(default["selection_seconds"], 5)
        self.assertAlmostEqual(cheap["comparison"]["cost_change_pct"], -20)
        self.assertEqual(wide["candidates"], ["base", "seed"])
        self.assertAlmostEqual(wide["cost"], 12)

    def test_no_winner_and_failed_validation_are_not_missing_data(self):
        self.block["selection"]["base"]["rows"] = None
        self.block["validation"]["seed"] = None
        grid = tune_crew.sweep(self.data)
        self.assertEqual(grid["choice"], (1, 2))
        self.assertEqual([r["failures"] for r in grid["grid"]], [1, 0, 1, 1])
        self.block["validation"]["child"] = None
        self.assertIsNone(tune_crew.sweep(self.data)["choice"])
        del self.block["validation"]["seed"]
        with self.assertRaises(KeyError):
            tune_crew.sweep(self.data)

    def test_confirmation_requires_new_blocks_and_unchanged_pool(self):
        grid = tune_crew.sweep(self.data)
        with self.assertRaisesRegex(ValueError, "reused"):
            tune_crew.confirm(self.data, grid)
        self.data["blocks"] = [self.block | {"id": i} for i in range(1, 9)]
        row = tune_crew.confirm(self.data, grid)["comparison"]
        self.assertEqual(row["wins"], 8)
        self.assertEqual(row["p_lower"], 1 / 256)
        self.assertEqual(tune_crew.sign_test(7, 1), 9 / 256)
        self.assertIsNone(tune_crew.sign_test(0, 0))
        self.data["paths"]["1"]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "pool"):
            tune_crew.confirm(self.data, grid)

    def test_rejects_unbalanced_budgets_or_partial_search(self):
        self.data["paths"]["1"]["iterations"] = 2
        with self.assertRaisesRegex(ValueError, "budget"):
            tune_crew.sweep(self.data)
        self.data["paths"]["1"].update(iterations=1, complete=False)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            tune_crew.sweep(self.data)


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
                FRONTIEROR_MODEL_URL="http://127.0.0.1:8317/v1/chat/completions",
                FRONTIEROR_TOKEN="fo_testsecret",
            )
        )
        self.enterContext(patch("harness.guard"))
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
        harness.find_algorithm(
            self.problem, self.tools, BUDGET | {"controller": "legacy"} | budget
        )
        return self.tools.algorithm_folder / "solve.py"

    def test_incumbent_wins_regression_and_tie_without_changing_receipt(self):
        self.ask.return_value = CHILD
        path = self.generate()
        receipt = self.tools.runs_dir / "verified.json"
        original = receipt.read_bytes()
        self.ask.return_value = SEED
        self.generate()
        self.assertEqual(path.read_bytes(), executable(CHILD))
        self.assertEqual(receipt.read_bytes(), original)
        self.ask.return_value = CHILD
        self.generate()
        self.assertEqual(receipt.read_bytes(), original)
        self.assertEqual(
            release.checked_source(self.project, self.problem, self.image),
            executable(CHILD),
        )

    def test_better_challenger_replaces_verified_incumbent(self):
        path = self.generate()
        self.ask.return_value = CHILD
        self.generate()
        self.assertEqual(path.read_bytes(), executable(CHILD))
        self.assertEqual(
            release.checked_source(self.project, self.problem, self.image),
            executable(CHILD),
        )
        (log,) = self.tools.runs_dir.rglob("comparison.json")
        self.assertEqual(
            json.loads(log.read_bytes())["winner"], digest(executable(CHILD))
        )

    def test_mismatched_incumbent_stops_before_model(self):
        path = self.generate()
        path.write_bytes(executable(CHILD))
        with self.assertRaises(Rejected):
            self.generate()
        self.assertEqual(self.ask.call_count, 1)

    def test_comparison_rejects_drift_or_incomplete_and_retains_on_split(self):
        def rows(value):
            return {
                "public": {
                    "input_sha256": digest(b"{}"),
                    "objective": value,
                    "limit": 60,
                    "seconds": 1,
                    "checked": True,
                    "status": "ok",
                    "error": None,
                }
            }

        first = [rows(10), rows(10)]

        def compare(other):
            return incumbents.choose(
                {"old": first, "new": other}, self.problem.instances, "minimize"
            )[0]

        self.assertEqual(compare([rows(6), rows(11)]), "old")
        self.assertEqual(compare([rows(9), rows(10)]), "new")
        self.assertEqual(compare([rows(10), rows(10)]), "old")
        with self.assertRaises(Rejected):
            compare([rows(6)])
        for key, value in (
            ("status", "crash"),
            ("error", "failed"),
            ("checked", False),
            ("limit", 10),
            ("seconds", 60),
            ("input_sha256", "changed"),
            ("objective", None),
        ):
            bad = rows(8)
            bad["public"][key] = value
            with self.subTest(field=key), self.assertRaises(Rejected):
                compare([rows(7), bad])

    def test_restore_requires_matching_replay_zip_and_response(self):
        source = executable(SEED)
        root = self.project.runs_dir
        root.mkdir()
        record = root / "response.json"
        record.write_text(
            json.dumps(
                {
                    "model": "gpt-6.3-astra",
                    "prompt": "test",
                    "reply": SEED,
                    "source_sha256": digest(SEED.encode()),
                }
            )
        )
        archive = root / "test.zip"
        archive.write_bytes(release.build_archive({self.problem.slug: source}))
        report = root / "report.json"
        row = {
            "sha256": digest(source),
            "context": harness.context_hash(self.problem, self.image),
            "public": {
                "public": {
                    "input_sha256": digest(b"{}"),
                    "objective": 1,
                    "seconds": 1,
                    "limit": 60,
                    "status": "ok",
                    "checked": True,
                    "error": None,
                }
            },
        }

        def restore():
            return incumbents.restore(
                self.project, self.problem, self.image, record, archive, report
            )

        for passed in (False, True):
            report.write_text(
                json.dumps(
                    {
                        "archive_sha256": digest(archive.read_bytes()),
                        "passed": passed,
                        "previous_failures": [],
                        "problems": {self.problem.slug: row},
                    }
                )
            )
            if not passed:
                with self.assertRaises(Rejected):
                    restore()
        self.assertEqual(restore(), source)
        with self.assertRaises(Rejected):
            restore()

    def routing_fixture(self):
        self.problem = replace(self.problem, slug="nagy2015", objective="minimize")
        self.tools = Tools(self.project, self.problem, self.runner, lambda _: None)
        self.problem.instances[0].path.write_text(
            json.dumps(
                {
                    "num_customers": 199,
                    "vehicle_capacity": 200,
                    "customers": [{"id": i} for i in range(1, 200)],
                    "distance_matrix": [
                        [abs(i - j) for j in range(200)] for i in range(200)
                    ],
                }
            )
        )

    def test_routing_cases_allow_both_orders_by_capacity(self):
        self.routing_fixture()
        cases = docker_replay.regression_cases(self.root, self.problem)
        snapshots = [case.path.read_bytes() for case in cases]
        self.assertEqual([case.time_limit_s for case in cases], [10] * 6)
        for payload, count in zip(snapshots, (40, 75, 100, 150, 199, 24), strict=True):
            data = json.loads(payload)
            self.assertEqual(len(data["customers"]), count)
            self.assertEqual(len(data["distance_matrix"]), count + 1)
            self.assertTrue(all(len(r) == count + 1 for r in data["distance_matrix"]))
            for customer in data["customers"]:
                self.assertLessEqual(
                    customer["delivery_demand"] + customer["pickup_demand"],
                    data["vehicle_capacity"],
                )
        repeat = routing.paired_demand_cases(self.root, self.problem)
        self.assertEqual(snapshots, [case.path.read_bytes() for case in repeat])
        with (
            patch.object(routing, "paired_demand_cases", return_value=cases[:-1]),
            self.assertRaises(Rejected),
        ):
            docker_replay.regression_cases(self.root, self.problem)

    def test_forbidden_arc_uses_repair_before_public_cases(self):
        self.routing_fixture()
        seen = []

        def run(algorithm, problem, instance, keep):
            seen.append(instance.name)
            r = self.fake_run(algorithm, problem, instance, keep)
            if len(seen) == 1:
                return replace(
                    r, status="infeasible", message="Constraint 15: reverse arc"
                )
            return r

        self.runner.run.side_effect = run
        self.ask.side_effect = [SEED, CHILD]
        path = self.generate(repairs=1)
        self.assertEqual(path.read_bytes(), executable(CHILD))
        self.assertEqual(seen, ["paired-visit-40-0"] * 2 + ["public"] * 2)
        self.assertIn("Constraint 15: reverse arc", self.ask.call_args.args[1])
        self.assertIn("n+i -> i", harness.task(self.problem, extended=True))
        self.assertNotIn("paired-visit-75-1", self.ask.call_args.args[1])

    def test_routing_regression_prevents_packaging_after_public_pass(self):
        self.routing_fixture()
        self.generate()
        self.runner.reset_mock()

        def run(algorithm, problem, instance, keep):
            r = self.fake_run(algorithm, problem, instance, keep)
            if instance.name == "paired-visit-199-4":
                return replace(r, status="infeasible", message="Constraint 15")
            return r

        self.runner.run.side_effect = run
        with (
            patch.object(release.api, "me", return_value=ACCOUNT),
            patch.object(release, "download_data", return_value=[self.problem]),
            patch.object(release, "load_image", return_value=self.image),
            patch.object(release, "docker_runner", return_value=(self.runner, {})),
            self.assertRaisesRegex(Rejected, "paired-visit-199-4.*infeasible"),
        ):
            release.prepare(self.project, False)
        self.assertEqual(self.runner.run.call_count, 7)
        self.assertFalse(list(self.project.runs_dir.rglob("submission.zip")))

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

    def test_recovery_spends_existing_slots_then_evolves_from_the_first_success(self):
        self.ask.side_effect = ["invalid", "invalid", SEED, CHILD]
        with patch("harness.parent_for", wraps=harness.parent_for) as choose:
            path = self.generate(seeds=1, repairs=0, iterations=3)
        self.assertEqual(path.read_bytes(), executable(CHILD))
        self.assertEqual(self.ask.call_count, 4)
        self.assertEqual(choose.call_count, 1)
        self.assertEqual(choose.call_args.args[1:], (1, 0))
        (job,) = (self.tools.runs_dir / "generation").iterdir()
        events = [json.loads((job / f"attempt-{i}.json").read_text()) for i in range(4)]
        self.assertEqual(
            [e["phase"] for e in events], ["seed", "recovery", "recovery", "evolve"]
        )
        self.assertEqual(events[3]["parent"], events[2]["source_sha256"])
        self.assertEqual(
            release.checked_source(self.project, self.problem, self.image),
            path.read_bytes(),
        )

    def test_repeated_failed_source_is_tested_once_within_the_call_limit(self):
        self.runner.run.return_value = InstanceResult(
            "public", "crash", "bad candidate", 1, 60, None
        )
        self.runner.run.side_effect = None
        with self.assertRaisesRegex(Rejected, "No feasible"):
            self.generate(seeds=1, repairs=1, iterations=4)
        self.assertEqual(self.ask.call_count, 10)
        self.assertEqual(self.runner.run.call_count, 1)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_public_shortlist_falls_back_when_leader_fails_the_repeat(self):
        self.ask.side_effect = [SEED, CHILD]

        def unstable(algorithm, problem, instance, keep):
            row = self.fake_run(algorithm, problem, instance, keep)
            repeat = any(part.startswith("public_repeat-") for part in keep.parts)
            return (
                replace(row, status="timeout") if repeat and row.objective == 2 else row
            )

        self.runner.run.side_effect = unstable
        path = self.generate(seeds=2, shortlist=1)
        self.assertEqual(path.read_bytes(), executable(SEED))
        self.assertEqual(self.runner.run.call_count, 5)
        (job,) = (self.tools.runs_dir / "generation").iterdir()
        summary = json.loads((job / "shortlist.json").read_text())
        self.assertEqual(summary["mode"], "public_repeat")
        self.assertEqual(len(summary["candidates"]), 2)
        self.assertFalse((job / "blind.json").exists())
        self.assertTrue((job / "selection-rejections.json").exists())
        self.assertEqual(self.ask.call_count, 2)

    def test_public_repeat_compares_means_before_ratios(self):
        def rows(value):
            return {"public": {"objective": value, "seconds": 1, "limit": 60}}

        stable = rows(100)
        swing = harness.public_average(rows(90), rows(110))
        self.assertEqual(swing, stable)
        for direction in ("minimize", "maximize"):
            self.assertEqual(
                harness.selection_winner({"stable": stable, "swing": swing}, direction),
                "stable",
            )
        with self.assertRaises(Rejected):
            harness.public_average(stable, {})

    def test_public_repeat_uses_each_shortlisted_source_once_and_fails_closed(self):
        designs = [f"# variant {i}\n{SEED}" for i in range(5)]
        self.ask.side_effect = designs
        repeated = []

        def broken_repeat(algorithm, problem, instance, keep):
            row = self.fake_run(algorithm, problem, instance, keep)
            if any(part.startswith("public_repeat-") for part in keep.parts):
                repeated.append((algorithm / "solve.py").read_bytes())
                if len(repeated) == 2:
                    return replace(row, status="checker_error")
            return row

        self.runner.run.side_effect = broken_repeat
        with self.assertRaisesRegex(Rejected, "Missing reliable check"):
            self.generate(seeds=5, shortlist=3)
        self.assertEqual(repeated, list(map(executable, designs[:2])))
        self.assertEqual(self.ask.call_count, 5)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_sole_public_finalist_still_gets_a_fresh_final_replay(self):
        self.generate()
        self.assertEqual(self.runner.run.call_count, 2)
        self.assertIn("final", self.runner.run.call_args.args[-1].parts)
        (job,) = (self.tools.runs_dir / "generation").iterdir()
        self.assertEqual(
            json.loads((job / "shortlist.json").read_text())["mode"], "single_finalist"
        )
        self.assertFalse((job / "blind.json").exists())

    def test_invalid_search_settings_stop_before_generation(self):
        for invalid in (
            {"shortlist": 0},
            {"shortlist": -1},
            {"shortlist": True},
            {"shortlist": 2.0},
            {"shortlist": "2"},
            {"shortlist": None},
            {"unexpected": 1},
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(Rejected, "Invalid search budget"),
            ):
                self.generate(**invalid)
        self.runner.setup.assert_not_called()
        self.ask.assert_not_called()

    def test_shortlist_setting_controls_selection_and_defaults_to_three(self):
        self.problem = replace(self.problem, slug="fischetti1998")
        self.tools = Tools(self.project, self.problem, self.runner, lambda _: None)
        splits = {
            name: [replace(self.problem.instances[0], name=name)]
            for name in ("train", "select", "blind")
        }
        with (
            patch("orienteering.suites", return_value=splits),
            patch(
                "orienteering.verify_tour",
                return_value={"stops": 3, "available_prize": 20},
            ),
        ):
            for settings, expected in (({}, 3), ({"shortlist": 1}, 1)):
                with self.subTest(settings=settings):
                    self.runner.run.reset_mock()
                    self.ask.side_effect = [CHILD, SEED, "# another seed\n" + SEED]
                    path = self.generate(seeds=3, **settings)
                    seen = [
                        call.args[2].name for call in self.runner.run.call_args_list
                    ]
                    self.assertEqual(seen.count("train"), 3)
                    self.assertEqual(seen.count("select"), expected)
                    self.assertEqual(seen.count("blind"), 1)
                    self.assertEqual(path.read_bytes(), executable(CHILD))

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
                self.assertIn("cannot load both highspy and OR-Tools", base)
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
        with self.assertRaisesRegex(Rejected, "'requests' at line 1"):
            model_source("requests = []\n" + SEED)
        with self.assertRaisesRegex(Rejected, "'__slots__' at line 2"):
            model_source("class Step:\n    __slots__ = ()\n" + SEED)
        field = "data = {'requests': []}\n" + SEED
        self.assertEqual(model_source(field), field)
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

    def test_conflicting_native_imports_rejected_even_in_unused_branches(self):
        for imports in (
            "from ortools.graph.python import min_cost_flow\nimport highspy as hs",
            "import highspy, ortools",
            "from highspy import Highs\nif False:\n    import ortools.sat.python.cp_model",
        ):
            with (
                self.subTest(imports=imports),
                self.assertRaisesRegex(Rejected, "OR-Tools and highspy conflict"),
            ):
                model_source(imports + "\n" + SEED)
        for package in ("highspy", "ortools"):
            code = f"from scipy.optimize import milp\nimport {package}\n" + SEED
            self.assertEqual(model_source(code), code)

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
        self.enterContext(
            patch.object(release, "docker_runner", return_value=(self.runner, {}))
        )
        with self.assertRaises(Rejected):
            release.prepare(self.project, False)
        release.prepare(self.project, True)
        (archive,) = (self.project.runs_dir / "releases").glob("*/submission.zip")
        manifest = json.loads((archive.parent / "review.json").read_text())
        self.assertEqual(manifest["missing"], ["other"])
        self.assertEqual(manifest["sha256"], digest(archive.read_bytes()))
        self.assertEqual(release.replay_responses(archive.parent), archive.read_bytes())
        bundle = archive.parent / "responses.json"
        bundle.write_bytes(bundle.read_bytes() + b" ")
        with self.assertRaises(Rejected):
            release.replay_responses(archive.parent)
        with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as z:
            self.assertEqual(z.namelist(), ["test123/solve.py"])
            self.assertEqual(z.read("test123/solve.py"), path.read_bytes())
        upload.assert_not_called()

    def test_release_audit_binds_solver_input_and_checker_to_exact_archive(self):
        path = self.generate()
        slug = self.problem.slug
        (case,) = self.problem.instances
        replay = self.root / "replay"
        self.enterContext(patch.object(release.api, "me", return_value=ACCOUNT))
        self.enterContext(
            patch.object(release, "download_data", return_value=[self.problem])
        )
        self.enterContext(
            patch.object(release, "load_problems", return_value=[self.problem])
        )
        self.enterContext(patch.object(release, "load_image", return_value=self.image))
        self.enterContext(patch.object(release, "check_probe"))
        env = {
            "solver": {"ref": self.image.pull},
            "checker": {"ref": self.image.checker_pull},
        }
        self.enterContext(
            patch.object(release, "docker_runner", return_value=(self.runner, env))
        )
        release.prepare(self.project, False)
        (archive,) = (self.project.runs_dir / "releases").glob("*/submission.zip")
        source = path.read_bytes()
        directory = replay / case.name / "runs" / slug / "candidate-1"
        output = directory / case.name
        output.mkdir(parents=True)
        (directory / "algorithm").mkdir()
        staged = directory / "algorithm/solve.py"
        staged.write_bytes(source)
        (output / "log.txt").touch()
        (output / "solution.json").write_text('{"objective_value":2}')
        (output / "result.json").write_text(
            '{"feasible":true,"computed_objective_value":2}'
        )
        row = {
            "status": "ok",
            "error": None,
            "checked": True,
            "objective": 2,
            "input_sha256": digest(case.path.read_bytes()),
            "limit": 60,
            "seconds": 1,
            "log": str((output / "log.txt").relative_to(replay)),
        }
        report = {
            "archive_sha256": digest(archive.read_bytes()),
            "environment": env,
            "passed": True,
            "previous_failures": [],
            "problems": {
                slug: {
                    "sha256": digest(source),
                    "context": release.context_hash(self.problem, self.image),
                    "public": {case.name: row},
                    "stress": {},
                }
            },
        }

        def audit():
            (replay / "report.json").write_text(json.dumps(report))
            return release.audit_replay(self.project, archive.parent, replay)

        # Timed solutions can have different objectives on the second run.
        self.assertEqual(audit(), archive.read_bytes())
        for change in (
            {"seconds": 60},
            {"checked": False},
            {"input_sha256": "wrong"},
            {"objective": 1},
        ):
            with (
                self.subTest(change=change),
                patch.dict(row, change),
                self.assertRaises(Rejected),
            ):
                audit()
        with patch.dict(report, archive_sha256="wrong"), self.assertRaises(Rejected):
            audit()
        with (
            patch.dict(report["problems"][slug], public={}),
            self.assertRaises(Rejected),
        ):
            audit()
        staged.write_bytes(source + b" ")
        with self.assertRaises(Rejected):
            audit()

    def test_known_crash_blocks_release_before_docker(self):
        self.generate()
        with (
            patch.object(release.api, "me", return_value=ACCOUNT),
            patch.object(release, "download_data", return_value=[self.problem]),
            patch.object(release, "load_image", return_value=self.image),
            patch.object(release, "previous_failures", return_value=["recorded crash"]),
            patch.object(release, "docker_runner") as setup,
            self.assertRaisesRegex(Rejected, "recorded crash"),
        ):
            release.prepare(self.project, False)
        setup.assert_not_called()
        self.assertFalse(list(self.project.runs_dir.rglob("submission.zip")))

    def test_crew_stress_crash_blocks_release_after_public_pass(self):
        problem = replace(self.problem, slug="hoffman1993")
        (self.project.algorithms_dir / problem.slug).mkdir(parents=True)
        problem.instances[0].path.write_text('{"dimensions":{"num_cols":2}}')
        stress = replace(problem.instances[0], name="stress")
        self.enterContext(patch.object(release.api, "me", return_value=ACCOUNT))
        self.enterContext(
            patch.object(release, "download_data", return_value=[problem])
        )
        self.enterContext(patch.object(release, "load_image", return_value=self.image))
        self.enterContext(
            patch.object(release, "docker_runner", return_value=(self.runner, {}))
        )
        self.enterContext(
            patch.object(release, "checked_source", return_value=executable(SEED))
        )
        self.enterContext(
            patch.object(release, "regression_cases", return_value=[stress])
        )

        def run(algorithm, problem, instance, keep):
            r = self.fake_run(algorithm, problem, instance, keep)
            r.solution.write_text(
                '{"objective_value":1,"selected_rotations":[0],"variable_values":{"0":1}}'
            )
            return (
                replace(r, status="crash", checked=False) if instance == stress else r
            )

        self.runner.run.side_effect = run
        with self.assertRaisesRegex(Rejected, "stress.*crash"):
            release.prepare(self.project, False)
        self.assertEqual(self.runner.run.call_count, 2)
        self.assertFalse(list(self.project.runs_dir.rglob("submission.zip")))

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

    def _model_post(self):
        self.enterContext(patch.dict(os.environ, FRONTIEROR_MODEL="gpt-6.3-astra"))
        self.ask.side_effect = request_model
        self.enterContext(
            patch.dict(os.environ, FRONTIEROR_MODEL_KEY="", CLIPROXY_BASE_URL="")
        )
        client = self.enterContext(patch("harness.httpx.Client"))
        return client.return_value.__enter__.return_value.post

    @staticmethod
    def _model_reply(content, status=200):
        return harness.httpx.Response(
            status,
            request=harness.httpx.Request(
                "POST", "http://127.0.0.1:8317/v1/chat/completions"
            ),
            json={"choices": [{"message": {"content": content}}]},
        )

    def test_malformed_envelope_retries_same_prompt_within_repair_budget(self):
        post = self._model_post()
        malformed = harness.httpx.Response(
            200,
            request=harness.httpx.Request(
                "POST", "http://127.0.0.1:8317/v1/chat/completions"
            ),
            json={"choices": [{}]},
        )
        post.side_effect = [malformed, self._model_reply(SEED)]
        self.assertEqual(self.generate(repairs=1).read_bytes(), executable(SEED))
        self.assertEqual(post.call_count, 2)
        first, retry = post.call_args_list
        self.assertEqual(first.kwargs["json"], retry.kwargs["json"])

    def test_late_model_timeout_keeps_seed_and_omits_exception_body(self):
        post = self._model_post()
        log_message = self.enterContext(patch.object(self.tools, "log"))
        marker = "private-timeout-body"
        post.side_effect = [self._model_reply(SEED), harness.httpx.ReadTimeout(marker)]
        self.assertEqual(
            self.generate(seeds=2, repairs=0).read_bytes(), executable(SEED)
        )
        self.assertEqual(post.call_count, 2)
        self.assertNotIn(marker, str(log_message.call_args_list))
        for log in self.tools.runs_dir.rglob("*.json"):
            self.assertNotIn(marker, log.read_text())

    def test_rate_limit_stops_further_generation_even_with_retries_left(self):
        post = self._model_post()
        post.side_effect = [self._model_reply(SEED), self._model_reply(CHILD, 429)]
        path = self.generate(seeds=2, repairs=1, iterations=3)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(path.read_bytes(), executable(SEED))
        self.assertTrue(list(self.tools.runs_dir.rglob("model-stop.json")))

    def test_model_auth_and_credential_failures_abort_even_with_seed(self):
        post = self._model_post()
        for fault, error in (
            (self._model_reply(CHILD, 401), (harness.httpx.HTTPStatusError, Rejected)),
            (self._model_reply(CHILD + "  # fo_testsecret"), Rejected),
            (self._model_reply("x" * 256_001 + "fo_testsecret"), Rejected),
        ):
            with self.subTest(status=fault.status_code):
                post.reset_mock()
                post.side_effect = [self._model_reply(SEED), fault]
                with self.assertRaises(error):
                    self.generate(seeds=2, repairs=1)
                self.assertEqual(post.call_count, 2)
                self.assertFalse(self.tools.algorithm_folder.exists())
                for log in self.tools.runs_dir.rglob("*.json"):
                    self.assertNotIn("fo_testsecret", log.read_text())

    def test_broken_reports_abort_without_model_rewrite_or_publication(self):
        failure = InstanceResult(
            "public", "checker_error", "checker unavailable", 1, 60, None, checked=True
        )
        original = Tools.test
        for report in (
            Report([]),
            Report([failure]),
            Report(
                [
                    replace(
                        failure,
                        status="infeasible",
                        message="Checker exited with code 125",
                    )
                ]
            ),
            Report([replace(failure, status="crash", time_limit_s=300)]),
        ):
            with self.subTest(incomplete=not report.results):
                self.ask.reset_mock()
                self.ask.side_effect = [SEED, CHILD]

                def test(tools, code, failure_report=report):
                    return original(tools, code) if code == SEED else failure_report

                with patch.object(Tools, "test", test), self.assertRaises(Rejected):
                    self.generate(seeds=2, repairs=1)
                self.assertEqual(self.ask.call_count, 2)
                self.assertFalse(self.tools.algorithm_folder.exists())
                self.assertFalse((self.tools.runs_dir / "verified.json").exists())

    def test_model_credentials_are_separate(self):
        with patch("harness.httpx.Client") as client:
            post = client.return_value.__enter__.return_value.post
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": SEED}}]
            }
            with patch.dict(os.environ, FRONTIEROR_MODEL_KEY="model-secret"):
                self.assertEqual(request_model("gpt-6.3-astra", "spec"), SEED)
                self.assertNotIn("fo_testsecret", str(post.call_args))
                with self.assertRaises(Rejected):
                    request_model("gpt-6.3-astra", "fo_testsecret")
                with self.assertRaises(Rejected):
                    request_model("gpt-6.3-astra", "model-secret")
            with (
                patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fo_testsecret"),
                self.assertRaises(Rejected),
            ):
                request_model("gpt-6.3-astra", "spec")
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
        self.assertEqual(seen.count(("train-crew-pairs", 10)), 2)
        self.assertEqual(seen.count(("select-crew-pairs", 15)), 2)
        self.assertEqual(seen.count(("select-crew-42000", 15)), 2)
        self.assertEqual(seen.count(("blind-crew-50000", 60)), 1)
        prompt = self.ask.call_args.args[1]
        self.assertIn("train-crew-3200", prompt)
        self.assertIn("train-crew-pairs", prompt)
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
