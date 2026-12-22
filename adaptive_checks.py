"""Fixed test responses for an unfamiliar toy task. No live generation or submission."""

import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from random import Random
from unittest.mock import Mock, patch

from frontieror.checker import Verdict
from frontieror.config import Project, load_project
from frontieror.data import Image, Instance, Problem, load_image
from frontieror.testing import InstanceResult
from frontieror.tools import Tools

import adaptive
import benchmark
import crew
import harness
import probes
import release
import tournament
from codex_budget import ASTRA, SOL
from docker_replay import docker_runner
from policy import Rejected, VerificationUnavailable, executable
from release import checked_source

REAL_ASK = harness.ask
PLAN = {
    "direction": "maximize",
    "objective": "x",
    "variables": ["integer x"],
    "structure": "bounded integer",
    "feasibility": {
        "forced": "none",
        "bottlenecks": "capacity",
        "construction": "choose zero",
        "recovery": "enumerate",
    },
    "constraints": {"C1": "0 <= x <= capacity"},
    "approaches": [
        {"family": name, "strategy": "choose a bounded integer", "fallback": "zero"}
        for name in ("constructive", "enumeration", "integer program")
    ],
}
GENERATOR = """def solve(instance, time_limit_s):
    n = instance['seed'] % 100000000 + 10
    return {'instance':{'capacity':n},'witness':{'x':n,'objective_value':n},
            'invalid':{'x':n+1,'objective_value':n+1}}"""
VALIDATOR = """def solve(instance, time_limit_s):
    x=instance['solution']['x']
    ok=0 <= x <= instance['instance']['capacity']
    return {'violations':[] if ok else ['C1'], 'objective_value':x}"""
FIRST = """def construct_feasible(instance, time_limit_s):
    x = instance['capacity'] - 1
    return {'x':x, 'objective_value':x}

def is_feasible(instance, answer):
    return 0 <= answer['x'] <= instance['capacity'] and answer['x'] == answer['objective_value']

def solve(instance, time_limit_s):
    answer = construct_feasible(instance, time_limit_s)
    if is_feasible(instance, answer):
        return answer
    raise ValueError("Invalid")"""
BEST = FIRST.replace(" - 1", "")
# solve can recover a correct answer even though its initial construction is invalid.
BROKEN = FIRST.replace(" - 1", " + 1").replace(
    'raise ValueError("Invalid")', "return {'x':0, 'objective_value':0}"
)
FIXTURES = [json.dumps(PLAN), GENERATOR, VALIDATOR, FIRST, BEST]
CHECKER = """
import json,sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
x=json.loads(Path(args['--solution_path']).read_text())['x']
n=json.loads(Path(args['--instance_path']).read_text())['capacity']
Path(args['--result_path']).write_text(json.dumps(
    {'feasible':0 <= x <= n,'computed_objective_value':x,'violations':['out of bounds'] if x>n else []}))
"""
ENV = {
    "FRONTIEROR_MODEL": "gpt-6.3-astra",
    "FRONTIEROR_MODEL_URL": "http://127.0.0.1:8317/v1/chat/completions",
}
BUDGET = {"seeds": 2, "iterations": 0, "repairs": 0, "shortlist": 2}


def fixture(root):
    checker = root / "checker" / "feasibility_check.py"
    checker.parent.mkdir()
    checker.write_text(CHECKER)
    case = root / "public.json"
    case.write_text('{"capacity": 40}')
    return Problem(
        "unseen-capacity",
        "Toy",
        "maximize",
        "Choose an integer from zero through capacity.",
        '{"capacity":"<int>"}',
        '{"x":"<int>","objective_value":"<number>"}',
        '{"type":"object","required":["x","objective_value"],"properties":{"x":{"type":"integer"}}}',
        [Instance("public", case, 10)],
        checker,
    )


def smoke():
    root = load_project()
    directory = root.runs_dir / "adaptive-smoke" / str(time.time_ns())
    directory.mkdir(mode=0o700, parents=True)
    print("Isolated smoke test", directory, flush=True)
    project = Project(directory, [], {})
    problem = fixture(directory)
    runner, environment = docker_runner(project, load_image(root))
    probes.save(directory / "environment.json", environment)
    tools = Tools(project, problem, runner, print)
    with (
        patch.dict(os.environ, ENV),
        patch(
            "harness.ask", side_effect=[GENERATOR, *FIXTURES[:3], BROKEN, FIRST, BEST]
        ),
        patch("harness.parent_for", side_effect=AssertionError),
    ):
        harness.find_algorithm(
            problem, tools, BUDGET | {"seeds": 3, "selection": "sealed"}
        )
    (attempt,) = directory.rglob("attempt-0.json")
    event = json.loads(attempt.read_bytes())
    if "training" in event or not any(
        f["stage"] == "construction" and f["diagnosis"] == "feasibility"
        for f in event.get("training_failures", [])
    ):
        raise RuntimeError("Broken constructor escaped independent evaluation")
    if checked_source(project, problem, runner.image) != executable(BEST):
        raise RuntimeError("Failed to promote the stronger toy candidate")
    print(
        "Passed sandbox, probes, independent validation, paired selection and provenance."
    )


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.p = fixture(self.root)
        self.project = Project(self.root, [], {})
        self.image = Image(
            "python-3.14", "3.14", "solver", [], "lock", 50, 10240, "checker"
        )
        self.runner = Mock(docker=True, image=self.image)
        self.runner.run.side_effect = self.run_candidate
        self.tools = Tools(self.project, self.p, self.runner, lambda _: None)
        self.enterContext(patch.dict(os.environ, ENV))
        self.ask = self.enterContext(patch("harness.ask", side_effect=FIXTURES))
        self.sample = self.enterContext(
            patch("harness.parent_for", side_effect=AssertionError)
        )
        self.helpers = self.enterContext(
            patch("probes.auxiliary", side_effect=self.helper)
        )
        self.checker = self.enterContext(
            patch("probes.run_checker", side_effect=self.verdict)
        )
        self.enterContext(patch("harness.secrets.randbits", return_value=947))
        self.cases = []

    def run_candidate(self, algorithm, problem, instance, keep):
        self.cases.append(instance.name)
        value = 1 if (algorithm / "solve.py").read_text().startswith(FIRST) else 2
        keep.mkdir(parents=True)
        probes.save(keep / "solution.json", {"x": value, "objective_value": value})
        return InstanceResult(
            instance.name,
            "ok",
            "",
            0.2,
            instance.time_limit_s,
            value,
            output_dir=keep,
            checked=True,
        )

    def helper(self, folder, code, payload, image):
        (folder / "algorithm").mkdir(parents=True)
        (folder / "algorithm/solve.py").write_bytes(executable(code))
        if code == GENERATOR:
            probes.save(folder / "request.json", payload)
            n = payload["seed"] % 100000000 + 10
            return {
                "instance": {"capacity": n},
                "witness": {"x": n, "objective_value": n},
                "invalid": {"x": n + 1, "objective_value": n + 1},
            }
        x = payload["solution"]["x"]
        return {
            "violations": [] if x <= payload["instance"]["capacity"] else ["C1"],
            "objective_value": x,
        }

    def verdict(self, root, checker, instance, solution, result, python, image_ref):
        self.assertIsNone(python)
        self.assertEqual(image_ref, "checker")
        if solution.name == "invalid.json":
            probes.save(result, {"feasible": False})
            return Verdict("infeasible", "constraint")
        return Verdict("ok", "ok", json.loads(solution.read_bytes())["x"])

    def generate(self, **changes):
        harness.find_algorithm(self.p, self.tools, BUDGET | changes)
        return checked_source(self.project, self.p, self.image)

    def test_complete_generic_pipeline(self):
        self.assertEqual(self.generate(), executable(BEST))
        self.assertEqual(self.checker.call_count, 22)
        for kind in ("medium", "adversarial", "stress"):
            self.assertEqual(self.cases.count("synthetic-train-" + kind), 4)
        self.assertEqual(self.ask.call_count, 5)
        self.sample.assert_not_called()
        self.assertEqual(self.cases.count("synthetic-select-stress"), 4)
        self.assertEqual(self.cases.count("synthetic-blind-stress"), 1)
        self.assertEqual(self.cases.count("public"), 3)
        for call in self.ask.call_args_list:
            self.assertNotIn("synthetic-select", call.args[1])
            self.assertNotIn("synthetic-blind", call.args[1])
        first, second = [call.args[1] for call in self.ask.call_args_list[-2:]]
        self.assertIn('Use this approach: {"family": "constructive"', first)
        self.assertIn('Use this approach: {"family": "enumeration"', second)
        self.assertNotIn(FIRST, second)

    def test_sealed_roles_order_and_inputs(self):
        order = []

        def record(algorithm, problem, instance, keep):
            if instance.name == "synthetic-select-random":
                order.append((algorithm / "solve.py").read_text().startswith(FIRST))
            return self.run_candidate(algorithm, problem, instance, keep)

        self.runner.run.side_effect = record
        self.ask.side_effect = [GENERATOR, *FIXTURES]
        with patch("probes.partition_format", side_effect=AssertionError):
            self.assertEqual(self.generate(selection="sealed"), executable(BEST))
        self.assertEqual(order, [True, False, False, True])
        prompts = [call.args[1] for call in self.ask.call_args_list]
        self.assertIn("independent validation inputs", prompts[0])
        self.assertIn("mathematical formulation", prompts[1])
        self.assertIn("Feasibility risks", prompts[2])
        self.assertNotIn("Feasibility risks", prompts[3])
        self.assertNotIn(PLAN["constraints"]["C1"], prompts[3])
        for prompt in prompts:
            self.assertNotIn(self.p.slug, prompt)
            self.assertNotIn("synthetic-select", prompt)
            self.assertNotIn("synthetic-blind", prompt)
        self.assertEqual(self.cases.count("synthetic-blind-stress"), 1)
        (record,) = self.root.rglob("validation.json")
        manifest = json.loads(record.read_bytes())
        self.assertEqual(len(manifest["exposures"]), 14)
        self.assertEqual(len(manifest["cases"]), 5)
        self.assertTrue((record.parent / "selection-started").exists())
        for path in record.parent.glob("examiner-0/*/request.json"):
            self.assertEqual(
                set(json.loads(path.read_bytes())["profile"]),
                {"size", "density", "tightness", "difficulty"},
            )

    def test_sealed_rejects_prior_exposure_before_proposals(self):
        self.ask.side_effect = [GENERATOR, *FIXTURES] * 2
        self.generate(selection="sealed")
        with self.assertRaisesRegex(VerificationUnavailable, "Previously exposed"):
            self.generate(selection="sealed")
        self.assertEqual(self.ask.call_count, 10)
        self.assertEqual(self.cases.count("synthetic-blind-stress"), 1)

    def test_sealed_receipt_protects_selection_and_blind_results(self):
        self.ask.side_effect = [GENERATOR, *FIXTURES]
        self.generate(selection="sealed")
        (record,) = self.root.rglob("validation.json")
        for name in ("selection.json", "comparison.json", "blind.json"):
            path = record.with_name(name)
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaisesRegex(Rejected, "selection evidence changed"):
                checked_source(self.project, self.p, self.image)
            path.write_bytes(data)

    def test_sealed_disagreement_stops_before_blind(self):
        def disagree(folder, code, payload, image):
            result = self.helper(folder, code, payload, image)
            if "independent" in folder.parts and folder.name.startswith(
                "synthetic-select-"
            ):
                result["violations"] = ["C1"]
            return result

        self.helpers.side_effect = disagree
        self.ask.side_effect = [GENERATOR, *FIXTURES]
        with self.assertRaisesRegex(VerificationUnavailable, "Independent check"):
            self.generate(selection="sealed")
        self.assertEqual(self.ask.call_count, 6)
        self.assertNotIn("synthetic-blind-stress", self.cases)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_sealed_supports_fixed_dimensions(self):
        probes.save(self.p.instances[0].path, {"limits": [40, 41]})

        def fixed(folder, code, payload, image):
            result = self.helper(folder, code, payload, image)
            n = result["instance"]["capacity"]
            result["instance"] = {"limits": [n, n + 1]}
            return result

        self.helpers.side_effect = fixed
        exam = probes.build_cases(
            self.p, self.image, self.root / "exam", 40, ["C1"], GENERATOR, stage="exam"
        )
        self.assertEqual(len(exam["select"]), 5)
        self.assertEqual(len(exam["blind"]), 2)

    def test_sealed_queue_is_invariant_to_problem_identifiers(self):
        root = Project(
            self.root,
            [],
            {
                "entry": "harness:find_algorithm",
                "controller": "adaptive",
                **BUDGET,
                "selection": "sealed",
            },
        )
        problems = [
            replace(
                self.p,
                slug=f"unfamiliar-{i}",
                objective="minimize" if i % 2 else "maximize",
            )
            for i in range(8)
        ]
        self.ask.side_effect = [
            r
            for p in problems
            for r in [
                GENERATOR,
                json.dumps(PLAN | {"direction": p.objective}),
                *FIXTURES[1:],
            ]
        ]
        with (
            patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fixture-key"),
            patch.object(benchmark, "download_data", return_value=problems),
            patch.object(benchmark, "load_image", return_value=self.image),
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {})),
            patch("probes.partition_format", side_effect=AssertionError),
        ):
            benchmark.benchmark(root)
        (run,) = (root.runs_dir / "benchmarks").iterdir()
        self.assertTrue(json.loads((run / "report.json").read_bytes())["passed"])
        prompts = [call.args[1] for call in self.ask.call_args_list]
        for i, p in enumerate(problems):
            start = 6 * (i % 2)
            self.assertEqual(prompts[i * 6 : i * 6 + 6], prompts[start : start + 6])
            expected = FIRST if p.objective == "minimize" else BEST
            self.assertEqual(
                checked_source(Project(run, [], {}), p, self.image),
                executable(expected),
            )

    def test_sealed_late_publication_change_blocks_overwrite(self):
        def late(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            if "final" in keep.parts:
                self.tools.algorithm_folder.mkdir(parents=True, exist_ok=True)
                (self.tools.algorithm_folder / "solve.py").write_bytes(
                    executable(FIRST)
                )
            return result

        self.runner.run.side_effect = late
        self.ask.side_effect = [GENERATOR, *FIXTURES]
        with (
            patch(
                "harness.checked_candidate",
                return_value=(executable(FIRST), self.root / "earlier"),
            ),
            self.assertRaisesRegex(Rejected, "before publication"),
        ):
            self.generate(selection="sealed")
        self.assertEqual(
            (self.tools.algorithm_folder / "solve.py").read_bytes(), executable(FIRST)
        )

    def test_sealed_incumbent_isolated_and_last_request_reserved(self):
        self.generate()
        receipt = self.tools.runs_dir / "verified.json"
        original = receipt.read_bytes()
        self.ask.side_effect = [
            GENERATOR,
            *FIXTURES[:3],
            FIRST,
            "bad source",
            "# alternative\n" + BEST,
        ]
        with patch("harness.secrets.randbits", return_value=895):
            self.generate(selection="sealed", iterations=1, repairs=1, max_calls=7)
        prompts = [c.args[1] for c in self.ask.call_args_list[-7:]]
        for prompt in prompts[:-1]:
            self.assertNotIn(BEST, prompt)
        self.assertIn(BEST, prompts[-1])
        self.assertNotIn(FIRST, prompts[-1])
        self.assertNotIn("Formulation:", prompts[-1])
        self.assertEqual(receipt.read_bytes(), original)
        (result,) = self.root.rglob("validation.json")
        comparison = json.loads((result.parent / "comparison.json").read_bytes())
        self.assertEqual(comparison["incumbent"], comparison["winner"])
        self.assertEqual(len(comparison["metrics"]), 3)

    def test_sealed_frozen_protocol_cannot_change_or_be_reused(self):
        def tamper(algorithm, problem, instance, keep):
            (record,) = self.root.rglob("validation.json")
            probes.save(record, {})
            return self.run_candidate(algorithm, problem, instance, keep)

        self.runner.run.side_effect = tamper
        self.ask.side_effect = [GENERATOR, *FIXTURES]
        with self.assertRaisesRegex(VerificationUnavailable, "Frozen validation"):
            self.generate(selection="sealed")
        self.assertNotIn("synthetic-select-random", self.cases)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_sealed_direction_noise_coverage_and_limits(self):
        refs = {
            k: {
                "group": "ordinary" if k < 3 else "adversarial",
                "objective": 100,
                "limit": 10,
            }
            for k in range(5)
        }

        def row(value):
            return {k: {"objective": value, "seconds": 9.5, "limit": 10} for k in refs}

        for direction, sign in (("minimize", -1), ("maximize", 1)):

            def compare(a, b, direction=direction):
                return tournament.select(
                    {"old": [row(100)] * 2, "new": [a, b]}, direction, refs, "old"
                )

            good = row(100 + sign * 5)
            self.assertEqual(compare(good, good)[0], "new")
            for first, second, reason in [
                (row(100), good, "ordinary gain within noise"),
                (row(100 + sign * 0.02),) * 2 + ("combined gain within noise",),
                (good | {4: row(100 - sign * 8)[4]}, good, "case regression"),
                (good | {4: dict(good[4], seconds=9.51)}, good, "runtime reserve"),
                (row(100) | {4: good[4]},) * 2 + ("ordinary gain within noise",),
            ]:
                winner, metrics = compare(first, second)
                self.assertEqual(winner, "old")
                self.assertIn(reason, metrics["new"]["reasons"])
            with self.assertRaises(VerificationUnavailable):
                compare(good, good | {0: dict(good[0], limit=60)})
            with self.assertRaises(VerificationUnavailable):
                compare(good, {})
        with self.assertRaises(VerificationUnavailable):
            tournament.select({"old": [row(100)]}, "maximize", refs)
        with self.assertRaises(VerificationUnavailable):
            tournament.check_groups({k: refs[k] for k in range(4)})

    def test_sealed_objectives_with_negative_and_zero_references(self):
        refs = {
            k: {
                "group": "ordinary" if k < 3 else "adversarial",
                "objective": -k,
                "limit": 10,
            }
            for k in range(5)
        }

        def runs(delta):
            return [
                {k: {"objective": -k + delta, "seconds": 1, "limit": 10} for k in refs}
            ] * 2

        for direction, sign in (("minimize", -1), ("maximize", 1)):
            winner, _ = tournament.select(
                {"base": runs(0), "new": runs(sign)}, direction, refs, "base"
            )
            self.assertEqual(winner, "new")

    def test_requires_structural_plan_and_construction(self):
        for key in PLAN["feasibility"]:
            plan = json.loads(json.dumps(PLAN))
            del plan["feasibility"][key]
            with self.assertRaises(Rejected):
                adaptive.parse_plan(json.dumps(plan), "maximize")
        for fn in ("construct_feasible", "is_feasible"):
            with self.assertRaisesRegex(Rejected, fn):
                adaptive.check_construction(FIRST.replace(fn, "missing"))
        self.ask.side_effect = [
            *FIXTURES[:3],
            "def solve(instance, time_limit_s): return {}",
            BEST,
        ]
        self.assertEqual(self.generate(seeds=1, repairs=1), executable(BEST))
        self.assertIn("feasibility stage", self.ask.call_args.args[1])
        self.assertEqual(self.cases.count("public"), 2)

    def test_generator_rejects_undersized_stress(self):
        probes.save(self.p.instances[0].path, {"items": list(range(40))})

        def undersized(folder, code, payload, image):
            answer = self.helper(folder, code, payload, image)
            if code == GENERATOR and payload["kind"] == "medium":
                answer["instance"]["items"] = list(range(80))
            return answer

        self.helpers.side_effect = undersized
        with self.assertRaisesRegex(Rejected, "Increase real stress"):
            self.generate()
        self.assertEqual(self.ask.call_count, 2)

    def test_structural_probes_are_independent_and_have_verified_witnesses(self):
        sizes = {}
        signatures = set()
        for seed in (3, 11):
            for kind, (data, selected) in crew.development_probes(Random(seed)):
                n = data["dimensions"]["num_rows"]
                cols = data["constraint_matrix_A"]["columns"]
                self.assertEqual(
                    sorted(i for j in selected for i in cols[j]), list(range(n))
                )
                valid = crew.labeled_solution(data, selected)
                crew.verify_rotations(data, valid)
                self.assertLess(len(json.dumps(valid)), probes.MAX_SOLUTION_BYTES)
                self.assertNotIn(valid["objective_value"], (None, 0))
                if kind != "resources":
                    width = 4 if kind == "rare-link" else 2
                    self.assertEqual(
                        sum(len(cols[j]) == width for j in selected),
                        1 if width == 4 else n // 2,
                    )
                sizes[kind] = len(cols)
                signature = probes.digest(json.dumps(data).encode())
                self.assertNotIn(signature, signatures)
                signatures.add(signature)
        self.assertGreater(sizes["large-pairs"], 100000)
        self.assertGreater(sizes["rare-link"], 27000)

    def test_construction_reports_interacting_bounds_without_decisions(self):
        data, _ = crew.make_case(Random(1), 12, 5, 2)
        base = data["base_constraints"]
        base["D_matrix"]["rows"] = [[2, 1, 0, 3, 2], [0, 4, 1, 2, 0]]
        base["lower_bounds_d1"] = [6, 5]
        base["upper_bounds_d2"] = [6, 7.5]
        probes.save(self.p.instances[0].path, data)
        case = replace(self.p.instances[0], name="synthetic-train-adversarial")
        problem = replace(self.p, solution_schema="selected_rotations variable_values")
        study = adaptive.Study(problem, self.image, self.root, BUDGET, self.ask)
        study.train_sizes = {case.name: probes.entry_count(data)}
        error = InstanceResult(case.name, "crash", "", 9, 10, None)
        (row,) = study.remember_failures([error], "construction", 0, "code", [case])
        self.assertEqual(
            row["base_constraints"],
            {
                "bounds": 2,
                "min_upper_minus_lower": 0,
                "max_upper_minus_lower": 2.5,
                "columns_affecting_multiple_bounds": 2,
                "max_bounds_per_column": 2,
            },
        )
        self.assertIn("columns_affecting_multiple_bounds", study.failure_guidance())
        self.assertNotIn("selected_rotations", study.failure_guidance())
        self.assertIsNone(crew.base_summary(data | {"has_base_constraints": False}))
        base["lower_bounds_d1"].pop()
        self.assertIsNone(crew.base_summary(data))

    def test_only_small_development_inputs_get_a_short_deadline(self):
        def large(folder, code, payload, image):
            answer = self.helper(folder, code, payload, image)
            if code == GENERATOR and payload["kind"] == "stress":
                answer["instance"]["items"] = list(range(probes.STRESS_TARGET_CAP))
            return answer

        self.helpers.side_effect = large
        problem = replace(
            self.p, instances=[replace(self.p.instances[0], time_limit_s=60)]
        )
        splits = probes.build_cases(
            problem, self.image, self.root, 42, ["C1"], GENERATOR
        )
        limits = {i.name: i.time_limit_s for cases in splits.values() for i in cases}
        self.assertEqual(limits["synthetic-train-stress"], 60)
        self.assertEqual(limits["synthetic-train-tiny"], 10)
        self.assertEqual(limits["synthetic-blind-boundary"], 60)

    def test_recovery_runs_new_search_once_and_preserves_evidence(self):
        def fail_once(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            if instance.name == "synthetic-blind-stress" and result.objective == 1:
                return replace(result, status="crash", log="PRIVATE-DIAGNOSTIC")
            return result

        self.runner.run.side_effect = fail_once
        self.ask.side_effect = [*FIXTURES[:4], *FIXTURES[:3], BEST]
        settings = BUDGET | {"seeds": 1, "max_calls": 5}
        with patch("harness.secrets.randbits", side_effect=[1, 2]):
            benchmark.generate(
                self.tools, self.p, settings, self.runner, self.root, True
            )
        self.assertEqual(
            checked_source(self.project, self.p, self.image), executable(BEST)
        )
        self.assertEqual(benchmark.used_calls(self.tools), 8)
        self.assertEqual(benchmark.allowance(self.tools, settings), (9, "robustness"))
        self.assertEqual(len(list(self.root.rglob("candidate-failure.json"))), 1)
        self.assertEqual(len(list(self.root.rglob("generation/*/verified.json"))), 1)
        for call in self.ask.call_args_list[4:]:
            self.assertNotIn("PRIVATE-DIAGNOSTIC", call.args[1])
            self.assertNotIn("synthetic-blind", call.args[1])
        self.assertIn("robustness", self.ask.call_args_list[4].args[1])

    def test_recovery_cannot_reopen_on_repeated_failure(self):
        self.ask.side_effect = [*FIXTURES[:4], *FIXTURES[:3], BEST]
        settings = BUDGET | {"seeds": 1, "max_calls": 5}

        def broken(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            return (
                replace(result, status="crash", log="No feasible assignment")
                if instance.name == "held-out"
                else result
            )

        self.runner.run.side_effect = broken
        case = replace(self.p.instances[0], name="held-out")
        with (
            patch("harness.regression_cases", return_value=[case]),
            patch("harness.secrets.randbits", side_effect=[1, 2]),
        ):
            with self.assertRaises(harness.CandidateFailure):
                benchmark.generate(
                    self.tools, self.p, settings, self.runner, self.root, True
                )
            with self.assertRaisesRegex(Rejected, "already spent"):
                benchmark.generate(
                    self.tools, self.p, settings, self.runner, self.root, True
                )
        self.assertEqual(benchmark.allowance(self.tools, settings), (9, "feasibility"))
        self.assertEqual(self.ask.call_count, 8)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_recovery_stops_on_incomplete_checker(self):
        def broken(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            return (
                replace(result, status="checker_error")
                if instance.name == "held-out"
                else result
            )

        self.runner.run.side_effect = broken
        case = replace(self.p.instances[0], name="held-out")
        with (
            patch("harness.regression_cases", return_value=[case]),
            self.assertRaises(VerificationUnavailable),
        ):
            benchmark.generate(self.tools, self.p, BUDGET, self.runner, self.root, True)
        self.assertFalse(list(self.root.rglob("recovery.json")))
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_earlier_regression_requires_a_complete_failure_record(self):
        job = self.tools.runs_dir / "generation" / "123"
        folder = job / "regression" / "runs" / self.p.slug / "candidate-1"
        failed = folder / "stress-failed"
        failed.mkdir(parents=True)
        for name in ("winner", "blind", "stress-failed", "stress-ok"):
            probes.save(job / (name + ".json"), {})
        (failed / "log.txt").write_text("ValueError: No feasible schedule")
        self.assertIsNone(benchmark.previous_failure(self.tools))
        passed = folder / "stress-ok"
        passed.mkdir()
        probes.save(passed / "result.json", {"feasible": True})
        self.assertEqual(
            benchmark.previous_failure(self.tools)["category"], "feasibility"
        )
        probes.save(job / "model-stop.json", {})
        self.assertIsNone(benchmark.previous_failure(self.tools))

    def test_checkpoint_stops_before_next_problem_and_blocks_release(self):
        root = Project(
            self.root,
            [],
            {"entry": "harness:find_algorithm", "controller": "adaptive", **BUDGET},
        )
        with (
            patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fixture-key"),
            patch.object(
                benchmark,
                "download_data",
                return_value=[self.p, replace(self.p, slug="pending")],
            ),
            patch.object(benchmark, "load_image", return_value=self.image),
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {})),
        ):
            benchmark.benchmark(root, until=self.p.slug, recover=True)
            (run,) = (root.runs_dir / "benchmarks").iterdir()
            report = json.loads((run / "report.json").read_bytes())
            self.assertEqual(list(report["completed"]), [self.p.slug])
            self.assertFalse(report["passed"])
            with self.assertRaises(Rejected):
                release.benchmark_project(root, run.name)
            self.assertEqual(self.ask.call_count, 5)

    def test_recovery_rejects_repeated_inputs(self):
        def failed(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            return (
                replace(result, status="crash") if "blind" in instance.name else result
            )

        self.runner.run.side_effect = failed
        self.ask.side_effect = [*FIXTURES, *FIXTURES[:2]]
        # setUp fixes the seed, so the second batch repeats the first by construction.
        with self.assertRaisesRegex(VerificationUnavailable, "repeated"):
            benchmark.generate(self.tools, self.p, BUDGET, self.runner, self.root, True)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_eight_problem_development_queue_and_recovery(self):
        root = Project(
            self.root,
            [],
            {"entry": "harness:find_algorithm", "controller": "adaptive", **BUDGET},
        )
        problems = [replace(self.p, slug=f"toy-{i}") for i in range(8)]

        def fail_one(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            if problem.slug == "toy-4" and instance.name == "held-out":
                return replace(result, status="crash", log="No feasible assignment")
            return result

        self.runner.run.side_effect = fail_one
        self.ask.side_effect = FIXTURES * 8
        with (
            patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fixture-key"),
            patch.object(benchmark, "download_data", return_value=problems),
            patch.object(benchmark, "load_image", return_value=self.image),
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {})),
            patch(
                "harness.regression_cases",
                return_value=[replace(self.p.instances[0], name="held-out")],
            ),
        ):
            with self.assertRaises(harness.CandidateFailure):
                benchmark.benchmark(root)
            (run,) = (root.runs_dir / "benchmarks").iterdir()
            report = run / "report.json"
            self.assertEqual(len(json.loads(report.read_bytes())["completed"]), 4)
            with self.assertRaisesRegex(Rejected, "incomplete"):
                benchmark.benchmark(root, resume=run.name, keep_going=True)
            summary = json.loads(report.read_bytes())
            self.assertFalse(summary["passed"])
            self.assertNotIn("active", summary)
            self.assertEqual(len(summary["completed"]), 7)
            self.assertEqual(
                summary["failed"],
                {"toy-4": {"stage": "regression", "category": "feasibility"}},
            )
            self.assertEqual(self.ask.call_count, 40)
            with self.assertRaises(Rejected):
                release.benchmark_project(root, run.name)
            self.runner.run.side_effect = self.run_candidate
            self.ask.side_effect = [*FIXTURES[:4], BEST + "\n# independent retry"]
            with patch("harness.secrets.randbits", return_value=2026):
                benchmark.benchmark(root, resume=run.name, recover=True)
            _, completed = release.benchmark_project(root, run.name)
            self.assertEqual(len(completed), 8)
            self.assertEqual(self.ask.call_count, 45)
            self.assertEqual(json.loads(report.read_bytes())["failed"], {})

    def test_development_queue_stops_on_global_errors(self):
        problems = [self.p, replace(self.p, slug="should-not-start")]
        for error in (
            VerificationUnavailable("checker"),
            harness.BudgetStop("account"),
            adaptive.ModelUnavailable("transport"),
        ):
            with (
                self.subTest(error=error),
                patch.object(benchmark, "download_data", return_value=problems),
                patch.object(benchmark, "load_image", return_value=self.image),
                patch.object(
                    benchmark, "docker_runner", return_value=(self.runner, {})
                ),
                patch.object(benchmark, "generate", side_effect=error) as generate,
                self.assertRaises(type(error)),
            ):
                benchmark.run(
                    self.project, self.root, BUDGET, None, False, False, keep_going=True
                )
            self.assertEqual(generate.call_count, 1)

    def test_partial_search_continues_only_for_a_local_cap(self):
        problems = [self.p, replace(self.p, slug="next")]
        with (
            patch.object(benchmark, "download_data", return_value=problems),
            patch.object(benchmark, "load_image", return_value=self.image),
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {})),
        ):
            self.ask.side_effect = [*FIXTURES[:4], harness.BudgetStop("account")]
            account = self.root / "account"
            account.mkdir()
            with self.assertRaisesRegex(Rejected, "Request stop recorded"):
                benchmark.run(
                    self.project, account, BUDGET, None, False, False, keep_going=True
                )
            self.assertEqual(self.ask.call_count, 5)
            report = json.loads((account / "report.json").read_bytes())
            self.assertEqual(list(report["completed"]), [self.p.slug])
            self.assertFalse(report["passed"])
            local = self.root / "local"
            local.mkdir()
            self.ask.side_effect = FIXTURES[:4] * 2
            benchmark.run(
                self.project,
                local,
                BUDGET | {"max_calls": 4},
                None,
                False,
                False,
                keep_going=True,
            )
            report = json.loads((local / "report.json").read_bytes())
            self.assertTrue(report["passed"])
            self.assertEqual(self.ask.call_count, 13)
            for entry in report["completed"].values():
                self.assertEqual(entry["usage"], {"calls": 4, "cap": 4})

    def test_isolated_benchmark_and_review_share_only_verified_outputs(self):
        root = Project(
            self.root,
            [],
            {"entry": "harness:find_algorithm", "controller": "adaptive", **BUDGET},
        )
        with (
            patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fixture-key"),
            patch.object(benchmark, "download_data", return_value=[self.p]),
            patch.object(benchmark, "load_image", return_value=self.image),
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {})),
        ):
            benchmark.benchmark(root)
        (run,) = (root.runs_dir / "benchmarks").iterdir()
        self.assertFalse(root.algorithms_dir.exists())
        with (
            patch.object(release.api, "me", return_value={"submissions_left_today": 1}),
            patch.object(
                release, "round_status", return_value=("team", "test", 1, "tomorrow")
            ),
            patch.object(release, "download_data", return_value=[self.p]),
            patch.object(release, "load_image", return_value=self.image),
            patch.object(release, "docker_runner", return_value=(self.runner, {})),
        ):
            release.prepare(root, False, benchmark=run.name)
            (folder,) = (root.runs_dir / "releases").iterdir()
            self.assertEqual(
                release.replay_responses(folder),
                (folder / "submission.zip").read_bytes(),
            )
            report = json.loads((run / "report.json").read_bytes())
            report["completed"][self.p.slug]["sha256"] = "changed"
            probes.save(run / "report.json", report)
            with self.assertRaisesRegex(Rejected, "selection changed"):
                release.prepare(root, False, benchmark=run.name)
            report["pilot"] = True
            probes.save(run / "report.json", report)
            with self.assertRaisesRegex(Rejected, "non-pilot"):
                release.prepare(root, False, benchmark=run.name)
        self.assertFalse(root.algorithms_dir.exists())

    def test_resume_preserves_verified_results_and_counts_spent_requests(self):
        root = Project(
            self.root,
            [],
            {"entry": "harness:find_algorithm", "controller": "adaptive", **BUDGET},
        )
        other = replace(self.p, slug="another")
        self.ask.side_effect = [*FIXTURES, "malformed"]
        with (
            patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fixture-key"),
            patch.object(
                benchmark, "download_data", return_value=[self.p, other]
            ) as data,
            patch.object(benchmark, "load_image", return_value=self.image),
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {})),
        ):
            with self.assertRaisesRegex(Rejected, "formulation"):
                benchmark.benchmark(root)
            (run,) = (root.runs_dir / "benchmarks").iterdir()
            with self.assertRaisesRegex(Rejected, "complete non-pilot"):
                release.benchmark_project(root, run.name)
            data.return_value = [self.p, replace(other, description="changed")]
            with self.assertRaisesRegex(Rejected, "changed"):
                benchmark.benchmark(root, resume=run.name)
            data.return_value = [self.p, other]
            with (
                patch.dict(
                    os.environ,
                    FRONTIEROR_REASONING="high"
                    if harness.reasoning_effort() != "high"
                    else "low",
                ),
                self.assertRaisesRegex(Rejected, "changed"),
            ):
                benchmark.benchmark(root, resume=run.name)
            self.assertEqual(self.ask.call_count, 6)
            self.ask.side_effect = FIXTURES
            benchmark.benchmark(root, resume=run.name)
            _, completed = release.benchmark_project(root, run.name)
            self.assertEqual(completed[other.slug]["usage"], {"calls": 6, "cap": 10})
            self.assertEqual(self.ask.call_count, 11)
            with self.assertRaisesRegex(Rejected, "unfinished"):
                benchmark.benchmark(root, resume=run.name)

    def interrupted_benchmark(self, sealed=False):
        root = Project(
            self.root,
            [],
            {
                "entry": "harness:find_algorithm",
                "controller": "adaptive",
                **BUDGET,
                **({"selection": "sealed"} if sealed else {}),
                "repairs": 1,
                "max_calls": 10,
                "iterations": 3,
            },
        )
        self.enterContext(patch.dict(os.environ, FRONTIEROR_MODEL_KEY="fixture-key"))
        self.enterContext(
            patch.object(
                benchmark,
                "download_data",
                return_value=[self.p, replace(self.p, slug="other")],
            )
        )
        self.enterContext(
            patch.object(benchmark, "load_image", return_value=self.image)
        )
        self.enterContext(
            patch.object(benchmark, "docker_runner", return_value=(self.runner, {}))
        )
        timeout = adaptive.ModelUnavailable("Model request failed with HTTP 408")
        self.ask.side_effect = [
            *([GENERATOR] if sealed else []),
            *FIXTURES[:3],
            timeout,
            timeout,
            timeout,
            timeout,
        ]
        with self.assertRaises(adaptive.ModelUnavailable):
            benchmark.benchmark(root)
        (run,) = (root.runs_dir / "benchmarks").iterdir()
        if not sealed:
            with self.assertRaises(adaptive.ModelUnavailable):
                benchmark.benchmark(root, resume=run.name)
        self.assertEqual(self.ask.call_count, 6 if sealed else 7)
        generation = run / "runs" / self.p.slug / "generation"
        return root, run, min(generation.iterdir())

    def test_sealed_timeout_replay_before_selection_only(self):
        root, run, old = self.interrupted_benchmark(sealed=True)
        self.ask.side_effect = [FIRST, BEST, "# third\n" + FIRST, "# fourth\n" + BEST]
        benchmark.benchmark(root, resume=run.name, reuse_calibration=self.p.slug)
        report = json.loads((run / "report.json").read_bytes())
        new = old.parent / report["completed"][self.p.slug]["run"]
        self.assertEqual(
            (old / "validation.json").read_bytes(),
            (new / "validation.json").read_bytes(),
        )
        self.assertTrue((new / "selection-started").exists())
        self.assertEqual(self.ask.call_count, 10)

    def test_timeout_replay_only_spends_remaining_calls_on_solvers(self):
        root, run, old = self.interrupted_benchmark()
        with self.assertRaises(adaptive.ProblemLimit):
            benchmark.benchmark(root, resume=run.name)
        self.ask.side_effect = [FIRST, BEST, FIRST]
        with (
            patch("harness.secrets.randbits", side_effect=AssertionError),
            patch.dict(os.environ, FRONTIEROR_MODEL=SOL),
        ):
            benchmark.benchmark(root, resume=run.name, reuse_calibration=self.p.slug)
        report = json.loads((run / "report.json").read_bytes())
        self.assertFalse(report["passed"])
        self.assertEqual(list(report["completed"]), [self.p.slug])
        result = report["completed"][self.p.slug]
        self.assertEqual(result["usage"], {"calls": 10, "cap": 10})
        self.assertEqual(self.ask.call_count, 10)
        self.assertEqual(self.checker.call_count, 44)
        self.assertEqual(self.cases.count("synthetic-blind-stress"), 1)
        new = old.parent / result["run"]
        self.assertNotEqual(old, new)
        self.assertEqual(
            (old / "inputs.json").read_bytes(), (new / "inputs.json").read_bytes()
        )
        evidence = json.loads((new / "calibration-replay.json").read_bytes())
        self.assertEqual(evidence["run"], old.name)
        self.assertEqual(evidence["model"], ASTRA)
        self.assertEqual(json.loads((new / "verified.json").read_bytes())["model"], SOL)
        self.assertEqual(
            [call.args[0] for call in self.ask.call_args_list[-3:]], [SOL] * 3
        )
        self.assertEqual(len(evidence["sha256"]), 6)
        self.assertEqual(
            json.loads((new / "usage.json").read_bytes()), {"calls": 3, "cap": 3}
        )
        with self.assertRaisesRegex(Rejected, "unfinished problem"):
            benchmark.benchmark(root, resume=run.name, reuse_calibration=self.p.slug)

    def test_timeout_replay_rejects_solver_response_or_account_stop(self):
        root, run, old = self.interrupted_benchmark()
        path = old / "attempt-0.json"
        attempt = json.loads(path.read_bytes())
        for change in ({"reply": FIRST}, {"request_error": "Model rate limit reached"}):
            probes.save(path, attempt | change)
            with self.assertRaises(VerificationUnavailable):
                benchmark.benchmark(
                    root, resume=run.name, reuse_calibration=self.p.slug
                )
        with self.assertRaises(Rejected):
            benchmark.benchmark(
                root, resume=run.name, reuse_calibration=self.p.slug, recover=True
            )
        self.assertEqual(self.ask.call_count, 7)

    def test_timeout_replay_rejects_changed_prompt_or_staged_helper(self):
        _, run, old = self.interrupted_benchmark()
        settings = json.loads((run / "report.json").read_bytes())["settings"]
        replay = benchmark.Calibration.interrupted(
            old.parent, settings, ENV["FRONTIEROR_MODEL"], harness.reasoning_effort()
        )
        with self.assertRaisesRegex(VerificationUnavailable, "prompt changed"):
            replay.reply("plan", "new planning instructions")
        path = old / "generator-0"
        prompt = json.loads((path / "prompt.json").read_bytes())["prompt"]
        (path / "synthetic-train-tiny/algorithm/solve.py").write_text("changed")
        with self.assertRaisesRegex(
            VerificationUnavailable, "program missing or changed"
        ):
            replay.reply("generator", prompt)
        self.assertEqual(self.ask.call_count, 7)

    def test_timeout_replay_stops_before_request_on_calibration_drift(self):
        root, run, old = self.interrupted_benchmark()
        inputs = json.loads((old / "inputs.json").read_bytes())
        inputs["synthetic-blind-stress"] = "changed"
        probes.save(old / "inputs.json", inputs)
        with self.assertRaises(VerificationUnavailable):
            benchmark.benchmark(root, resume=run.name, reuse_calibration=self.p.slug)
        self.assertEqual(self.ask.call_count, 7)
        self.assertEqual(self.checker.call_count, 44)
        self.assertFalse(self.cases)

    def test_budget_fails_before_docker(self):
        for options in [
            {"max_calls": 3},
            {"selection": "sealed", "max_calls": 4},
            {"selection": "invalid"},
            {"max_calls": True},
            {"patience": 0},
            {"controller": "bad"},
            {"overrides": {}},
        ]:
            with self.subTest(options=options), self.assertRaises(Rejected):
                self.generate(**options)
        self.runner.setup.assert_not_called()
        self.ask.assert_not_called()

    def test_plan_must_include_distinct_designs(self):
        for reply in [
            "{}",
            "wrong",
            json.dumps(PLAN | {"approaches": [PLAN["approaches"][0]] * 3}),
        ]:
            with self.assertRaises(Rejected):
                adaptive.parse_plan(reply, "maximize")

    def test_only_training_key_examples_leave_the_sandbox(self):
        case = Instance("synthetic-train-tiny", self.root / "instance.json", 10)
        probes.save(
            self.root / "witness.json",
            {
                "objective_value": 123456,
                "orders": {"0": [9101112], "1": [123456], "2": [], "3": []},
                "times": {"start_0": 994455},
            },
        )
        notes = adaptive.output_key_examples(case)
        self.assertIn('"orders": ["0", "1", "2"]', notes)
        self.assertIn('"times": ["start_0"]', notes)
        for text in ("123456", "9101112", "994455", '"3"'):
            self.assertNotIn(text, notes)
        with self.assertRaises(VerificationUnavailable):
            adaptive.output_key_examples(replace(case, name="synthetic-blind-stress"))

    def test_restricted_method_guidance_and_rejection(self):
        self.assertIn("load or save", harness.task(self.p, generic=True))
        self.assertIn("load or save", adaptive.HELPER)
        with self.assertRaisesRegex(Rejected, r"\.load at line 1"):
            probes.model_source("problem.load(data)\n" + FIRST)

    def test_generation_does_not_use_practice_hints(self):
        for slug, guidance in harness.ROUND_GUIDANCE.items():
            self.assertNotIn(
                guidance,
                harness.task(replace(self.p, slug=slug), extended=True, generic=True),
            )
        self.assertIn(
            "Choose an integer",
            harness.task(replace(self.p, slug="fischetti1998"), generic=True),
        )

    def test_public_scale_hints_preserve_privacy_and_include_output_limit(self):
        larger = self.root / "bigger.json"
        probes.save(larger, {"groups": [{"entries": ["secret-value"] * 19}] * 75})
        p = replace(
            self.p, instances=[*self.p.instances, Instance("large", larger, 60)]
        )
        info = adaptive.scale_notes(p)
        self.assertIn('"input.groups": 75', info)
        self.assertIn('"input.groups[].entries": 19', info)
        self.assertIn(str(probes.MAX_SOLUTION_BYTES), info)
        self.assertNotIn("secret-value", info)
        self.assertEqual(adaptive.diagnosis("failed (too_large)"), "serialization")

    def test_scoring_arithmetic_reaches_all_roles_without_executing_checker(self):
        self.p.checker.write_text(
            "raise RuntimeError('not executed')\n"
            "total_cost += price * quantity\n"
            "unrelated = 'ignored'\n"
        )
        self.generate()
        for call in self.ask.call_args_list:
            self.assertIn("price * quantity", call.args[1])
            self.assertNotIn("not executed", call.args[1])
            self.assertNotIn("unrelated =", call.args[1])

    def test_numbered_checker_rules_reach_all_roles_even_without_arithmetic(self):
        self.p.checker.write_text(
            '"""Public checks\n'
            "  Constraint 1: avoid repeated tasks\n"
            "  Constraint 2: optional unused bound\n"
            "  Constraint 31 (a): no reverse transition\n"
            '"""\n'
            "raise ValueError('never execute this file')\n"
            "record('Constraint 1: duplicate')\n"
            "record(f'Constraint 31: forbidden edge {edge}')\n"
            "record('Constraint 20: no heading')\n"
        )
        self.generate()
        for call in self.ask.call_args_list:
            text = call.args[1]
            self.assertIn("avoid repeated tasks", text)
            self.assertIn("no reverse transition", text)
            self.assertNotIn("optional unused bound", text)
            self.assertNotIn("forbidden edge", text)
            self.assertNotIn("never execute", text)

    def test_diagnosis_distinguishes_construction_from_python_errors(self):
        for message in (
            "No complete feasible selection found",
            "No verified exact partition was found within the budget",
            "No verified complete crew assignment found within the budget",
            "No complete verified assignment was established",
        ):
            self.assertEqual(
                adaptive.diagnosis("crash ValueError: " + message), "feasibility"
            )
        self.assertEqual(adaptive.diagnosis("crash KeyError"), "execution")
        self.assertEqual(
            adaptive.diagnosis("Unsupported import. The loader handles JSON."), "source"
        )

    def test_enforces_metered_astra_on_real_transport(self):
        with patch("harness.httpx.Client") as client:
            for model, url in [
                ("other", ENV["FRONTIEROR_MODEL_URL"]),
                ("gpt-6.3-astra", "http://localhost:8888"),
            ]:
                with (
                    self.assertRaises(Rejected),
                    patch.dict(os.environ, FRONTIEROR_MODEL_URL=url),
                ):
                    REAL_ASK(model, "fixture")
            client.assert_not_called()

    def test_non_docker_stops_before_asking(self):
        self.runner.docker = False
        with self.assertRaises(Rejected):
            self.generate()
        self.ask.assert_not_called()

    def test_bad_plan_gets_bounded_repair(self):
        self.ask.side_effect = [json.dumps(PLAN | {"direction": "minimize"}), *FIXTURES]
        self.assertEqual(self.generate(repairs=1), executable(BEST))
        self.assertIn(
            "Incorrect optimization direction", self.ask.call_args_list[1].args[1]
        )

    def test_retryable_helper_outage_reuses_same_prompt(self):
        self.ask.side_effect = [harness.ModelUnavailable("temporary"), *FIXTURES]
        self.assertEqual(self.generate(repairs=1), executable(BEST))
        self.assertEqual(self.ask.call_args_list[0], self.ask.call_args_list[1])

    def test_rate_limit_on_helper_stops_immediately(self):
        self.ask.side_effect = harness.ModelUnavailable("rate limited", retry=False)
        with self.assertRaises(harness.ModelUnavailable):
            self.generate(repairs=1)
        self.assertEqual(self.ask.call_count, 1)

    def test_modified_input_stops_before_selection(self):
        def change(algorithm, problem, instance, keep):
            result = self.run_candidate(algorithm, problem, instance, keep)
            if instance.name == "synthetic-train-tiny":
                instance.path.write_text("{}")
            return result

        self.runner.run.side_effect = change
        with self.assertRaisesRegex(VerificationUnavailable, "input changed"):
            self.generate()
        self.assertEqual(self.ask.call_count, 4)

    def test_all_requests_share_cap_and_partial_search_can_finish(self):
        self.assertEqual(self.generate(iterations=4, max_calls=4), executable(FIRST))
        self.assertEqual(self.ask.call_count, 4)
        self.assertTrue(list(self.root.rglob("budget-stop.json")))

    def test_duplicate_cases_block_generation(self):
        def duplicate(folder, code, payload, image):
            return self.helper(folder, code, {"seed": 8}, image)

        self.helpers.side_effect = duplicate
        with self.assertRaisesRegex(Rejected, "Repeated input"):
            self.generate()
        self.assertEqual(self.ask.call_count, 2)

    def test_checker_outage_is_never_solver_feedback(self):
        self.checker.side_effect = [Verdict("infeasible", "Checker exited with code 1")]
        with self.assertRaises(VerificationUnavailable):
            self.generate(repairs=1)
        self.assertEqual(self.ask.call_count, 2)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_checker_must_return_explicit_negative_verdict(self):
        def broken(*args, **kwargs):
            if args[3].name == "invalid.json":
                return Verdict("infeasible", "missing verdict")
            return self.verdict(*args, **kwargs)

        self.checker.side_effect = broken
        with self.assertRaises(VerificationUnavailable):
            self.generate()

    def test_generator_repair_gets_checker_diagnostic(self):
        def reject_once(*args, **kwargs):
            if self.checker.call_count == 1:
                return Verdict("infeasible", "missing assignment")
            return self.verdict(*args, **kwargs)

        self.checker.side_effect = reject_once
        self.ask.side_effect = [FIXTURES[0], GENERATOR, *FIXTURES[1:]]
        self.assertEqual(self.generate(repairs=1), executable(BEST))
        self.assertIn("missing assignment", self.ask.call_args_list[2].args[1])
        for call in self.ask.call_args_list[3:]:
            self.assertNotIn("missing assignment", call.args[1])

    def test_checker_must_reject_invalid_probe(self):
        self.checker.side_effect = lambda *a, **k: Verdict(
            "ok", "ok", json.loads(a[3].read_bytes())["x"]
        )
        with self.assertRaisesRegex(Rejected, "negative probe"):
            self.generate()
        self.assertEqual(self.ask.call_count, 2)

    def test_validator_cannot_accept_everything(self):
        def accept(folder, code, payload, image):
            answer = self.helper(folder, code, payload, image)
            if code == VALIDATOR:
                answer["violations"] = []
            return answer

        self.helpers.side_effect = accept
        with self.assertRaisesRegex(Rejected, "disagrees"):
            self.generate()
        self.assertEqual(self.ask.call_count, 3)

    def test_validator_drift_stops_selection(self):
        def drift(folder, code, payload, image):
            answer = self.helper(folder, code, payload, image)
            if code == VALIDATOR and "independent" in folder.parts:
                answer["objective_value"] = -4
            return answer

        self.helpers.side_effect = drift
        with self.assertRaises(VerificationUnavailable):
            self.generate(repairs=1)
        self.assertEqual(self.ask.call_count, 4)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_blind_failure_stops_without_reselection(self):
        def fail(algorithm, problem, instance, keep):
            r = self.run_candidate(algorithm, problem, instance, keep)
            return replace(r, status="timeout") if "blind" in instance.name else r

        self.runner.run.side_effect = fail
        with self.assertRaisesRegex(Rejected, "blind"):
            self.generate()
        self.assertEqual(self.ask.call_count, 5)
        self.assertFalse(self.tools.algorithm_folder.exists())

    def test_incumbent_retained_on_regression(self):
        self.generate()
        old = (self.tools.runs_dir / "verified.json").read_bytes()
        self.ask.side_effect = FIXTURES[:-1]
        self.assertEqual(self.generate(seeds=1), executable(BEST))
        self.assertEqual((self.tools.runs_dir / "verified.json").read_bytes(), old)

    def test_stalled_search_switches_family_then_stops(self):
        self.ask.side_effect = [
            *FIXTURES,
            "# v3\n" + BEST,
            "# v4\n" + BEST,
            "# v5\n" + BEST,
        ]
        self.generate(iterations=6)
        schedule = json.loads(next(self.root.rglob("schedule.json")).read_bytes())
        self.assertEqual(
            [x["action"] for x in schedule],
            ["explore", "explore", "improve", "improve", "explore"],
        )
        self.assertEqual(schedule[-1]["family"], 2)
        self.assertIn("stop", schedule[-1])
        self.assertIn(BEST, self.ask.call_args_list[5].args[1])

    def test_optional_sampler_only_when_selected(self):
        self.sample.side_effect = lambda pop, *_: next(iter(pop.values()))
        self.generate(seeds=1, iterations=1, controller="openevolve")
        self.sample.assert_called_once()

    def test_paired_selection_needs_both_repeats(self):
        def row(v):
            return {"c": {"limit": 10, "objective": v, "seconds": 1}}

        results = {"old": [row(10), row(10)], "new": [row(17), row(9)]}
        self.assertEqual(adaptive.paired_winner(results, "maximize", "old")[0], "old")
        results["new"].pop()
        with self.assertRaises(VerificationUnavailable):
            adaptive.paired_winner(results, "maximize")

    def test_diagnoses_and_repairs_failed_training(self):
        def fail(algorithm, problem, instance, keep):
            r = self.run_candidate(algorithm, problem, instance, keep)
            return replace(r, status="infeasible") if r.objective == 1 else r

        self.runner.run.side_effect = fail
        self.assertEqual(self.generate(seeds=1, repairs=1), executable(BEST))
        self.assertIn("feasibility", self.ask.call_args.args[1])

    def test_shortlist_preserves_only_distinct_tied_families(self):
        families = dict(zip("abcdefg", [0, 1, 0, 2, 2, 3, 4]))
        training = {
            k: {
                "case": {"objective": 11 if k == "g" else 10, "limit": 10, "seconds": i}
            }
            for i, k in enumerate(families)
        }
        self.assertEqual(
            harness.shortlist(families, training, "minimize", 3, families=families),
            list("abcdf"),
        )
        self.assertEqual(
            harness.shortlist(families, training, "minimize", 3), list("abc")
        )

    def test_construction_failures_change_future_designs_without_log_leakage(self):
        def fail(algorithm, problem, instance, keep):
            r = self.run_candidate(algorithm, problem, instance, keep)
            if r.objective == 1:
                if instance.name.endswith("stress"):
                    return replace(
                        r, status="crash", log="PRIVATE-LOG No feasible assignment"
                    )
                if instance.name.endswith("random"):
                    return replace(r, wall_s=r.time_limit_s + 0.1)
            return r

        self.runner.run.side_effect = fail
        self.ask.side_effect = [
            *FIXTURES[:4],
            FIRST + "\n# repair",
            FIRST + "\n# second",
            FIRST + "\n# retry",
            BEST,
        ]
        self.assertEqual(self.generate(seeds=3, repairs=1), executable(BEST))
        repair = self.ask.call_args_list[4].args[1]
        self.assertIn("PRIVATE-LOG", repair)
        self.assertIn("time budget", repair)
        self.assertIn("synthetic-train-stress", repair)
        self.assertIn("synthetic-train-random", repair)
        last = self.ask.call_args.args[1]
        self.assertIn(FIRST, last)
        self.assertNotIn(FIRST, self.ask.call_args_list[5].args[1])
        self.assertIn('"passed": 4', last)
        (schedule,) = self.root.rglob("schedule.json")
        steps = json.loads(schedule.read_bytes())
        self.assertEqual(steps[-1]["action"], "repair")
        self.assertEqual(steps[-1]["parent"], harness.digest(FIRST.encode()))
        shortlist = json.loads(schedule.with_name("shortlist.json").read_bytes())
        self.assertEqual(shortlist["candidates"], [harness.digest(BEST.encode())])
        self.assertIn("Feasibility only", last)
        self.assertNotIn("PRIVATE-LOG", last)
        self.assertNotIn("synthetic-blind", last)
        self.assertNotIn("synthetic-select", last)
        self.assertEqual(self.cases.count("public"), 2)
        (evidence,) = self.root.rglob("training-failures.json")
        records = json.loads(evidence.read_bytes())
        self.assertEqual({r["diagnosis"] for r in records}, {"feasibility", "runtime"})
        self.assertTrue(
            all(r["families"] == [0, 1] and r["count"] == 4 for r in records)
        )

    def test_repair_keeps_stronger_partial_design_only_on_shared_failures(self):
        study = adaptive.Study(self.p, self.image, self.root, BUDGET, self.ask)
        cases = [replace(self.p.instances[0], name=name) for name in ("a", "b", "c")]
        study.train_sizes = {c.name: 1 for c in cases}

        def record(family, code, names):
            failures = [
                InstanceResult(name, "timeout", "", 10, 10, None) for name in names
            ]
            study.remember_failures(failures, "construction", family, code, cases)

        record(0, "zero", "abc")
        self.assertIsNone(study.repair_seed)
        study.training_failures.clear()
        record(0, "weaker", "ab")
        record(1, "stronger", "c")
        self.assertIsNone(study.repair_reference())
        record(2, "latest", "ac")
        self.assertEqual(study.repair_reference()["code"], "stronger")

    def test_docker_failure_blocks_repair_across_entire_batch(self):
        def fail(algorithm, problem, instance, keep):
            r = self.run_candidate(algorithm, problem, instance, keep)
            return replace(
                r,
                status="crash",
                message="Exited with code 125"
                if instance.name.endswith("stress")
                else "Exited with code 1",
            )

        self.runner.run.side_effect = fail
        with self.assertRaises(VerificationUnavailable):
            self.generate(repairs=1)
        self.assertEqual(self.ask.call_count, 4)
        self.assertFalse(list(self.root.rglob("training-failures.json")))


if __name__ == "__main__":
    smoke()
