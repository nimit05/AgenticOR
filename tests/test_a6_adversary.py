"""A6 (adversarial instance generator), the knob contract of fora.instances, schema coverage and the sealed
stress sets, on the toy knapsack fixture with scripted model replies (offline; generated code runs in the
algorithm environment).

Plan task 3: A6's analysis describes the dimensions (by path, independence, coupling, realistic ranges) and the
non-count indicators; contract 2 carries knobs["dimensions"] and DIMENSIONS; an expensive or unmeasured witness check
runs twice (the higher reading counts, differing verdicts drop the case as a defective test), including the
previously observed high-memory Nagy witness (live records only)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import coverage, docker_gate, engine, instances, llm
from fora import problem as problems
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import OK, STRESS, TIMEOUT, TRAIN, Case, Kit, Report, RunResult
from tests.support import Script, as_json, fenced, make_ctx, toy_problem

# Contract 2: every axis changes the instance; the planted selection is the witness.
KNOB_GEN = '''
import random
SIZE_MAX = 4.0

def generate(seed, knobs):
    rng = random.Random(seed)
    n = max(4, round(60 * knobs["size"]))
    items = [{"id": i, "weight": rng.randint(8, 40), "value": rng.randint(12, 99)} for i in range(n)]
    share = 2 + int(6 * (1 - knobs["density"]))
    chosen = [it["id"] for it in items[: max(1, n // share)]]
    load = sum(items[i]["weight"] for i in chosen)
    capacity = load + int((1.0 - knobs["tightness"]) * load)
    value = sum(items[i]["value"] for i in chosen)
    return {"instance": {"capacity": capacity, "items": items},
            "witness": {"objective_value": float(value), "chosen": chosen},
            "measures": {"items": n, "slack": round(1.0 - knobs["tightness"], 3)}}
'''
NO_WITNESS = KNOB_GEN.replace('"witness": {"objective_value": float(value), "chosen": chosen}', '"witness": None')
IGNORES_SIZE = KNOB_GEN.replace('n = max(4, round(60 * knobs["size"]))', "n = 8")
SCALE_ONLY = '''
import random

def generate(seed, scale):
    rng = random.Random(seed)
    n = max(4, round(60 * scale))
    items = [{"id": i, "weight": rng.randint(8, 40), "value": rng.randint(12, 99)} for i in range(n)]
    return {"instance": {"capacity": 300, "items": items}, "witness": None}
'''
DETECTOR = '''
def detect(instance):
    items = instance.get("items") or []
    total = sum(it.get("weight", 0) for it in items)
    return {"F1": bool(items) and instance.get("capacity", 0) < total, "F2": len(items) > 100}
'''
ANALYSIS = as_json({"features": [
    {"id": "F1", "kind": "constraint_family", "text": "capacity binding: below the total weight", "required": True},
    {"id": "F2", "kind": "structural_variation", "text": "more than 100 items", "required": False}],
    "realistic_size": "knapsacks with thousands of items", "axes": {"density": "items per selection"}}) \
    + "\n\n" + fenced(DETECTOR)
# The incumbent fails on large instances only: the adversarial loop must find that out from outcomes alone.
FRAGILE = '''
def solve(instance, time_limit_s):
    if len(instance["items"]) > 150:
        raise RuntimeError("too many items for this solver")
    items = sorted(instance["items"], key=lambda it: it["value"] / it["weight"], reverse=True)
    left, chosen, value = instance["capacity"], [], 0
    for it in items:
        if it["weight"] <= left:
            chosen.append(it["id"])
            left -= it["weight"]
            value += it["value"]
    return {"objective_value": float(value), "chosen": chosen}
'''
QUICK = {"minutes": 3, "rounds": 1, "probes": 2, "keep": 2, "gap": 0.1, "repairs": 0}
TRAIN_KNOBS = [{"size": 0.0, "density": 0.5, "tightness": 0.5, "hardness": 0.3, "features": "all"},
               {"size": 0.5, "density": 0.9, "tightness": 1.0, "hardness": 0.6, "features": "all"}]
HOLDOUT_KNOBS = [{"size": 0.2, "density": 0.6, "tightness": 0.8, "hardness": 0.5, "features": "all"}]


def optional_problem(folder: Path):
    """The toy fixture with an optional `bonus` block in the schema that every public instance leaves null."""
    shutil.copytree(toy_problem().root, folder)
    meta = json.loads((folder / "problem.json").read_text())
    schema = json.loads(meta["instance_schema"])
    schema["bonus"] = {"threshold": "<int> optional: total weight needed for the bonus", "amount": "<int> bonus value"}
    meta["instance_schema"] = json.dumps(schema)
    (folder / "problem.json").write_text(json.dumps(meta))
    for path in (folder / "instances").glob("*_instance*.json"):
        data = json.loads(path.read_text())
        data["bonus"] = None
        path.write_text(json.dumps(data))
    return problems.load(folder)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-a6-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(llm.set_responder, None)
        self.problem = toy_problem()

    def ctx(self, replies=None, adversary=None, **data):
        self.fake = Script(replies or {})
        settings = {"adversary": adversary or QUICK, "train": TRAIN_KNOBS, "a6_holdout": HOLDOUT_KNOBS} | data
        return make_ctx(self.fake, tmp=self.tmp / "run", overrides={"data": settings})

    def prompts(self, role: str) -> list[str]:
        return [m[-1]["content"] for r, m, _ in self.fake.requests if r.startswith(role)]


class KnobContractTest(Base):
    def test_levels_map_to_size_max_and_are_recorded(self):
        ctx = self.ctx()
        cases, found = instances.generate(self.problem, KNOB_GEN, ctx, kind=TRAIN, out_dir=self.tmp / "out", seed=7,
                                          knobs=[{"size": 0.0}, {"size": 1.0, "tightness": 1.0}], prefix="train")
        self.assertEqual(found, [])
        self.assertEqual([c.name for c in cases], ["train-k0-7", "train-k1-8"])
        sizes = [len(json.loads(Path(c.path).read_text())["items"]) for c in cases]
        self.assertEqual(sizes, [60, 240])  # level 1.0 -> SIZE_MAX = 4 x the largest public instance
        records = instances.records(self.tmp / "out")
        self.assertEqual(records["train-k1-8"]["knobs"]["size"], 4.0)
        self.assertEqual(records["train-k1-8"]["knobs"]["tightness"], 1.0)
        self.assertEqual(records["train-k1-8"]["measures"], {"items": 240, "slack": 0.0})
        self.assertTrue(all(c.expected and c.expected["feasible"] for c in cases))  # witnesses checked
        self.assertTrue(records["train-k0-7"]["witness"])

    def test_missing_witness_and_ignored_size_are_problems(self):
        ctx = self.ctx()
        cases, found = instances.generate(self.problem, NO_WITNESS, ctx, kind=TRAIN, out_dir=self.tmp / "a", seed=1,
                                          knobs=[{"size": 0.0}])
        self.assertEqual(len(cases), 1)
        self.assertIsNone(cases[0].expected)  # feasibility unknown
        self.assertIn("no witness was returned", found[0])
        cases, found = instances.generate(self.problem, IGNORES_SIZE, ctx, kind=TRAIN, out_dir=self.tmp / "b", seed=1,
                                          knobs=[{"size": 1.0}])
        self.assertTrue(any("grow the main dimensions" in p for p in found))

    def test_case_whose_witness_exceeds_the_solution_limit_is_dropped(self):
        ctx = self.ctx()
        from unittest import mock
        with mock.patch.object(engine, "MAX_SOLUTION_BYTES", 200):
            cases, found = instances.generate(self.problem, KNOB_GEN, ctx, kind=TRAIN, out_dir=self.tmp / "w", seed=2,
                                              knobs=[{"size": 0.0, "density": 0.0}, {"size": 1.0, "density": 1.0}])
        self.assertEqual(len(cases), 1)  # the larger witness no longer fits
        self.assertTrue(any("above the 0 MB solution limit" in p for p in found))

    def test_scale_only_generator_gets_the_multiplier(self):
        ctx = self.ctx()
        cases, _ = instances.generate(self.problem, SCALE_ONLY, ctx, kind=STRESS, out_dir=self.tmp / "c", seed=3,
                                      knobs=[{"size": 1.0}])
        self.assertEqual(len(json.loads(Path(cases[0].path).read_text())["items"]), 240)  # default SIZE_MAX 4

    def test_knob_prompt_names_axes_features_and_witness(self):
        ctx = self.ctx({"a6": [fenced(KNOB_GEN)]})
        code = instances.write_generator(self.problem, ctx, role="a6", purpose="training", knobs=True,
                                         features="- S1: `bonus` filled", guidance="- density: items per selection")
        self.assertEqual(code.strip(), KNOB_GEN.strip())
        prompt = self.prompts("a6")[0]
        for text in ("SIZE_MAX", 'knobs["density"]', 'knobs["tightness"]', 'knobs["hardness"]', "- S1: `bonus` filled",
                     "items per selection", "Build a feasible solution FIRST"):
            self.assertIn(text, prompt)


class CoverageTest(Base):
    def test_schema_feature_from_null_optional_block_and_gap(self):
        problem = optional_problem(self.tmp / "opt")
        features = coverage.schema_features(problem)
        self.assertEqual([(f["id"], f["path"], f["mode"]) for f in features], [("S1", "bonus", "present")])
        self.assertIn("threshold", features[0]["text"])
        ctx = self.ctx()
        plain = Case("plain", problem.public[0].path, 5, TRAIN)
        report = coverage.report(problem, ctx, {"train": [plain]})
        self.assertEqual([(g["dataset"], g["feature"]) for g in report["gaps"]], [("train", "S1")])
        data = json.loads(Path(problem.public[0].path).read_text()) | {"bonus": {"threshold": 10, "amount": 5}}
        filled = self.tmp / "filled.json"
        filled.write_text(json.dumps(data))
        report = coverage.report(problem, ctx, {"train": [plain, Case("sealed-zq7", str(filled), 5, TRAIN)]})
        self.assertEqual(report["gaps"], [])
        self.assertEqual(report["datasets"]["train"]["features"], {"S1": 1})
        self.assertEqual(report["datasets"]["public"]["features"], {"S1": 0})
        saved = json.loads((ctx.run_dir / "coverage.json").read_text())
        self.assertNotIn("sealed-zq7", json.dumps(saved))  # counts only, never case names

    def test_a5_structure_check_accepts_a_filled_optional_block(self):
        problem = optional_problem(self.tmp / "opt")
        signatures = a5._compute_signatures(problem)
        data = json.loads(Path(problem.public[0].path).read_text()) | {"bonus": {"threshold": 10, "amount": 5}}
        self.assertTrue(a5._same_structure(data, signatures))
        self.assertFalse(a5._same_structure({"capacity": 3}, signatures))


class AnalysisAndBuildTest(Base):
    def test_analysis_build_and_adversarial_loop(self):
        replies = {"a6:analysis": [ANALYSIS], "a6:adversary": [as_json({
            "probes": [{"size": 1.0, "density": 1.0, "tightness": 1.0, "hardness": 1.0, "features": "all"}],
            "why": "large instances crash it"})], "a6": [fenced(KNOB_GEN)]}
        ctx = self.ctx(replies)
        built = a6.build(self.problem, ctx, out_dir=ctx.run_dir / "cases", seed=5, incumbent=engine.compose(FRAGILE))
        spec = built["spec"]
        self.assertEqual([f["id"] for f in spec.features], ["F1", "F2"])
        self.assertTrue((ctx.run_dir / "cases" / "a6" / "detector.py").is_file())
        train, holdout = built["train"], built["holdout"]
        self.assertEqual([c.name for c in train], [f"train-k0-{10_000_005}", f"train-k1-{10_000_006}"])
        self.assertEqual([c.name for c in holdout], [f"holdout-k0-{20_000_005}"])
        self.assertTrue(all((c.expected or {}).get("feasible") for c in train + holdout))
        # dataset hygiene: A6 makes no scored case; its holdout and twins are training data (A2-A4 diagnostics)
        self.assertEqual(built["validation"], [])
        self.assertTrue(all(c.kind == TRAIN for c in train + holdout))
        self.assertTrue(all((c.expected or {}).get("checker_seconds") is not None for c in train + holdout))
        adversarial = built["adversarial"]
        defeats = [r for r in adversarial["rows"] if r["defeat"]]
        self.assertTrue(defeats and all(r["status"] != OK for r in defeats))
        self.assertTrue(all(r["axis"] in ("size", "all", "a6") for r in defeats))  # only large instances crash it
        self.assertEqual(len(adversarial["train"]), 2)
        self.assertTrue(all(c.name.startswith("adv-train-") and c.kind == TRAIN for c in adversarial["train"]))
        self.assertTrue(adversarial["twins"])
        self.assertTrue(all(c.name.startswith("adv-twin-") and c.kind == TRAIN for c in adversarial["twins"]))
        self.assertEqual(adversarial["validation"], [])
        names = [c.name for c in train + holdout + adversarial["train"] + adversarial["twins"]]
        self.assertEqual(len(names), len(set(names)))
        # Bounded: one analysis, one generator, one adversarial round (rounds = 1)
        self.assertEqual(ctx.budget.used.get("a6"), 3)
        # A6 sees outcomes and its own generator, never the solver's code
        round_prompt = self.prompts("a6:adversary")[0]
        self.assertIn("| crash |", round_prompt.replace("| crash | None", "| crash |"))
        self.assertNotIn("too many items for this solver", round_prompt.split("## Your generator")[0])
        self.assertNotIn("def solve", round_prompt)
        record = json.loads((ctx.run_dir / "cases" / "adversarial" / "adversarial.json").read_text())
        self.assertEqual(record["calls"], 1)
        records = built["records"]
        self.assertIn(train[1].name, records)
        self.assertEqual(records[train[1].name]["knobs"]["tightness"], 1.0)

    def test_loop_minutes_bound_the_rounds_and_their_model_calls(self):
        ctx = self.ctx({"a6:adversary": [as_json({"probes": [{"size": 1.0}], "why": "x"})]},
                       adversary=QUICK | {"minutes": 0.5})
        spec = a6.Spec(features=[])
        start = __import__("time").time()
        out = a6.challenge(self.problem, ctx, spec, KNOB_GEN, engine.compose(FRAGILE), out_dir=self.tmp / "adv", seed=1)
        self.assertLess(__import__("time").time() - start, 60)
        self.assertEqual(ctx.budget.used.get("a6", 0), 0)  # no time for a guided round: no A6 call
        self.assertIn("not enough time left", " ".join(out["notes"]))
        self.assertTrue(all(r["round"] == 0 for r in out["rows"]))

    def test_outcomes_during_a_host_sleep_are_not_defeats(self):
        from unittest import mock
        ctx = self.ctx(adversary=QUICK | {"rounds": 0})
        with mock.patch.object(a6, "_slept", return_value=900.0):
            out = a6.challenge(self.problem, ctx, a6.Spec(features=[]), KNOB_GEN, engine.compose(FRAGILE),
                               out_dir=self.tmp / "adv", seed=1)
        self.assertTrue(out["rows"] and all(r["defeat"] is None and r["suspect"] for r in out["rows"]))
        self.assertEqual(out["train"], [])
        self.assertIn("the host slept 900 s", " ".join(out["notes"]))

    def test_analysis_failure_falls_back_to_schema_features(self):
        ctx = self.ctx({"a6:analysis": ["no idea", "still no idea"]})
        spec = a6.analyse(optional_problem(self.tmp / "opt"), ctx, out_dir=self.tmp / "spec")
        self.assertEqual([f["id"] for f in spec.features], ["S1"])
        self.assertIn("schema features only", spec.notes[0])

    def test_unwitnessed_probe_is_never_a_defeat(self):
        case = Case("x", self.problem.public[0].path, 5, "adversarial", expected=None)
        crashed = RunResult("x", "adversarial", "crash", "boom", None, None, 1.0, 5)
        self.assertIsNone(a6.classify(self.problem, case, crashed, 0.1)["defeat"])
        known = Case("y", self.problem.public[0].path, 5, "adversarial",
                     expected={"feasible": True, "witness_objective": 100.0})
        self.assertEqual(a6.classify(self.problem, known, crashed, 0.1)["defeat"], "empty")  # no solution at all
        slow = RunResult("y", "adversarial", TIMEOUT, "late", None, None, 5.0, 5)
        self.assertEqual(a6.classify(self.problem, known, slow, 0.1)["defeat"], "timeout")
        weak = RunResult("y", "adversarial", OK, "feasible", 80.0, 80.0, 1.0, 5, solution=None)
        self.assertEqual(a6.classify(self.problem, known, weak, 0.1)["defeat"], "empty")  # maximize: 80 vs 100
        good = Case("z", self.problem.public[0].path, 5, "adversarial", expected={"feasible": True, "witness_objective": 85.0})
        solution = self.tmp / "sol.json"
        solution.write_text(json.dumps({"objective_value": 80.0, "chosen": [1, 2]}))
        close = RunResult("z", "adversarial", OK, "feasible", 80.0, 80.0, 1.0, 5, solution=str(solution))
        self.assertIsNone(a6.classify(self.problem, good, close, 0.1)["defeat"])  # within 10% of the witness


NAGY_RECORD = (Path(__file__).resolve().parent.parent.parent / "AgenticOR-five" / "runs" / "nagy2015" / "20261222-025215"
               / "opus-author" / "a5_private" / "suites" / "adversarial" / "draw-0" / "records.json")
DIM_ANALYSIS = as_json({"features": [
    {"id": "F1", "kind": "constraint_family", "text": "capacity binding: below the total weight", "required": True}],
    "realistic_size": "thousands of items", "axes": {},
    "dimensions": [{"path": "items[]", "text": "items", "independent": True, "coupled_with": [], "range": [4, 5000]},
                   {"path": "", "text": "no path: dropped"}, "not a dict"],
    "indicators": {"workload": "total weight against capacity", "slack": "capacity minus the witness's weight",
                   "unknown": "dropped"}}) + "\n\n" + fenced(DETECTOR)


def reading(status=OK, seconds=1.0, peak=50.0, objective=5.0):
    return {"status": status, "message": "feasible" if status == OK else "Infeasible: x", "objective": objective,
            "seconds": seconds, "peak_mb": peak, "timed_out": False, "memory_killed": False, "monitored": True}


class DimensionAnalysisTest(Base):
    def test_analysis_records_dimensions_and_indicators(self):
        ctx = self.ctx({"a6:analysis": [DIM_ANALYSIS]})
        spec = a6.analyse(self.problem, ctx, out_dir=self.tmp / "spec")
        self.assertEqual(spec.dimensions, [{"path": "items[]", "text": "items", "independent": True,
                                            "coupled_with": [], "range": [4, 5000]}])
        self.assertEqual(spec.indicators, {"workload": "total weight against capacity",
                                           "slack": "capacity minus the witness's weight"})
        prompt = self.prompts("a6:analysis")[0]
        self.assertIn("items[] (60)", prompt)  # the public instances' dimensions, by path
        self.assertIn("INDEPENDENT", prompt)
        self.assertIn("dimension items[]: items (independent, realistic range [4, 5000])", spec.guidance())
        self.assertIn("- workload: total weight against capacity", spec.guidance())
        saved = a6.load_spec(self.tmp / "spec")
        self.assertEqual((saved.dimensions, saved.indicators), (spec.dimensions, spec.indicators))
        old = self.tmp / "old"  # a spec written before plan task 3 still loads
        old.mkdir()
        (old / "spec.json").write_text(json.dumps({"features": [], "detector": "", "axes": {}}))
        self.assertEqual((a6.load_spec(old).dimensions, a6.load_spec(old).indicators), ([], {}))

    def test_the_knob_prompt_and_runner_carry_dimension_requests(self):
        ctx = self.ctx({"a6": [fenced(KNOB_GEN)]})
        instances.write_generator(self.problem, ctx, role="a6", purpose="training", knobs=True)
        prompt = self.prompts("a6")[0]
        self.assertIn('knobs.get("dimensions")', prompt)
        self.assertIn("items[] (60)", prompt)
        self.assertIn("DIMENSIONS", prompt)
        honours = KNOB_GEN.replace('n = max(4, round(60 * knobs["size"]))',
                                   'n = int((knobs.get("dimensions") or {}).get("items[]", max(4, round(60 * knobs["size"]))))')
        honours = "DIMENSIONS = {'items[]': 'items'}\n" + honours
        cases, found = instances.generate(self.problem, honours, ctx, kind=TRAIN, out_dir=self.tmp / "d", seed=3,
                                          knobs=[{"size": 1.0, "dimensions": {"items[]": 77, "bad": "x"}}])
        self.assertEqual(found, [])
        record = instances.records(self.tmp / "d")[cases[0].name]
        self.assertEqual(record["knobs"]["dimensions"], {"items[]": 77})
        self.assertEqual(record["dims"], {"items[]": 77})
        self.assertEqual(record["declared"], ["items[]"])
        self.assertIn("dimensions={items[]: 77}", instances._show(instances._levels({"dimensions": {"items[]": 77}})))


class WitnessRecheckTest(Base):
    def check(self, *readings_):
        ctx = self.ctx()
        out = self.tmp / "w"
        witness = self.tmp / "witness.json"
        witness.write_text(json.dumps({"objective_value": 5.0, "chosen": [0]}))
        found = iter(readings_)
        with mock.patch.object(instances, "timed_check", side_effect=lambda *a, **k: next(found)) as timed:
            result = instances._check_witness(self.problem, ctx, Path(self.problem.public[0].path), witness, out, "c",
                                              None, (120.0, 4096.0))
        return result, timed

    def test_a_cheap_check_runs_once(self):
        (expected, why, cost), timed = self.check(reading())
        self.assertEqual(timed.call_count, 1)
        self.assertTrue(expected["feasible"])
        self.assertNotIn("rechecked", cost)
        self.assertEqual(timed.call_args.kwargs["memory_mb"], 4097.0)  # the check is bounded by the allowance

    def test_an_expensive_check_is_confirmed_and_the_higher_reading_counts(self):
        (expected, why, cost), timed = self.check(reading(seconds=70.0, peak=900.0), reading(seconds=50.0, peak=2600.0))
        self.assertEqual(timed.call_count, 2)
        self.assertEqual((expected["checker_seconds"], expected["checker_mb"]), (70.0, 2600.0))
        self.assertEqual(len(cost["rechecked"]), 2)

    def test_an_unmeasured_check_is_rechecked_and_stays_unknown(self):
        (expected, why, cost), timed = self.check(reading(peak=None), reading(peak=None))
        self.assertEqual(timed.call_count, 2)
        self.assertTrue(expected["feasible"])
        self.assertIsNone(expected["checker_mb"])  # unknown, never 0
        self.assertEqual(cost["memory"], "unknown")

    def test_differing_verdicts_make_a_defective_test(self):
        (expected, why, cost), _ = self.check(reading(seconds=80.0), reading(status="infeasible", seconds=80.0))
        self.assertIsNone(expected)
        self.assertEqual(cost["unstable"], "ok then infeasible")

    def test_a_recheck_past_the_allowance_drops_the_case(self):
        (expected, why, cost), _ = self.check(reading(seconds=100.0), reading(seconds=125.0))
        self.assertIsNone(expected)
        self.assertTrue(cost["too_costly"])

    def test_generation_drops_an_unstable_witness_with_its_diagnostics(self):
        ctx = self.ctx()
        found = iter([reading(seconds=80.0, objective=None), reading(status="infeasible", seconds=80.0)])
        with mock.patch.object(instances, "timed_check", side_effect=lambda *a, **k: next(found)):
            cases, problems_ = instances.generate(self.problem, KNOB_GEN, ctx, kind=TRAIN, out_dir=self.tmp / "u",
                                                  seed=4, knobs=[{"size": 0.0}])
        self.assertEqual(cases, [])
        self.assertTrue(any("defective test" in p for p in problems_))
        dropped = instances.rejections(self.tmp / "u")[f"{TRAIN}-k0-4"]
        self.assertIn("different verdicts", dropped["reason"])
        self.assertEqual(len(dropped["rechecked"]), 2)
        self.assertEqual(dropped["dims"], {"items[]": 60})

    def test_the_rule_flags_expensive_and_unknown_costs_only(self):
        allowance = (120.0, 4096.0)
        self.assertFalse(instances.expensive({"checker_seconds": 0.04, "checker_mb": 19.4}, allowance))
        self.assertTrue(instances.expensive({"checker_seconds": 61.0, "checker_mb": 19.4}, allowance))
        self.assertTrue(instances.expensive({"checker_seconds": 1.0, "checker_mb": 2100.0}, allowance))
        self.assertTrue(instances.expensive({"checker_seconds": 1.0, "checker_mb": None}, allowance))

    @unittest.skipUnless(NAGY_RECORD.is_file(), "the live Nagy suite records are not available")
    def test_the_previously_observed_high_memory_nagy_witness_is_rechecked(self):
        record = json.loads(NAGY_RECORD.read_text())["hard-k0-90096621"]
        self.assertGreater(record["checker_mb"], 2500)  # 2,850 MB of the checker's 4,096 MB on one witness
        self.assertTrue(instances.expensive(record, instances.checker_allowance(self.ctx())))


class FeasibilityUnknownTest(Base):
    def test_a5_never_counts_a_failure_on_an_unwitnessed_generated_case_as_a_defect(self):
        crash = RunResult("g", STRESS, "crash", "Exited with code 1: boom", None, None, 1.0, 5)
        unknown = Case("g", self.problem.public[0].path, 5, STRESS, expected=None)
        _, issues = a5._classify(crash, unknown, None, "maximize", "A2", False)
        self.assertEqual([(i.kind, i.blocking) for i in issues], [("unverified", False)])
        self.assertEqual(a5._decide(issues), "PASS")
        known = Case("g", self.problem.public[0].path, 5, STRESS, expected={"feasible": True})
        _, issues = a5._classify(crash, known, None, "maximize", "A2", False)
        self.assertEqual([i.kind for i in issues], ["defect"])
        self.assertEqual(a5._decide(issues), "REVISE")


class SealedSetsTest(Base):
    def test_final_stress_is_fresh_and_disjoint_from_c2(self):
        ctx = self.ctx()
        c2, _ = instances.generate(self.problem, KNOB_GEN, ctx, kind=STRESS, out_dir=ctx.run_dir / "a5_private" / "cases",
                                   seed=a5.SEED_BLOCKS["stress"] + 9, knobs=a5.stress_knobs(ctx, "stress"), prefix="stress")
        kit = Kit(invariants=[], verifier="", tiny=[], stress=c2, generator=KNOB_GEN)
        first = a5.final_stress(self.problem, kit, ctx, attempt=1)
        second = a5.final_stress(self.problem, kit, ctx, attempt=2)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(c.name.startswith("final1-") and c.kind == STRESS for c in first))
        self.assertTrue(all((c.expected or {}).get("feasible") for c in first))
        contents = [Path(c.path).read_bytes() for c in (*c2, *first, *second)]
        self.assertEqual(len(contents), len(set(contents)))  # every C5 draws new instances
        self.assertEqual(a5.final_stress(self.problem, Kit([], "", [], []), ctx, attempt=3), [])

    def test_disclosed_final_case_becomes_regression(self):
        ctx = self.ctx()
        kit = Kit(invariants=[], verifier="", tiny=[], stress=[], generator=KNOB_GEN)
        final = a5.final_stress(self.problem, kit, ctx, attempt=1)
        updated = a5.disclose(self.problem, kit, [final[0].name], ctx, pool=final)
        self.assertEqual([c.name for c in updated.regression], [final[0].name])
        self.assertEqual(updated.stress, [])
        self.assertTrue(updated.regression[0].expected["feasible"])
        self.assertTrue(Path(updated.regression[0].path).is_file())


class DockerSampleTest(unittest.TestCase):
    def row(self, name, kind, status=OK, seconds=1.0):
        return RunResult(name, kind, status, "m", 1.0 if status == OK else None, None, seconds, 60)

    def test_pick_prefers_native_passes_with_features_then_speed(self):
        cases = [Case(n, f"/{n}.json", 60, STRESS, expected={"feasible": True}) for n in ("a", "b", "c", "d")]
        native = Report([self.row("a", STRESS, "crash"), self.row("b", STRESS, seconds=30),
                         self.row("c", STRESS, seconds=5), self.row("d", STRESS, seconds=50)])
        picked = docker_gate.pick(cases, native, 2, features={"d": 3})
        self.assertEqual([c.name for c in picked], ["d", "c"])
        self.assertEqual(docker_gate.pick(cases, native, 0), [])

    def test_verdict_blocks_failures_but_not_emulated_stress_timeouts(self):
        report = Report([self.row("p", "public"), self.row("s1", STRESS, TIMEOUT), self.row("s2", STRESS)])
        self.assertEqual(docker_gate.verdict(report, emulated=True)[0], "pass")
        self.assertEqual(docker_gate.verdict(report, emulated=False)[0], "fail")
        broken = Report([self.row("p", "public"), self.row("s1", STRESS, "infeasible")])
        status, problems, summary = docker_gate.verdict(broken, emulated=True)
        self.assertEqual((status, summary["blocking"]), ("fail", 1))
        self.assertIn("sealed stress case", problems[0])
        self.assertNotIn("s1", problems[0])  # sealed names stay out of the gate text
        self.assertEqual(docker_gate.verdict(Report([self.row("p", "public", "crash")]), emulated=True)[0], "fail")

    def test_recheck_judges_the_image_solution_natively_when_the_checker_container_fails(self):
        from tests.support import algo_python
        problem = toy_problem()
        case = Case("s1", problem.public[0].path, 5, STRESS)
        tmp = Path(tempfile.mkdtemp(prefix="fora-recheck-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        good, bad = tmp / "good.json", tmp / "bad.json"
        good.write_text(json.dumps({"objective_value": 0.0, "chosen": []}))
        bad.write_text(json.dumps({"objective_value": 1.0, "chosen": [0]}))  # objective does not match
        rows = [RunResult("s1", STRESS, "infeasible", "Checker exited with code 137", None, 0.0, 9.0, 5, solution=str(good)),
                RunResult("s1", STRESS, "infeasible", "Checker exited with code 137", None, 1.0, 9.0, 5, solution=str(bad)),
                RunResult("s1", STRESS, "infeasible", "Infeasible: over capacity", None, 0.0, 9.0, 5, solution=str(good))]
        out = docker_gate.recheck(Report(rows), [case], python=algo_python(), checker=problem.checker)
        self.assertEqual([r.status for r in out.results], [OK, "infeasible", "infeasible"])
        self.assertIn("judged the image's solution natively", out.results[0].message)
        self.assertEqual(out.results[2].message, "Infeasible: over capacity")  # a real rejection is kept


if __name__ == "__main__":
    unittest.main()
