"""Representative TRAIN cases before A2 builds: the scale ladder (reviewer item P1-b) and plan task 3 (training
cases match the STRUCTURE of failures). Owner: five-fx4-repair; five-fx5-cases (plan task 3).

    starter/.venv/bin/python -m unittest tests.test_repair_scale -v

The knob contract's explicit "multiple" and "dimensions", a6.scale_targets (size-axis tiers and the registry
regression cases' DIMENSIONS; bytes are a diagnostic only), a6.scale_cases (bounded probes of A6's saved training
generator, growth fits, redraws, missing tiers and a revised generator's new draw; real engine and checker on the toy
knapsack and the toy shuttle fixture), and the coordinator: the ladder is made in the baseline phase before the first
build, kept as TRAIN of A6's lineage (registered, disjoint), and its best witnessed case BY STRUCTURE joins A2's
feasibility gate and the gate prompt.

Plan task 3 reproduction. The saved Wang generator (runs/wang2019_lmts/20261222-101855/gpt-author/cases/train/
generator.py, read only, copied into a temporary folder) drives arrivals, destinations and routes with one size knob,
and its witness grows with the square of it: the 233,224-byte regression divided by the 341-byte public example asked
for x684 and drew 2,571 arrivals, 1,368 destinations and a 27.5 MB witness (dropped), against 13 arrivals, 322
destinations and 3,203 routes. Those tests run only where the live snapshot exists; the offline fixtures
(tests/fixtures/problems/toyfleet, tests/fixtures/generators/) reproduce the same failure mode.
"""

import hashlib
import json
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fora import coordinator, engine, instances, registry
from fora import problem as problems
from fora.agents import a2_prompts
from fora.agents import a6_adversary as a6
from fora.types import REGRESSION, TRAIN, Case, digest
from tests.support import FIXTURES, ROOT, Script, fenced, make_ctx, toy_problem
from tests.test_a6_adversary import KNOB_GEN
from tests.test_coord_flow import Harness

GENERATORS = FIXTURES / "generators"
COUPLED = (GENERATORS / "toyfleet_coupled.py").read_text()
HONOURS = (GENERATORS / "toyfleet_dims.py").read_text()
CAPPED = HONOURS.replace('count = max(cols, int(dims.get("routes[]", max(3, round(4 * m)))))',
                         'count = min(100, max(cols, int(dims.get("routes[]", max(3, round(4 * m))))))')
# A branching tree flattened into the item list: the size knob sets the DEPTH, so the count doubles per level.
TREE = KNOB_GEN.replace('n = max(4, round(60 * knobs["size"]))', 'n = 2 ** (2 + round(knobs["size"])) - 2')
SNAPSHOT = ROOT.parent / "AgenticOR-five"
WANG_GENERATOR = SNAPSHOT / "runs" / "wang2019_lmts" / "20261222-101855" / "gpt-author" / "cases" / "train" / "generator.py"
WANG_REGRESSION = ROOT.parent / "registry" / "wang2019_lmts" / "0531a37625928dca" / "regression" / "reg-2750aea889a5.json"
WANG_PROBLEM = ROOT / "data" / "problems" / "wang2019_lmts"
WANG_TARGET = {"arrivals[]": 13, "arrivals[].counts[]": 322, "routes[]": 3203}


def knapsack(path: Path, n: int, seed: int = 1) -> str:
    rng = random.Random(seed)
    items = [{"id": i, "weight": rng.randint(8, 40), "value": rng.randint(12, 99)} for i in range(n)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"capacity": sum(it["weight"] for it in items) // 2, "items": items}))
    return str(path)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-scale-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.problem = toy_problem()
        self.largest = max(len(json.loads(Path(c.path).read_text())["items"]) for c in self.problem.public)


class KnobMultipleTest(Base):
    def test_an_explicit_multiple_bypasses_size_max(self):
        self.assertEqual(instances._levels({"size": 0.2, "multiple": 7})["multiple"], 7.0)
        self.assertEqual(instances._levels({"multiple": 0.3})["multiple"], 1.0)  # never below the public size
        self.assertNotIn("multiple", instances._levels({"size": 0.2}))
        self.assertIn("size=7x", instances._show(instances._levels({"multiple": 7})))
        ctx = make_ctx(None, tmp=self.tmp / "run")
        cases, problems = instances.generate(self.problem, KNOB_GEN, ctx, kind=TRAIN, out_dir=self.tmp / "out", seed=3,
                                             knobs=[{"size": 0.0, "multiple": 7}], prefix="scale")
        self.assertEqual(problems, [])
        self.assertEqual(len(json.loads(Path(cases[0].path).read_text())["items"]), 7 * self.largest)
        self.assertEqual(instances.records(self.tmp / "out")[cases[0].name]["knobs"]["size"], 7.0)


class TargetsTest(Base):
    def test_tiers_and_regression_dimensions(self):
        refs = [Case(f"reg-{n}", knapsack(self.tmp / f"r{n}.json", n), 60, REGRESSION)
                for n in (self.largest, 10 * self.largest, 30 * self.largest, 100 * self.largest)]
        targets = a6.scale_targets(self.problem, refs)
        self.assertEqual([t["tier"] for t in targets], ["medium", "large", "near-failure", "near-failure"])
        self.assertEqual([t["levels"]["size"] for t in targets[:2]], [0.5, 1.0])
        # the failures' DIMENSIONS are the targets (the largest, and the median of 10x, 30x, 100x, over 2x smaller)
        self.assertEqual([t["dimensions"] for t in targets[2:]], [{"items[]": 100 * self.largest},
                                                                 {"items[]": 30 * self.largest}])
        # bytes are a diagnostic only: never a size multiplier (plan task 3)
        self.assertTrue(all("multiple" not in t["levels"] for t in targets))
        self.assertAlmostEqual(targets[2]["bytes_ratio"], 100, delta=8)
        self.assertIn("diagnostic only", targets[2]["why"])
        self.assertIn(f"reg-{100 * self.largest}", targets[2]["why"])
        self.assertTrue(all(t["levels"]["features"] == "all" for t in targets))
        # a regression case near the public size adds no tier; regression tiers can be turned off
        near = [Case("reg-near", knapsack(self.tmp / "near.json", self.largest), 60, REGRESSION)]
        self.assertEqual([t["tier"] for t in a6.scale_targets(self.problem, near)], ["medium", "large"])
        self.assertEqual(len(a6.scale_targets(self.problem, refs, regression_tiers=0)), 2)
        # A6's analysis may name the independent dimensions; an explicit extreme level adds a tier labelled apart
        named = a6.Spec(features=[], dimensions=[{"path": "items[]", "independent": True, "range": [10, 5000]}])
        ranged = a6.scale_ranges(self.problem, refs, named)
        self.assertEqual(ranged["items[]"], {"public": self.largest, "failures": [self.largest, 100 * self.largest],
                                             "stated": [10, 5000]})
        self.assertEqual([t["tier"] for t in a6.scale_targets(self.problem, refs, spec=named, extreme=1.5)],
                         ["medium", "large", "extreme", "near-failure", "near-failure"])

    def test_scale_cases_use_the_saved_training_generator(self):
        ctx = make_ctx(None, tmp=self.tmp / "run")
        out = self.tmp / "run" / "cases"
        self.assertEqual(a6.scale_cases(self.problem, ctx, out_dir=out, seed=5, targets=[{"tier": "large"}])[0], [])
        (out / "train").mkdir(parents=True)
        (out / "train" / "generator.py").write_text(KNOB_GEN)
        refs = [Case("reg-big", knapsack(self.tmp / "big.json", 10 * self.largest), 60, REGRESSION)]
        targets = a6.scale_targets(self.problem, refs)
        cases, problems = a6.scale_cases(self.problem, ctx, out_dir=out, seed=5, targets=targets)
        self.assertEqual(problems, [])
        self.assertEqual([c.name for c in cases], [f"scale-k{i}-{a6.SEEDS['scale'] + 5 + i}" for i in range(3)])
        sizes = [len(json.loads(Path(c.path).read_text())["items"]) for c in cases]
        self.assertEqual(sizes[:2], [2 * self.largest, 4 * self.largest])  # SIZE_MAX 4: level 0.5 and 1
        self.assertAlmostEqual(sizes[2] / self.largest, 10, delta=1)  # reached through the probes, not the bytes
        self.assertTrue(all(c.kind == TRAIN and c.expected and c.expected["feasible"] for c in cases))
        records = instances.records(out / "train")
        self.assertEqual([records[c.name]["tier"] for c in cases], ["medium", "large", "near-failure"])
        self.assertEqual([records[c.name]["status"] for c in cases], ["achieved"] * 3)
        self.assertEqual(records[cases[2].name]["target"], {"items[]": 10 * self.largest})
        self.assertEqual(records[cases[2].name]["dims"]["items[]"], sizes[2])
        self.assertEqual(records[cases[2].name]["generator"], digest(KNOB_GEN))
        report = a6.scale_report(out)
        self.assertEqual(report["gaps"], [])
        self.assertEqual([t["status"] for t in report["tiers"]], ["achieved"] * 3)
        self.assertTrue(report["probes"] and all(r["witness"] for r in report["probes"]))


def fleet(path: Path, rows: int, cols: int, count: int, seed: int = 3) -> str:
    """A toy shuttle instance (tests/fixtures/problems/toyfleet) of the given shape: `rows` demand records over `cols`
    destinations and `count` routes, the high-route, low-record shape of the failures."""
    rng = random.Random(seed)
    demand = [{"time": t, "counts": [0] * cols} for t in range(rows)]
    for j in range(cols):
        demand[rng.randrange(rows)]["counts"][j] = rng.randint(1, 3)
    routes = [{"stops": [j % cols], "cost": rng.randint(3, 9)} for j in range(count)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"capacity": 3, "demand": demand, "routes": routes}))
    return str(path)


class ShapeBase(unittest.TestCase):
    """The toy shuttle fixture and a failure of shape 3 records x 60 destinations x 600 routes."""
    TARGET = {"demand[]": 3, "demand[].counts[]": 60, "routes[]": 600}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-shape-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.problem = problems.load(FIXTURES / "problems" / "toyfleet")
        self.reference = Case("reg-wide", fleet(self.tmp / "reg-wide.json", 3, 60, 600), 5, REGRESSION)
        for name, value in (("PROBE_WITNESS_SHARE", 0.004),):  # probes stop near 64 KB of witness (speed)
            patcher = mock.patch.object(a6, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_ladder(self, saved: str, replies=None, **data):
        self.fake = Script(replies or {})
        ctx = make_ctx(self.fake, tmp=self.tmp / "run", overrides={"data": {"scale_revise": 0} | data})
        out = ctx.run_dir / "cases"
        (out / "train").mkdir(parents=True, exist_ok=True)
        (out / "train" / "generator.py").write_text(saved)
        targets = [t for t in a6.scale_targets(self.problem, [self.reference]) if t["tier"] == "near-failure"]
        self.assertEqual(targets[0]["dimensions"], self.TARGET)
        cases, problems_ = a6.scale_cases(self.problem, ctx, out_dir=out, seed=9, targets=targets)
        return ctx, out, targets[0], cases, problems_, a6.scale_report(out)


class ShapeTest(ShapeBase):
    def test_offline_reproduction_of_the_byte_ratio_overshoot(self):
        """The old ladder's request (bytes of the failure / bytes of the public example) on a generator whose size knob
        drives every dimension: records and destinations overshoot, routes fall short, the witness grows with the
        square of the multiple and is dropped. The dropped draw keeps its diagnostics."""
        ratio = a6._compact_bytes(self.reference.path) / a6._compact_bytes(self.problem.public[0].path)
        self.assertGreater(ratio, 50)
        ctx = make_ctx(None, tmp=self.tmp / "run")
        with mock.patch.object(engine, "MAX_SOLUTION_BYTES", 200_000):
            cases, found = instances.generate(self.problem, COUPLED, ctx, kind=TRAIN, out_dir=self.tmp / "old", seed=1,
                                              knobs=[{"size": 1.0, "multiple": ratio, **a6.SCALE_SHAPE}], prefix="scale")
        self.assertEqual(cases, [])
        self.assertTrue(any("above the 0 MB solution limit" in p for p in found))
        dropped = instances.rejections(self.tmp / "old")["scale-k0-1"]
        self.assertIn("answer limit", dropped["reason"])
        self.assertGreater(dropped["dims"]["demand[]"], 50 * self.TARGET["demand[]"])  # records: overshoot
        self.assertLess(dropped["dims"]["routes[]"], self.TARGET["routes[]"])  # routes: short
        self.assertGreater(dropped["witness_bytes"], 200_000)
        self.assertEqual(len(dropped["witness_sha256"]), 64)
        self.assertEqual(dropped["generator"], digest(COUPLED))
        self.assertTrue(Path(self.tmp / "old" / "rejected" / "scale-k0-1.json").is_file())  # the input, for diagnosis

    def test_nonlinear_growth_and_a_coupled_shape_is_missing_without_a_draw(self):
        ctx, out, target, cases, _, report = self.run_ladder(COUPLED)
        self.assertEqual(cases, [])  # nothing drawn at the byte ratio, no small survivor posing as the tier
        growth = report["growth"]
        self.assertGreater(growth["witness_bytes"]["exponent"], 1.6)  # nonlinear: the witness grows with m**2
        self.assertTrue(growth["witness_bytes"]["nonlinear"])
        self.assertAlmostEqual(growth["dims:routes[]"]["exponent"], 1.0, delta=0.15)  # each dimension linearly
        tier = report["tiers"][0]
        self.assertEqual((tier["tier"], tier["status"]), ("near-failure", "missing"))
        self.assertEqual(tier["attempts"], [])
        self.assertIn("couples the dimensions", tier["missing"])
        self.assertFalse(tier["plan"]["reachable"])
        self.assertGreater(tier["plan"]["worst"], 5)
        overshoot = tier["byte_ratio_prediction"]  # what the byte ratio would have drawn (diagnostic only)
        self.assertGreater(overshoot["dims"]["demand[]"], 30 * self.TARGET["demand[]"])
        self.assertEqual([g["tier"] for g in report["gaps"]], ["near-failure"])
        self.assertTrue(all(r["witness"] for r in report["probes"]))  # probes are bounded and valid
        self.assertLessEqual(max(r["witness_bytes"] for r in report["probes"]), 0.004 * engine.MAX_SOLUTION_BYTES)
        self.assertEqual(ctx.budget.used.get("a6", 0), 0)  # scale_revise = 0: no model call

    def test_a_second_revision_is_used_only_for_still_missing_shapes(self):
        replies = {"a6:scale": [fenced(COUPLED), fenced(HONOURS)]}
        ctx, out, _, cases, _, report = self.run_ladder(COUPLED, replies, scale_revise=2)
        self.assertEqual(ctx.budget.used["a6"], 2)
        self.assertEqual(report["revision"]["calls"], 2)
        self.assertEqual(report["gaps"], [])
        reached = next(c for c in cases if c.name.startswith("scale-r2-"))
        self.assertEqual(Path(reached.path).parent, (out / "scale-r2").resolve())
        self.assertTrue((out / "scale-r2" / "generator.py").is_file())
        self.assertIn(reached.name, instances.records(out / "scale-r2"))

    def test_a_missing_tier_gets_a_new_draw_from_a_revised_generator(self):
        ctx, out, target, cases, _, report = self.run_ladder(COUPLED, {"a6:scale": [fenced(HONOURS)]}, scale_revise=1)
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertTrue(case.name.startswith("scale-r1-"))
        self.assertEqual(Path(case.path).parent, (out / "scale").resolve())  # its own folder and generator (lineage)
        saved = (out / "scale" / "generator.py").read_text()
        self.assertEqual(saved.strip(), HONOURS.strip())
        self.assertTrue(case.expected["feasible"])  # a witness the published checker accepted
        self.assertEqual(instances.case_shape(case.path), {"routes[]": 600, "demand[].counts[]": 60, "demand[]": 3})
        record = instances.records(out / "scale")[case.name]
        self.assertEqual((record["tier"], record["status"], record["target"]), ("near-failure", "achieved", self.TARGET))
        self.assertEqual(record["generator"], digest(saved))
        self.assertEqual(record["generator_sha256"], hashlib.sha256(saved.encode()).hexdigest())
        self.assertTrue(record["revised"])
        self.assertEqual(report["gaps"], [])
        self.assertEqual(report["tiers"][0]["status"], "achieved")
        self.assertTrue(report["tiers"][0]["revised"])
        self.assertIn("couples the dimensions", report["tiers"][0]["missing_before"])
        self.assertEqual(ctx.budget.used.get("a6"), 1)
        prompt = self.fake.requests[0][1][-1]["content"]
        self.assertIn("routes[] = 600", prompt)  # the failure's dimensions and the measured growth, never its content
        self.assertIn("| multiple |", prompt)
        self.assertNotIn(Path(self.reference.path).read_text()[:40], prompt)

    def test_a_small_survivor_cannot_satisfy_the_tier(self):
        """A generator that honours the dimensions but caps the routes: every redraw (adjusted request, new seed)
        stays short, the closest draw is kept as TRAIN labelled undersized, and the tier is missing."""
        ctx, out, target, cases, _, report = self.run_ladder(CAPPED)
        tier = report["tiers"][0]
        self.assertEqual(tier["status"], "undersized")
        self.assertEqual(len(tier["attempts"]), 3)  # [data] scale_draws
        requested = [a["request"]["routes[]"] for a in tier["attempts"]]
        self.assertEqual(requested[0], 600)
        self.assertGreater(requested[1], 600)  # the short dimension alone is asked for more
        self.assertEqual(len({a["seed"] for a in tier["attempts"]}), 3)
        self.assertIn("cannot stand in for the near-failure tier", tier["missing"])
        self.assertEqual([g["tier"] for g in report["gaps"]], ["near-failure"])
        self.assertEqual(len(cases), 1)
        record = instances.records(out / "train")[cases[0].name]
        self.assertEqual(record["status"], "undersized")
        self.assertEqual(coordinator._scale_label(record), "near-failure (undersized)")
        # superseded draws left TRAIN; their diagnostics stay
        self.assertEqual(len([n for n in instances.records(out / "train") if n.startswith("scale-")]), 1)
        self.assertEqual(len([r for r in instances.rejections(out / "train").values()
                              if "farther" in r["reason"] or "superseded" in r["reason"]]), 2)

    def test_oversized_witnesses_keep_their_diagnostics_and_leave_the_tier_missing(self):
        with mock.patch.object(engine, "MAX_SOLUTION_BYTES", 600):
            ctx, out, target, cases, _, report = self.run_ladder(HONOURS)
        tier = report["tiers"][0]
        self.assertEqual((tier["status"], cases), ("missing", []))
        self.assertIn("no valid draw", tier["missing"])
        self.assertIn("answer limit", tier["missing"])
        dropped = instances.rejections(out / "train")
        self.assertEqual(len(dropped), 3)  # every redraw, with its seed, dimensions and witness size
        for row in dropped.values():
            self.assertEqual(row["dims"]["routes[]"], 600)
            self.assertGreater(row["witness_bytes"], 600)
            self.assertIn("seed", row)


class BranchingTest(Base):
    def test_accelerating_growth_is_probed_within_bounds_and_reached_without_overshoot(self):
        """The size knob sets a tree's depth: the item count doubles per level (exponential in the knob). The probes
        flag the acceleration, stop before a probe PREDICTED (with the acceleration) past the probe budget, and the
        draw lands within tolerance of the failure's dimension."""
        ctx = make_ctx(None, tmp=self.tmp / "run", overrides={"data": {"scale_revise": 0}})
        out = ctx.run_dir / "cases"
        (out / "train").mkdir(parents=True)
        (out / "train" / "generator.py").write_text(TREE)
        reference = Case("reg-tree", knapsack(self.tmp / "tree.json", 3000), 60, REGRESSION)
        targets = [t for t in a6.scale_targets(self.problem, [reference]) if t["tier"] == "near-failure"]
        with mock.patch.object(a6, "PROBE_BYTES", 150_000):
            cases, _ = a6.scale_cases(self.problem, ctx, out_dir=out, seed=2, targets=targets)
        report = a6.scale_report(out)
        self.assertTrue(report["growth"]["dims:items[]"]["accelerating"])
        self.assertTrue(all(r["bytes"] <= 150_000 for r in report["probes"]))
        self.assertEqual(max(r["multiple"] for r in report["probes"]), 8.0)  # 16 would have drawn 262,142 items
        self.assertEqual(report["tiers"][0]["status"], "achieved")
        items = instances.case_shape(cases[0].path)["items[]"]
        self.assertLessEqual(items / 3000, a6.SCALE["tolerance"])
        self.assertGreaterEqual(items / 3000, 1 / a6.SCALE["tolerance"])


class GateByStructureTest(unittest.TestCase):
    def test_the_gate_takes_the_achieved_failure_shape_and_never_a_small_survivor(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-gate-"))
        self.addCleanup(shutil.rmtree, tmp, True)

        def case(name: str, n: int) -> Case:
            return Case(name, knapsack(tmp / f"{name}.json", n), 5, TRAIN, expected={"feasible": True})

        train = [case("train-k0-1", 4), case("scale-k0-2", 120), case("scale-k1-3", 240), case("scale-k2-4", 300),
                 case("scale-k3-5", 900), case("scale-k4-6", 2000)]
        records = {"train-k0-1": {"levels": {"features": "all"}},
                   "scale-k0-2": {"tier": "medium", "status": "achieved"},
                   "scale-k1-3": {"tier": "large", "status": "achieved"},
                   "scale-k2-4": {"tier": "regression"},  # a legacy record: near-failure, achieved
                   "scale-k3-5": {"tier": "near-failure", "status": "achieved", "target": {"items[]": 1000},
                                  "dims": {"items[]": 900}},
                   "scale-k4-6": {"tier": "near-failure", "status": "undersized", "target": {"items[]": 50000},
                                  "dims": {"items[]": 2000}}}
        run = SimpleNamespace(scale_records=lambda: records, gate_size=lambda: 1, st={},
                              ctx=SimpleNamespace(settings=SimpleNamespace(data={"scale_gate": 2})),
                              event=lambda *a, **k: None)
        coordinator._Run.choose_gate(run, train)
        # the small feature-rich case, then the two achieved failure shapes (closest to its target first), never the
        # larger undersized survivor and never the largest file by size alone
        self.assertEqual(run.st["gate"], ["train-k0-1", "scale-k2-4", "scale-k3-5"])
        self.assertEqual(coordinator._scale_label(records["scale-k4-6"]), "near-failure (undersized)")
        self.assertEqual(coordinator._scale_label({"tier": "near-failure", "status": "extreme"}), "extreme")
        records["scale-k2-4"]["status"], records["scale-k3-5"]["status"] = "undersized", "extreme"
        coordinator._Run.choose_gate(run, train)
        self.assertEqual(run.st["gate"], ["train-k0-1", "scale-k1-3", "scale-k3-5"])  # large, then extreme
        for name in ("scale-k0-2", "scale-k1-3", "scale-k3-5"):  # a scale-* case without a record (older runs) comes last
            records.pop(name)
        coordinator._Run.choose_gate(run, train)
        self.assertEqual(run.st["gate"], ["train-k0-1", "scale-k3-5", "scale-k1-3"])  # by size; undersized ones stay out


@unittest.skipUnless(WANG_PROBLEM.is_dir(), "the Wang problem data (data/problems) is not available")
class WangShapeTest(unittest.TestCase):
    """Plan task 3 on the real problem: the high-route, low-arrival shape of the Wang failures, drawn with a
    submittable witness the published checker accepts."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-wang-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.problem = problems.load(WANG_PROBLEM)
        self.honours = (GENERATORS / "wang_dims.py").read_text()

    def ladder(self, saved: str, replies=None, references=None, **data):
        self.fake = Script(replies or {})
        ctx = make_ctx(self.fake, tmp=self.tmp / "run", overrides={"data": {"scale_revise": 0} | data})
        out = ctx.run_dir / "cases"
        (out / "train").mkdir(parents=True)
        (out / "train" / "generator.py").write_text(saved)
        if references is None:
            targets = [{"tier": "near-failure", "levels": {"size": 1.0, **a6.SCALE_SHAPE},
                        "dimensions": dict(WANG_TARGET), "why": "the Wang failures' high-route, low-arrival shape"}]
        else:
            targets = [t for t in a6.scale_targets(self.problem, references) if t["tier"] == "near-failure"]
        cases, problems_ = a6.scale_cases(self.problem, ctx, out_dir=out, seed=64000, targets=targets)
        return ctx, out, targets, cases, a6.scale_report(out)

    def assert_high_route_low_arrival(self, case: Case) -> None:
        self.assertEqual(instances.case_shape(case.path), {"routes[]": 3203, "arrivals[].counts[]": 322,
                                                           "arrivals[]": 13})
        self.assertTrue(case.expected["feasible"])  # the published checker accepted the planted witness
        witness = Path(case.expected["witness"])
        self.assertLess(witness.stat().st_size, engine.MAX_SOLUTION_BYTES)  # a submittable answer
        status, _message, objective = engine.check(algo(), self.problem.checker, case.path, witness)
        self.assertEqual((status, objective), ("ok", case.expected["witness_objective"]))

    def test_a_valid_high_route_low_arrival_case_with_a_submittable_witness(self):
        ctx, out, targets, cases, report = self.ladder(self.honours)
        self.assertEqual(report["tiers"][0]["status"], "achieved")
        self.assert_high_route_low_arrival(cases[0])

    @unittest.skipUnless(WANG_GENERATOR.is_file(), "the saved Wang training generator is not available")
    def test_the_saved_generator_overshoots_at_the_byte_ratio(self):
        """The reproduction: x684 (233,224 / 341 bytes) through the bounded generator runner draws 2,571 arrivals and
        1,368 destinations, and a witness above the 16 MiB answer limit that is dropped (diagnostics kept)."""
        saved = self.tmp / "generator.py"
        shutil.copyfile(WANG_GENERATOR, saved)  # read only: a copy in a temporary folder
        ctx = make_ctx(None, tmp=self.tmp / "run")
        cases, found = instances.generate(self.problem, saved.read_text(), ctx, kind=TRAIN, out_dir=self.tmp / "old",
                                          seed=130064002, knobs=[{"size": 1.0, "multiple": 684, **a6.SCALE_SHAPE}],
                                          prefix="scale", start=2)
        self.assertEqual(cases, [])
        dropped = instances.rejections(self.tmp / "old")["scale-k2-130064002"]
        self.assertEqual({p: dropped["dims"][p] for p in WANG_TARGET},
                         {"arrivals[]": 2571, "arrivals[].counts[]": 1368, "routes[]": 2845})
        self.assertGreater(dropped["witness_bytes"], engine.MAX_SOLUTION_BYTES)
        self.assertIn("answer limit", dropped["reason"])
        self.assertIsNotNone(dropped["generator_mb"])  # the generator's own memory, measured

    @unittest.skipUnless(WANG_GENERATOR.is_file() and WANG_REGRESSION.is_file(),
                         "the saved Wang generator or the registry's Wang regression case is not available")
    def test_the_planner_refuses_the_overshoot_and_a_revision_draws_the_shape(self):
        reference = self.tmp / "reg-2750aea889a5.json"
        shutil.copyfile(WANG_REGRESSION, reference)  # read only: a copy
        refs = [Case("reg-2750aea889a5", str(reference), 60, REGRESSION)]
        ctx, out, targets, cases, report = self.ladder(WANG_GENERATOR.read_text(), {"a6:scale": [fenced(self.honours)]},
                                                       references=refs, scale_revise=1)
        self.assertEqual(targets[0]["dimensions"], WANG_TARGET)
        self.assertAlmostEqual(targets[0]["bytes_ratio"], 684, delta=1)  # recorded, never used as a multiplier
        self.assertNotIn("multiple", targets[0]["levels"])
        growth = report["growth"]
        self.assertGreater(growth["witness_bytes"]["exponent"], 1.6)  # nonlinear witness growth
        self.assertLess(max(r["multiple"] for r in report["probes"]), 684)
        self.assertLessEqual(max(r["witness_bytes"] for r in report["probes"]),
                             a6.PROBE_WITNESS_SHARE * engine.MAX_SOLUTION_BYTES)
        tier = report["tiers"][0]
        self.assertIn("couples the dimensions", tier["missing_before"])
        self.assertGreater(tier["byte_ratio_prediction"]["dims"]["arrivals[]"], 2000)
        self.assertGreater(tier["byte_ratio_prediction"]["witness_bytes"], engine.MAX_SOLUTION_BYTES)
        self.assertEqual((tier["status"], tier["revised"]), ("achieved", True))
        self.assertEqual(len(cases), 1)
        self.assert_high_route_low_arrival(cases[0])


def algo() -> str:
    from tests.support import algo_python
    return algo_python()


class CoordinatorScaleTest(unittest.TestCase):
    def harness(self, data: dict) -> Harness:
        h = Harness(self, overrides={"data": data, "repair": {"feasibility": False}})
        build = h.a6_build

        def built(problem, ctx, *, out_dir, **kw):  # A6 saved its training generator; its TRAIN is witnessed
            out = build(problem, ctx, out_dir=out_dir, **kw)
            (Path(out_dir) / "train").mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "train" / "generator.py").write_text(KNOB_GEN)
            out["train"] = [replace(c, expected={"feasible": True}) for c in out["train"]]
            return out

        h.mock_a6_build.side_effect = built
        return h

    def test_baseline_makes_the_ladder_before_the_first_build_and_gates_on_it(self):
        h = self.harness({"gate": 1})
        largest = max(len(json.loads(Path(c.path).read_text())["items"]) for c in h.problem.public)
        big = Case("reg-big", knapsack(h.tmp / "big.json", 20 * largest), 5, REGRESSION,
                   expected=h.witnessed("reg-big"))
        registry.add_regressions(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings), [big], why="test")
        state = coordinator.baseline_phase(h.problem, h.ctx)
        scale = state["scale"]
        self.assertEqual(sorted(set(scale["cases"].values())), ["large", "medium", "near-failure"])
        self.assertEqual(scale["gaps"], [])
        self.assertEqual([t["status"] for t in scale["tiers"]], ["achieved"] * 3)
        self.assertEqual(scale["tiers"][2]["target"], {"items[]": 20 * largest})
        train = [c["name"] for c in state["cases"][TRAIN]]
        self.assertTrue(set(scale["cases"]) <= set(train))  # recorded as TRAIN (A6's lineage)
        gate = state["gate"]
        self.assertEqual(len(gate), 2)
        self.assertEqual(gate[0], "train-0")
        biggest = max(scale["cases"], key=lambda n: Path(next(c["path"] for c in state["cases"][TRAIN]
                                                              if c["name"] == n)).stat().st_size)
        self.assertEqual(gate[1], biggest)  # the near-failure case (here also the largest)
        self.assertEqual(scale["cases"][biggest], "near-failure")
        self.assertEqual(h.gates[0], gate)  # A2's first build already ran it
        c1 = h.evaluations[0][1]
        self.assertIn(biggest, [c.name for c in c1])
        build = h.order.index(("build", "m1", 1))
        self.assertLess(h.order.index(("a6_build", False)), build)
        self.assertTrue(any(e["event"] == "scale ladder" for e in state["history"]))

    def test_scale_off_and_gate_prompt(self):
        h = self.harness({"gate": 1, "scale": False})
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertNotIn("scale", state)
        self.assertEqual(state["gate"], ["train-0"])
        small = Case("train-k0-1", h.problem.public[0].path, 5, TRAIN)
        large = Case("scale-k1-9", knapsack(h.tmp / "scale.json", 500), 5, TRAIN)
        text = a2_prompts.gate_text([small, large])
        self.assertIn("Sizes of every gate instance: train-k0-1", text)
        self.assertIn("scale-k1-9 (", text)
        self.assertIn("representative REAL size", text)
        self.assertIn("Instance scale-k1-9", text)
        self.assertNotIn("representative REAL size", a2_prompts.gate_text([small]))


if __name__ == "__main__":
    unittest.main()
