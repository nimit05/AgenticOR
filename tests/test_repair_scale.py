"""Representative medium and large TRAIN cases before A2 builds: the scale ladder (reviewer item P1-b).
Owner: five-fx4-repair.

    starter/.venv/bin/python -m unittest tests.test_repair_scale -v

The knob contract's explicit "multiple", a6.scale_targets (size-axis tiers and the registry regression cases' sizes),
a6.scale_cases (A6's saved training generator, real engine and checker on the toy knapsack), and the coordinator:
the ladder is made in the baseline phase before the first build, kept as TRAIN of A6's lineage (registered, disjoint),
and its largest witnessed case joins A2's feasibility gate and the gate prompt.
"""

import json
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fora import coordinator, instances, registry
from fora.agents import a2_prompts
from fora.agents import a6_adversary as a6
from fora.types import REGRESSION, TRAIN, Case
from tests.support import make_ctx, toy_problem
from tests.test_a6_adversary import KNOB_GEN
from tests.test_coord_flow import Harness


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
    def test_tiers_and_regression_sizes(self):
        refs = [Case(f"reg-{n}", knapsack(self.tmp / f"r{n}.json", n), 60, REGRESSION)
                for n in (self.largest, 10 * self.largest, 30 * self.largest, 100 * self.largest)]
        targets = a6.scale_targets(self.problem, refs)
        self.assertEqual([t["tier"] for t in targets], ["medium", "large", "regression", "regression"])
        self.assertEqual([t["levels"]["size"] for t in targets[:2]], [0.5, 1.0])
        multiples = [t["levels"]["multiple"] for t in targets[2:]]
        self.assertAlmostEqual(multiples[0], 100, delta=8)  # the largest regression case (compact JSON bytes)
        self.assertAlmostEqual(multiples[1], 30, delta=3)  # and the median of 10x, 30x, 100x (over 2x smaller)
        self.assertIn(f"reg-{100 * self.largest}", targets[2]["why"])
        self.assertTrue(all(t["levels"]["features"] == "all" for t in targets))
        # a regression case near the public size adds no tier; regression tiers can be turned off
        near = [Case("reg-near", knapsack(self.tmp / "near.json", self.largest), 60, REGRESSION)]
        self.assertEqual([t["tier"] for t in a6.scale_targets(self.problem, near)], ["medium", "large"])
        self.assertEqual(len(a6.scale_targets(self.problem, refs, regression_tiers=0)), 2)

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
        self.assertAlmostEqual(sizes[2] / self.largest, 10, delta=1)
        self.assertTrue(all(c.kind == TRAIN and c.expected and c.expected["feasible"] for c in cases))
        records = instances.records(out / "train")
        self.assertEqual([records[c.name]["tier"] for c in cases], ["medium", "large", "regression"])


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
        self.assertEqual(sorted(set(scale["cases"].values())), ["large", "medium", "regression"])
        train = [c["name"] for c in state["cases"][TRAIN]]
        self.assertTrue(set(scale["cases"]) <= set(train))  # recorded as TRAIN (A6's lineage)
        gate = state["gate"]
        self.assertEqual(len(gate), 2)
        self.assertEqual(gate[0], "train-0")
        biggest = max(scale["cases"], key=lambda n: Path(next(c["path"] for c in state["cases"][TRAIN]
                                                              if c["name"] == n)).stat().st_size)
        self.assertEqual(gate[1], biggest)  # the largest witnessed scale case
        self.assertEqual(scale["cases"][biggest], "regression")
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
