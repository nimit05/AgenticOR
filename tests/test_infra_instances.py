"""fora.instances on the toy knapsack fixture with scripted generator replies (offline; generators run in the
algorithm environment)."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from fora import instances, llm
from fora.instances import GeneratorFailed, signature
from fora.types import Case
from tests.support import Script, fenced, make_ctx, toy_problem

# A correct generator: sizes follow `scale` (the largest public instance has 60 items), witness by greedy.
GOOD = '''
import random

def generate(seed, scale):
    rng = random.Random(seed)
    n = max(4, round(60 * scale))
    items = [{"id": i, "weight": rng.randint(8, 40), "value": rng.randint(12, 99)} for i in range(n)]
    capacity = max(10, sum(it["weight"] for it in items) // 2)
    chosen, load = [], 0
    for it in items:
        if load + it["weight"] <= capacity:
            chosen.append(it["id"])
            load += it["weight"]
    value = sum(items[i]["value"] for i in chosen)
    return {"instance": {"capacity": capacity, "items": items},
            "witness": {"objective_value": float(value), "chosen": chosen}}
'''


def variant(old: str, new: str) -> str:
    assert old in GOOD
    return GOOD.replace(old, new)


WRONG_KEYS = variant('{"capacity": capacity, "items": items}', '{"capacity": float(capacity), "itemz": items}')
FAILS_LARGE = variant("    rng = random.Random(seed)\n", "    rng = random.Random(seed)\n    if scale > 1:\n        raise ValueError('too big')\n")
RANDOM_GLOBAL = variant("rng = random.Random(seed)", "rng = random")
BAD_WITNESS = variant("chosen, load = [], 0", "chosen, load = [items[0]['id']], -10**9")
IGNORES_SCALE = variant("n = max(4, round(60 * scale))", "n = 4")
NO_WITNESS = variant('"witness": {"objective_value": float(value), "chosen": chosen}', '"witness": None')
LOAD_ERROR = "raise RuntimeError('boom at import')\n" + GOOD
SLOW = variant("    rng = random.Random(seed)\n", "    while True:\n        pass\n")


class InstancesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fora-instances-")
        self.dir = Path(self.tmp.name)
        self.problem = toy_problem()

    def tearDown(self):
        llm.set_responder(None)
        self.tmp.cleanup()

    def ctx(self, replies=(), **kw):
        self.fake = Script({"generator": [fenced(r) for r in replies]})
        return make_ctx(self.fake, tmp=self.dir / "run", **kw)

    def generate(self, code, scales=(0.5, 1.0), **kw):
        return instances.generate(self.problem, code, self.ctx(), kind="train", scales=list(scales),
                                  out_dir=self.dir / "out", seed=11, **kw)

    # ---------------------------------------------------------------------------------- write_generator

    def test_write_generator_prompt_and_reply(self):
        ctx = self.ctx([GOOD])
        code = instances.write_generator(self.problem, ctx, role="generator", purpose="diverse training instances")
        self.assertEqual(code.strip(), GOOD.strip())
        role, messages, _ = self.fake.requests[0]
        prompt = messages[-1]["content"]
        self.assertEqual(role, "generator")
        self.assertIn(self.problem.spec_text().strip()[:200], prompt)
        self.assertIn("LARGEST public instance (large_instance_1)", prompt)
        self.assertIn("items[].weight: int, range [8, 40]", prompt)  # value ranges, collapsed over the list
        self.assertIn("def generate(seed: int, scale: float)", prompt)
        self.assertIn("random.Random(seed)", prompt)
        self.assertIn("witness", prompt)
        self.assertIn("No file, network or process access", prompt)
        raw = json.loads(Path(self.problem.public[-1].path).read_text())
        self.assertNotIn(json.dumps(raw["items"][:3])[1:-1], prompt)  # never the raw data
        self.assertNotIn("toyknap", prompt.split("## Public instances")[1])  # nothing problem-specific added

    def test_write_generator_rejects(self):
        with self.assertRaises(GeneratorFailed) as caught:
            instances.write_generator(self.problem, self.ctx(["import os\n" + GOOD]), role="generator", purpose="x")
        self.assertIn("`os` is not allowed", str(caught.exception))
        self.assertIn("import os", caught.exception.code)
        with self.assertRaises(GeneratorFailed) as caught:
            instances.write_generator(self.problem, make_ctx(lambda r, m, mo: "No code."), role="generator", purpose="x")
        self.assertIn("no ```python code block", str(caught.exception))

    # ------------------------------------------------------------------------------------------ generate

    def test_generate_good(self):
        cases, problems = self.generate(GOOD, scales=(0.5, 1.0), per_scale=2)
        self.assertEqual(problems, [])
        self.assertEqual([c.name for c in cases], ["train-0.5-11", "train-0.5-12", "train-1-13", "train-1-14"])
        for case in cases:
            self.assertEqual((case.kind, case.time_limit, case.reference), ("train", 5, None))
            self.assertTrue(Path(case.path).is_file())
            self.assertEqual(Path(case.path).parent, (self.dir / "out").resolve())
            self.assertTrue(case.expected["feasible"])
            self.assertIsNone(case.expected["objective"])
            self.assertIn("published checker", case.expected["why"])
            self.assertTrue(Path(case.expected["witness"]).is_file())
        small, large = (json.loads(Path(c.path).read_text()) for c in (cases[0], cases[2]))
        self.assertEqual((len(small["items"]), len(large["items"])), (30, 60))

    def test_generate_time_limit_and_no_witness(self):
        cases, problems = self.generate(NO_WITNESS, scales=(1.0,), time_limit=17)
        self.assertEqual(problems, [])
        self.assertEqual((cases[0].time_limit, cases[0].expected), (17, None))

    def test_generate_structure_mismatch(self):
        cases, problems = self.generate(WRONG_KEYS, scales=(1.0,))
        self.assertEqual(cases, [])
        self.assertEqual(len(problems), 1)
        self.assertIn("generate(seed=11, scale=1): the instance's structure differs", problems[0])
        self.assertIn("capacity: an integer in the public instances but a number here", problems[0])
        self.assertIn("items: missing", problems[0])
        self.assertIn("itemz: unexpected key", problems[0])
        self.assertTrue((self.dir / "out" / "rejected" / "train-1-11.json").is_file())

    def test_generate_optional_keys_across_public_instances(self):
        # A third public instance carries an extra key: it is optional, but its type is still checked.
        extra = self.dir / "public_extra.json"
        data = json.loads(Path(self.problem.public[0].path).read_text()) | {"note": "seasonal"}
        extra.write_text(json.dumps(data))
        public = self.problem.public + (Case(name="extra", path=str(extra), time_limit=5),)
        self.problem = dataclasses.replace(self.problem, public=public)
        cases, problems = self.generate(GOOD, scales=(1.0,))
        self.assertEqual((len(cases), problems), (1, []))
        cases, problems = self.generate(variant('{"capacity": capacity, "items": items}',
                                                '{"capacity": capacity, "items": items, "note": 5}'), scales=(1.0,))
        self.assertEqual(cases, [])
        self.assertIn("note: a string in the public instances but an integer here", problems[0])

    def test_generate_partial_failure(self):
        cases, problems = self.generate(FAILS_LARGE, scales=(0.5, 2.0))
        self.assertEqual([c.name for c in cases], ["train-0.5-11"])
        self.assertEqual(len(problems), 1)
        self.assertIn("generate(seed=12, scale=2) failed: ValueError: too big (generator line", problems[0])

    def test_generate_nondeterministic(self):
        cases, problems = self.generate(RANDOM_GLOBAL, scales=(1.0,))
        self.assertEqual(len(cases), 1)
        self.assertTrue(any("same seed and scale gave different output" in p for p in problems), problems)

    def test_generate_bad_witness(self):
        cases, problems = self.generate(BAD_WITNESS, scales=(1.0,))
        self.assertEqual(len(cases), 1)
        self.assertIsNone(cases[0].expected)
        self.assertTrue(any("witness was rejected by the published checker" in p for p in problems), problems)
        self.assertTrue((self.dir / "out" / "rejected" / "train-1-11.witness.json").is_file())

    def test_generate_size_must_follow_scale(self):
        cases, problems = self.generate(IGNORES_SCALE, scales=(2.0,))
        self.assertEqual(len(cases), 1)
        self.assertTrue(any("size the instance by `scale`" in p for p in problems), problems)

    def test_generate_load_error_unsafe_and_timeout(self):
        cases, problems = self.generate(LOAD_ERROR)
        self.assertEqual(cases, [])
        self.assertIn("failed when loaded: RuntimeError: boom at import (generator line 1", problems[0])
        cases, problems = self.generate("import socket\n" + GOOD)
        self.assertEqual(cases, [])
        self.assertIn("`socket` is not allowed", problems[0])
        cases, problems = self.generate(SLOW, scales=(1.0,), timeout=2)
        self.assertEqual(cases, [])
        self.assertTrue(any("did not finish" in p for p in problems), problems)

    def test_generate_without_checker_uses_the_verifier(self):
        self.problem = dataclasses.replace(self.problem, checker=None)
        seen = []

        def verifier(instance_path, solution_path):
            seen.append((instance_path, solution_path))
            return {"feasible": True, "objective": 1.0, "violations": []}

        cases, problems = self.generate(GOOD, scales=(1.0,), verifier=verifier)
        self.assertEqual((problems, len(seen)), ([], 1))
        self.assertIn("independent verifier", cases[0].expected["why"])
        cases, problems = self.generate(GOOD, scales=(1.0,))  # no checker, no verifier: no feasibility claim
        self.assertEqual((problems, cases[0].expected), ([], None))

    # ---------------------------------------------------------------------------------------------- make

    def test_make_repairs_with_feedback(self):
        ctx = self.ctx([WRONG_KEYS, GOOD])
        out = self.dir / "train"
        cases = instances.make(self.problem, ctx, role="generator", purpose="diverse training instances",
                               kind="train", scales=[0.5, 1.0], out_dir=out, seed=3)
        self.assertEqual([c.name for c in cases], ["train-0.5-3", "train-1-4"])
        for case in cases:
            self.assertEqual(Path(case.path).parent, out.resolve())
            self.assertTrue(Path(case.path).is_file())
            self.assertEqual(Path(case.expected["witness"]).parent, (out / "witness").resolve())
            self.assertTrue(Path(case.expected["witness"]).is_file())
        self.assertFalse((out / ".attempts").exists())
        self.assertEqual((out / "generator.py").read_text().strip(), GOOD.strip())
        record = json.loads((out / "generator.json").read_text())
        self.assertEqual((record["chosen"], len(record["history"])), (1, 2))
        repair = self.fake.requests[1][1][-1]["content"]
        self.assertIn("Your previous generator was:", repair)
        self.assertIn('"itemz": items', repair)
        self.assertIn("itemz: unexpected key", repair)

    def test_make_repairs_unsafe_code(self):
        cases = instances.make(self.problem, self.ctx(["import subprocess\n" + GOOD, GOOD]), role="generator",
                               purpose="x", kind="validation", scales=[1.0], out_dir=self.dir / "v", seed=1)
        self.assertEqual([c.kind for c in cases], ["validation"])
        self.assertIn("`subprocess` is not allowed", self.fake.requests[1][1][-1]["content"])

    def test_make_fails(self):
        with self.assertRaises(GeneratorFailed) as caught:
            instances.make(self.problem, self.ctx([LOAD_ERROR, WRONG_KEYS]), role="generator", purpose="x",
                           kind="train", scales=[1.0], out_dir=self.dir / "f", seed=1, repairs=1)
        self.assertIn("no usable train instances after 2 attempt(s)", str(caught.exception))
        self.assertIsNone(json.loads((self.dir / "f" / "generator.json").read_text())["chosen"])

    def test_make_keeps_best_when_budget_runs_out(self):
        ctx = self.ctx([RANDOM_GLOBAL, GOOD], calls={"generator": 1})
        cases = instances.make(self.problem, ctx, role="generator", purpose="x", kind="train", scales=[1.0],
                               out_dir=self.dir / "b", seed=1)
        self.assertEqual(len(cases), 1)  # the flawed but usable first attempt; no second model call
        self.assertEqual(len(self.fake.requests), 1)
        self.assertTrue(Path(cases[0].path).is_file())

    # ----------------------------------------------------------------------------------------- signature

    def test_signature(self):
        self.assertEqual(signature({"a": [1, 2, 3], "b": "x"}), signature({"b": "y", "a": [7]}))
        self.assertNotEqual(signature({"a": 1}), signature({"a": 1.5}))
        self.assertEqual(signature([1, 2.5]), ("list", "float"))
        self.assertEqual(signature([]), ("list", None))
        self.assertEqual(signature({"1": {"x": 1}, "2": {"x": 2}}), signature({"7": {"x": 0}}))  # id-keyed maps
        self.assertEqual(signature({"N1": 1, "N2": 2})[0], "map")
        many = {f"k{c}": 1 for c in "abcdefghijklmn"}  # 14 keys over one type
        self.assertEqual(signature(many), ("map", "int"))
        self.assertEqual(signature({"x": [{"a": 1}, {"a": 1, "b": None}]})[1][0][1][1][0], "union")
        self.assertEqual(signature(None), "null")
        self.assertEqual(signature(True), "bool")
        self.assertIsInstance(hash(signature({"a": [{"b": [1, "s"]}]})), int)  # hashable


if __name__ == "__main__":
    unittest.main()
