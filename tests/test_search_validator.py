"""The fixed cut validator (fora/agents/cut_validator.py) on the toy knapsack MIP fixture."""

import json
import unittest
from pathlib import Path

from fora import engine
from tests.search_fixtures import KNOWN_TINY, SearchCase, read
from tests.support import algo_python, toy_problem

VALIDATOR = Path(__file__).resolve().parent.parent / "fora" / "agents" / "cut_validator.py"


class ValidatorTest(SearchCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.tiny = next(c for c in self.problem.public if c.name == "tiny_instance")
        self.large = next(c for c in self.problem.public if c.name == "large_instance_1")

    def run_validator(self, module: str, instance: str, *extra: str) -> dict:
        program = self.tmp / f"program{len(list(self.tmp.glob('program*')))}.py"
        program.write_text(engine.compose(read("knapsack_mip.py"), module))
        out = self.tmp / f"{program.stem}.json"
        run = engine.run_helper(algo_python(), VALIDATOR, [str(program), instance, str(out), "--time-limit", "20", *extra],
                                timeout=60)
        self.assertFalse(run["timed_out"], run["output"])
        result = json.loads(out.read_text())
        self.assertTrue(result["ok"], result.get("error"))
        return result

    def test_valid_cover_cuts_pass_known_solutions_and_tighten_the_bound(self):
        result = self.run_validator(read("cover_cuts.py"), self.tiny.path, "--known", *KNOWN_TINY)
        cover = result["families"]["cover"]
        self.assertEqual(cover["status"], "open")  # not refuted; certification needs --certify
        self.assertGreater(cover["cuts"], 0)
        self.assertEqual(cover["violated_known"], 0)
        self.assertEqual(result["known_checked"], 2)
        self.assertEqual(result["known_errors"], [])
        self.assertGreater(result["bound_gain"], 0)
        self.assertLess(result["final_bound"], result["bound0"])  # maximize: cuts lower the LP bound
        self.assertGreater(result["rounds"][0]["violated"], 0)

    def test_valid_cover_cuts_are_certified(self):
        for case in (self.tiny, self.large):
            result = self.run_validator(read("cover_cuts.py"), case.path, "--certify")
            cover = result["families"]["cover"]
            self.assertEqual(cover["status"], "certified", (case.name, cover))
            self.assertEqual(cover["refuted"], 0)
            self.assertIsNone(cover["witness"])

    def test_invalid_family_is_refuted_by_a_known_solution(self):
        result = self.run_validator(read("bad_cuts.py"), self.tiny.path, "--known", *KNOWN_TINY)
        clique = result["families"]["clique"]
        self.assertEqual(clique["status"], "refuted")
        self.assertGreaterEqual(clique["violated_known"], 1)
        self.assertEqual(clique["witness"]["source"], "known")
        self.assertGreater(clique["witness"]["violation"], 0)

    def test_invalid_family_is_refuted_by_an_exact_witness(self):
        result = self.run_validator(read("bad_cuts.py"), self.tiny.path, "--certify")
        clique = result["families"]["clique"]
        self.assertEqual(clique["status"], "refuted")
        witness = clique["witness"]
        self.assertEqual(witness["source"], "mip")
        # the witness is an integer-feasible point of the knapsack that violates the cut
        items = {f"x[{it['id']}]": it for it in json.loads(Path(self.tiny.path).read_text())["items"]}
        chosen = [n for n, v in witness["point"].items() if v > 0.5]
        self.assertLessEqual(sum(items[n]["weight"] for n in chosen), 10)
        self.assertGreater(len(chosen), 1)

    def test_unmapped_malformed_and_raising_modules_are_reported(self):
        module = '''
def separate(instance, point, round_index):
    # EVOLVE-BLOCK-START
    if round_index == 0:
        return [({"y[0]": 1.0}, "<=", 0.0, "ghost"), ("not a cut",), ({"x[0]": 1.0}, "<", 0.0, "odd")]
    raise RuntimeError("separation exploded")
    # EVOLVE-BLOCK-END
'''
        result = self.run_validator(module, self.tiny.path, "--known", *KNOWN_TINY)
        self.assertEqual(result["families"]["ghost"]["unmapped"], 1)
        self.assertEqual(result["families"]["odd"]["malformed"], 1)
        self.assertEqual(result["families"]["?"]["malformed"], 1)
        self.assertEqual(result["separate_errors"], [])  # round 0 returned no addable cut: the loop stopped
        raising = module.replace("if round_index == 0:", "if round_index < 0:")
        result = self.run_validator(raising, self.tiny.path, "--known", *KNOWN_TINY)
        self.assertIn("separation exploded", result["separate_errors"][0])
        self.assertEqual(result["families"], {})

    def test_known_solution_that_breaks_the_model_is_not_a_witness(self):
        broken = self.tmp / "overweight.json"
        broken.write_text(json.dumps({"objective_value": 130.0, "chosen": [0, 1, 2, 3]}))
        result = self.run_validator(read("bad_cuts.py"), self.tiny.path, "--known", str(broken))
        self.assertEqual(result["known_checked"], 0)
        self.assertIn("does not satisfy the exported model", result["known_errors"][0])
        self.assertEqual(result["families"]["clique"]["violated_known"], 0)


if __name__ == "__main__":
    unittest.main()
