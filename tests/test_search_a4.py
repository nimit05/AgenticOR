"""A4: applicability, the seed module (scripted model), the OpenEvolve search over separate() with the
fixed validator (fake replies through FORA_FAKE_REPLIES) and certification, on the toy knapsack MIP."""

import json
import unittest
from pathlib import Path
from unittest import mock

from fora.agents import a4_research
from fora.types import Candidate, Strengthening
from tests.search_fixtures import KNOWN_TINY, SearchCase, as_json_reply, diff, formulation, read, references, train_cases
from tests.support import Script, toy_problem

COVER_LINE = '            cuts.append(({v: 1.0 for v in cover}, "<=", float(len(cover) - 1), "cover"))'
BAD_LINE = '            cuts.append(({v: 1.0 for v in weights}, "<=", 1.0, "cover"))'
MORE_CUTS = diff("    max_cuts = 5", "    max_cuts = 10", "Allow more cuts per round.")
INVALID = diff(COVER_LINE, COVER_LINE + "\n" + BAD_LINE, "Add a stronger aggregate cut.")
COVER_ARGUMENT = ("Derived from the capacity row: a set C with total weight above the capacity cannot be chosen "
                  "completely, so sum_{i in C} x_i <= |C| - 1 for every feasible 0/1 solution.")


def seed_reply(module: str, family: str, argument: str) -> str:
    return as_json_reply({"families": [family], "arguments": {family: argument}}) + f"\n```python\n{module}\n```\n"


class A4Test(SearchCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.cases = train_cases(self.problem)
        self.tiny = next(c for c in self.cases if c.name == "tiny_instance")
        self.baseline = Candidate(solver=read("knapsack_mip.py"), origin="A2", method="mip", uses_mip=True,
                                  exports_model=True, formulation_version=1)
        self.known = {"tiny_instance": list(KNOWN_TINY)}
        self.formulation = formulation(["cover inequalities of the capacity row"])

    def test_applicable_only_to_mip_solvers_that_export_their_model(self):
        self.assertTrue(a4_research.applicable(self.baseline))
        greedy = Candidate(solver=read("greedy.py"), origin="A2", uses_mip=True)
        self.assertFalse(a4_research.applicable(greedy))
        self.assertFalse(a4_research.applicable(Candidate(solver=self.baseline.solver, origin="A2", uses_mip=False)))
        defines = self.baseline.solver + "\n\ndef separate(instance, point, round_index):\n    return []\n"
        self.assertFalse(a4_research.applicable(Candidate(solver=defines, origin="A2", uses_mip=True)))
        self.assertIn("def export_model", a4_research.model_interface(self.baseline.solver))

    def test_seed_module_feeds_back_a_refuted_family_and_accepts_a_valid_one(self):
        fake = Script({"a4": [seed_reply(read("bad_cuts.py"), "clique", "every pair conflicts"),
                              seed_reply(read("cover_cuts.py"), "cover", COVER_ARGUMENT)]})
        ctx = self.ctx(fake)
        seed = a4_research.seed_module(self.problem, self.formulation, self.baseline, ctx,
                                       known=self.known, cases=[self.tiny])
        self.assertIsNotNone(seed)
        self.assertEqual(seed.families, ["cover"])
        self.assertIn("capacity row", seed.arguments["cover"])
        self.assertEqual(seed.admission, {})
        self.assertEqual(ctx.budget.used["a4"], 2)
        feedback = fake.requests[1][1][-1]["content"]
        self.assertIn("cuts off a known feasible solution", feedback)
        self.assertIn("clique", feedback)

    def test_seed_module_uses_baseline_solutions_when_none_are_known(self):
        fake = Script({"a4": [seed_reply(read("cover_cuts.py"), "cover", COVER_ARGUMENT)]})
        ctx = self.ctx(fake)
        seed = a4_research.seed_module(self.problem, self.formulation, self.baseline, ctx)
        self.assertIsNotNone(seed)
        self.assertTrue(list((ctx.run_dir / "research" / "seed_known").glob("*.json")))
        self.assertTrue(seed.metrics["validated_on"])

    def test_seed_module_gives_up_when_no_family_survives(self):
        bad = seed_reply(read("bad_cuts.py"), "clique", "every pair conflicts")
        ctx = self.ctx(Script({"a4": [bad, bad]}))
        self.assertIsNone(a4_research.seed_module(self.problem, self.formulation, self.baseline, ctx,
                                                  known=self.known, cases=[self.tiny]))
        self.assertEqual(ctx.budget.used["a4"], 2)

    def test_research_rejects_invalid_cuts_and_returns_valid_modules(self):
        self.script({"a4": [MORE_CUTS, INVALID]})
        fake = Script({"a4": [seed_reply(read("cover_cuts.py"), "cover", COVER_ARGUMENT)]})
        ctx = self.ctx(fake)
        refs = references(self.problem, self.baseline.solver, self.cases, ctx)
        out = ctx.run_dir / "research"
        modules = a4_research.research(self.problem, self.formulation, self.baseline, self.cases, refs,
                                       self.known, ctx, out_dir=out, iterations=2)
        self.assertEqual(ctx.budget.used["a4"], 3)  # one seed call in-process + two search calls
        self.assertTrue(modules)
        for module in modules:
            self.assertIsInstance(module, Strengthening)
            self.assertNotIn(BAD_LINE.strip(), module.code)
            self.assertEqual(module.families, ["cover"])
            self.assertGreater(module.metrics["train_quality"], 0)
            self.assertIn("bound_gain", module.metrics)
            self.assertEqual(module.admission, {})
        result = json.loads((out / "result.json").read_text())
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["calls"], 2)
        rejected = [p for p in result["programs"] if BAD_LINE.strip() in p["code"]]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["metrics"]["combined_score"], 0.0)
        self.assertIn("cuts off a known feasible solution", rejected[0]["artifacts"]["validity"])
        valid = [p for p in result["programs"] if "max_cuts = 10" in p["code"]]
        self.assertEqual(len(valid), 1)
        self.assertGreater(valid[0]["metrics"]["bound_gain"], 0)

    def test_research_without_known_solutions_certifies_cuts_exactly(self):
        self.script({"a4": [INVALID]})
        ctx = self.ctx()
        refs = references(self.problem, self.baseline.solver, self.cases, ctx)
        seed = Strengthening(code=read("cover_cuts.py"), families=["cover"], arguments={"cover": COVER_ARGUMENT})
        out = ctx.run_dir / "research"
        with mock.patch.object(a4_research, "_baseline_known", return_value={}):
            modules = a4_research.research(self.problem, self.formulation, self.baseline, self.cases, refs, {},
                                           ctx, out_dir=out, iterations=1, seed=seed)
        self.assertTrue(json.loads((out / "job.json").read_text())["validate_certify"])
        self.assertEqual([m.code for m in modules], [seed.code])
        result = json.loads((out / "result.json").read_text())
        rejected = [p for p in result["programs"] if BAD_LINE.strip() in p["code"]]
        self.assertEqual(rejected[0]["metrics"]["combined_score"], 0.0)
        self.assertIn('"source": "mip"', rejected[0]["artifacts"]["validity"])

    def test_certify_records_certificates_of_the_valid_family_and_refutes_the_invalid_one(self):
        """Issue 15: every cut generated on the checked instances is certified, but that certifies those uses only:
        the family stays open (not admitted) until A5 reviews its general proof (the coordinator's C4)."""
        ctx = self.ctx()
        good = Strengthening(code=read("cover_cuts.py"), families=["cover"], arguments={"cover": COVER_ARGUMENT})
        a4_research.certify(self.problem, self.baseline, good, self.cases, self.known, ctx)
        row = good.admission["cover"]
        self.assertEqual(row["status"], "open")
        self.assertEqual(row["instances"], {"tiny_instance": "certified", "large_instance_1": "certified"})
        self.assertEqual(set(row["certificates"]), {"tiny_instance", "large_instance_1"})
        self.assertEqual(row["checks"]["kind"], "sample")
        self.assertTrue(all(c["scope"] == "instance" and c["certified"] == c["distinct"]
                            for c in row["checks"]["instances"].values()))
        self.assertIsNone(row["proof"])
        self.assertFalse(good.admitted())

        bad = Strengthening(code=read("bad_cuts.py"), families=["clique"], arguments={"clique": "none"})
        a4_research.certify(self.problem, self.baseline, bad, [self.tiny], {}, ctx)
        row = bad.admission["clique"]
        self.assertEqual(row["status"], "refuted")
        witness = json.loads(Path(row["witness"]).read_text())
        self.assertEqual(witness["witness"]["source"], "mip")
        self.assertFalse(bad.admitted())


if __name__ == "__main__":
    unittest.main()
