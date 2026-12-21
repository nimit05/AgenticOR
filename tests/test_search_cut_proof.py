"""Sampled cut checks are never a general proof (issue register 15; fora/agents/cut_validator.py,
fora/agents/a4_research.py, the coordinator's admission step), offline on the toy knapsack MIP.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_search_cut_proof.py' -v

A generator whose first eight cuts are valid and whose ninth removes a feasible solution: the ninth cut is rejected
and the family is not approved. A family that is never refuted is still not approved by the validator's checks: it
needs A5's review of a general proof with its assumptions checked.
"""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from fora import coordinator, engine
from fora.agents import a4_research
from fora.types import HOLD, OK, PASS, Candidate, Review, Strengthening
from tests.search_fixtures import KNOWN_TINY, SearchCase, read
from tests.support import algo_python, toy_problem
from tests.test_coord_flow import Harness

VALIDATOR = Path(__file__).resolve().parent.parent / "fora" / "agents" / "cut_validator.py"

# The tiny instance: capacity 10, weights x[0]=5, x[1]=4, x[2]=6, x[3]=3. No three items fit together, and items 0 and
# 2 never fit together: the first eight cuts below hold for every feasible 0/1 point. The ninth, x[2] + x[3] <= 1,
# removes the feasible {2, 3} (weight 9), which neither known solution ({1, 3}, {0, 1}) uses: only an exact
# certificate of that very cut can catch it.
VALID_EIGHT = [
    '({"x[0]": 1.0}, "<=", 1.0, "pack")', '({"x[1]": 1.0}, "<=", 1.0, "pack")', '({"x[2]": 1.0}, "<=", 1.0, "pack")',
    '({"x[3]": 1.0}, "<=", 1.0, "pack")', '({"x[0]": 1.0, "x[2]": 1.0}, "<=", 1.0, "pack")',
    '({"x[0]": 1.0, "x[1]": 1.0, "x[3]": 1.0}, "<=", 2.0, "pack")',
    '({"x[1]": 1.0, "x[2]": 1.0, "x[3]": 1.0}, "<=", 2.0, "pack")',
    '({"x[0]": 1.0, "x[1]": 1.0, "x[2]": 1.0, "x[3]": 1.0}, "<=", 2.0, "pack")',
]
NINTH = '({"x[2]": 1.0, "x[3]": 1.0}, "<=", 1.0, "pack")'
ARGUMENT = "Every cut is a cover of the capacity row: no feasible point takes all of its items."


def generator(cuts: list[str]) -> str:
    return ("def separate(instance, point, round_index):\n    # EVOLVE-BLOCK-START\n    if round_index > 0:\n"
            "        return []\n    return [" + ", ".join(cuts) + "]\n    # EVOLVE-BLOCK-END\n")


class NinthCutValidator(SearchCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.tiny = next(c for c in self.problem.public if c.name == "tiny_instance")

    def run_validator(self, module: str, *extra: str) -> dict:
        program = self.tmp / f"program{len(list(self.tmp.glob('program*')))}.py"
        program.write_text(engine.compose(read("knapsack_mip.py"), module))
        out = self.tmp / f"{program.stem}.json"
        run = engine.run_helper(algo_python(), VALIDATOR, [str(program), self.tiny.path, str(out), "--time-limit", "30",
                                                          "--known", *KNOWN_TINY, *extra], timeout=90)
        self.assertFalse(run["timed_out"], run["output"])
        result = json.loads(out.read_text())
        self.assertTrue(result["ok"], result.get("error"))
        return result["families"]["pack"]

    def test_the_ninth_cut_is_rejected_and_the_family_is_not_certified(self):
        pack = self.run_validator(generator(VALID_EIGHT + [NINTH]), "--certify")
        self.assertEqual(pack["status"], "refuted")
        self.assertEqual(pack["violated_known"], 0)  # the known solutions cannot see it
        self.assertEqual((pack["distinct"], pack["certified"], pack["refuted"]), (9, 8, 1))
        ninth = pack["refuted_cuts"][0]
        self.assertEqual((ninth["index"], ninth["source"]), (8, "mip"))
        self.assertEqual(ninth["cut"]["coefs"], {"x[2]": 1.0, "x[3]": 1.0})
        chosen = sorted(n for n, v in pack["witness"]["point"].items() if v > 0.5)
        self.assertEqual(chosen, ["x[2]", "x[3]"])  # a feasible point the ninth cut removes
        self.assertIsNone(pack["scope"])

    def test_a_sample_of_eight_certifies_nothing(self):
        pack = self.run_validator(generator(VALID_EIGHT + [NINTH]), "--certify", "--max-certify", "8")
        self.assertEqual(pack["status"], "open")  # the ninth was never checked: no certificate
        self.assertEqual(pack["scope"], "sample")
        self.assertEqual((pack["certified"], pack["unchecked"]), (8, 1))

    def test_eight_valid_cuts_certify_this_use_only(self):
        pack = self.run_validator(generator(VALID_EIGHT), "--certify")
        self.assertEqual((pack["status"], pack["scope"]), ("certified", "instance"))
        self.assertEqual((pack["distinct"], pack["certified"], pack["unchecked"]), (8, 8, 0))
        self.assertTrue(any("not a proof" in n for n in pack["notes"]))


class NinthCutAdmission(SearchCase, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.tiny = next(c for c in self.problem.public if c.name == "tiny_instance")
        self.baseline = Candidate(solver=read("knapsack_mip.py"), origin="A2", method="mip", uses_mip=True,
                                  exports_model=True, formulation_version=1)

    def certify(self, cuts: list[str]) -> Strengthening:
        module = Strengthening(code=generator(cuts), families=["pack"], arguments={"pack": ARGUMENT})
        return a4_research.certify(self.problem, self.baseline, module, [self.tiny],
                                   {"tiny_instance": list(KNOWN_TINY)}, self.ctx())

    def test_the_ninth_cut_refutes_the_family_and_withholds_approval(self):
        module = self.certify(VALID_EIGHT + [NINTH])
        row = module.admission["pack"]
        self.assertEqual(row["status"], "refuted")
        self.assertEqual(row["refuted_cuts"][0]["index"], 8)
        self.assertEqual(json.loads(Path(row["witness"]).read_text())["refuted_cuts"][0]["index"], 8)
        self.assertFalse(module.admitted())

    def test_clean_checks_and_a_certificate_still_withhold_approval_without_a_reviewed_proof(self):
        module = self.certify(VALID_EIGHT)
        row = module.admission["pack"]
        self.assertEqual(row["status"], "open")
        self.assertEqual(list(row["certificates"]), ["tiny_instance"])  # this use only
        self.assertEqual(row["checks"]["instances"]["tiny_instance"]["certified"], 8)
        self.assertIsNone(row["proof"])
        self.assertFalse(module.admitted())
        self.assertFalse(replace(module, admission={"pack": row | {"status": "proved"}}).admitted())  # no proof: issue 15
        sound = Review("C4", PASS, "family pack", evidence={"verdict": {"verdict": "sound", "covered": True,
                                                                         "assumptions": ["0/1 variables"], "gaps": []}})
        proof = coordinator._proof_of(sound, "reviews/C4-1.json")
        proved = replace(module, admission={"pack": row | {"status": "proved", "proof": proof}})
        self.assertTrue(proved.admitted())


MODULE = Strengthening(code="# TAG:cuts\ndef separate(instance, point, round_index):\n    return []\n",
                       families=["pack"], arguments={"pack": ARGUMENT})


def checked(status: str, **extra) -> dict:
    """An admission row as a4_research.certify writes it."""
    return {"status": status, "instances": {"tiny_instance": "certified" if status != "refuted" else "refuted"},
            "checks": {"kind": "sample", "instances": {"tiny_instance": {
                "status": "certified", "scope": "instance", "distinct": 8, "checked": 8, "certified": 8, "open": 0,
                "unchecked": 0, "unmapped": 0, "malformed": 0}}},
            "certificates": {"tiny_instance": "every one of the 8 distinct cut(s) ... (this use only)"} if status != "refuted"
            else {}, "proof": None, **extra}


class CoordinatorAdmission(unittest.TestCase):
    """The coordinator's admission step: only a reviewed general proof with checked assumptions approves a family."""

    def setUp(self):
        self.h = Harness(self)
        state = coordinator.baseline_phase(self.h.problem, self.h.ctx)
        self.assertEqual(state["status"], "released")
        self.h.order.clear()
        self.h.evaluations.clear()

    @staticmethod
    def better(*tags, value=12.0):
        return lambda tag, c: (OK, value) if any(tag.startswith(t) for t in tags) else (OK, 10.0)

    def run_with(self, row: dict, review) -> dict:
        h = self.h
        h.applicable = True
        h.modules = [MODULE]
        h.mock_certify.side_effect = lambda p, b, m, cases, known, ctx: replace(m, admission={"pack": dict(row)})
        if review is not None:
            h.reviews["V"] = [review]
        h.outcome = self.better("m1b1+cuts")
        return coordinator.improve_phase(h.problem, h.ctx)

    def module_record(self) -> dict:
        return json.loads(next((self.h.ctx.run_dir / "research").rglob("module-1.json")).read_text())

    def test_a_refuted_family_is_rejected_without_a_review(self):
        state = self.run_with(checked("refuted", refuted_cuts=[{"index": 8, "source": "mip"}], witness="w.json"), None)
        self.assertNotIn("review_validity", self.h.names())
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "refuted"})
        self.assertNotEqual(state["incumbent"]["origin"], "A2+A4")

    def test_a_validator_certified_family_is_not_approved_without_a_reviewed_proof(self):
        """Before: a family the validator called "certified" (its first eight cuts) skipped A5 and entered the solver."""
        state = self.run_with(checked("certified"), HOLD)
        self.assertIn("review_validity", self.h.names())
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "open"})
        comparison = json.loads((self.h.ctx.run_dir / "comparison.json").read_text())
        self.assertEqual({r["variant"]: r for r in comparison["rows"]}["C"]["skipped"], "no admitted A4 module")
        row = self.module_record()["admission"]["pack"]
        self.assertEqual(row["validator_status"], "certified")
        self.assertFalse(row["proof"]["accepted"])

    def test_a_pass_without_checked_assumptions_is_not_a_proof(self):
        unchecked = Review("C4", PASS, "family pack", evidence={"verdict": {"verdict": "sound", "covered": False,
                                                                             "assumptions": ["0/1 variables"], "gaps": []}})
        state = self.run_with(checked("open"), unchecked)
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "open"})

    def test_a_reviewed_general_proof_approves_the_family_and_is_recorded_apart_from_the_checks(self):
        sound = Review("C4", PASS, "family pack", untested=["The proof relies on: 0/1 variables"],
                       evidence={"verdict": {"verdict": "sound", "covered": True, "assumptions": ["0/1 variables"],
                                             "gaps": []}})
        state = self.run_with(checked("open"), sound)
        self.assertEqual(state["hypotheses"], [])
        row = self.module_record()["admission"]["pack"]
        self.assertEqual(row["status"], "proved")
        self.assertEqual((row["proof"]["kind"], row["proof"]["accepted"]), ("general proof (reviewed)", True))
        self.assertEqual(row["proof"]["assumptions"], ["0/1 variables"])
        self.assertEqual(list(row["certificates"]), ["tiny_instance"])  # the checks stay what they are: evidence
        self.assertEqual(row["checks"]["kind"], "sample")


if __name__ == "__main__":
    unittest.main()
