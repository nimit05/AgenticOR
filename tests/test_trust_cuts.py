"""Issue 15 (issue register, P1): a refuted or unrecognized cut family cannot bypass admission. Offline on the toy
knapsack MIP (the fixed validator runs; A5's C4 review is a test double, no model).

    starter/.venv/bin/python -B -m unittest tests.test_trust_cuts -v

Acceptance: reject (a) a refuted extra (undeclared) family, (b) an unrecognized family (cuts tagged with a family the
module never declared), (c) a missing verdict (a bare PASS), (d) an invalid ninth cut after eight valid ones (wherever it
comes in the validator's output, and also when the validator stopped short of it). A fully declared module with reviewed
proofs and matching assumptions passes, and at run time only its admitted families reach the model.
"""

import json
import runpy
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator
from fora.agents import a4_research
from fora.types import OK, PASS, Candidate, Review, Strengthening
from tests.search_fixtures import KNOWN_TINY, SearchCase, read
from tests.support import toy_problem
from tests.test_coord_flow import Harness
from tests.test_search_cut_proof import ARGUMENT, NINTH, VALID_EIGHT, checked

REAL_CERTIFY = a4_research.certify  # the coordinator harness mocks it; some tests below run the real one
SOUND = {"verdict": "sound", "covered": True, "assumptions": ["0/1 variables"], "gaps": []}
# x[1] + x[3] <= 1 removes the known feasible solution {1, 3}; x[0] <= 1 holds for every 0/1 point.
EXTRA_REFUTED = '({"x[1]": 1.0, "x[3]": 1.0}, "<=", 1.0, "extra")'
GHOST_VALID = '({"x[0]": 1.0}, "<=", 1.0, "ghost")'
# 200 valid cuts x[0] <= 1 + k (distinct by rhs): the old validator kept the first 200 distinct cuts of a family only.
FILLER = [f'({{"x[0]": 1.0}}, "<=", {1.0 + k}, "pack")' for k in range(1, 201)]


def sound_review(family: str = "pack") -> Review:
    """A5's C4 PASS as review_validity writes it: the structured verdict travels in the evidence."""
    return Review("C4", PASS, f"family {family}", untested=["The proof relies on: 0/1 variables"],
                  evidence={"verdict": dict(SOUND)})


def module_of(cuts: list[str], families=("pack",), extra: str = "") -> Strengthening:
    code = ("# TAG:cuts\ndef separate(instance, point, round_index):\n    # EVOLVE-BLOCK-START\n"
            + extra + "    if round_index > 0:\n        return []\n    return [" + ", ".join(cuts)
            + "]\n    # EVOLVE-BLOCK-END\n")
    return Strengthening(code=code, families=list(families), arguments={f: ARGUMENT for f in families})


def accept(module: Strengthening, family: str = "pack") -> Strengthening:
    """What _Run.admit writes for a family once A5 accepted its general proof (C4)."""
    row = module.admission[family]
    proof = coordinator._proof_of(sound_review(family), "reviews/C4-1.json")
    module.admission[family] = {**row, "status": "proved", "proof": proof, "review": "reviews/C4-1.json"}
    return module


class CertifiedFamilies(SearchCase, unittest.TestCase):
    """a4_research.certify with the real fixed validator on the tiny knapsack instance, then the final admission check."""

    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.tiny = next(c for c in self.problem.public if c.name == "tiny_instance")
        self.baseline = Candidate(solver=read("knapsack_mip.py"), origin="A2", method="mip", uses_mip=True,
                                  exports_model=True, formulation_version=1)

    def certify(self, module: Strengthening) -> Strengthening:
        return a4_research.certify(self.problem, self.baseline, module, [self.tiny],
                                   {"tiny_instance": list(KNOWN_TINY)}, self.ctx())

    def test_a_refuted_undeclared_family_rejects_the_module(self):
        """(a) Before: the declared "pack" was proved and admitted() ignored the refuted, undeclared "extra"."""
        module = self.certify(module_of(VALID_EIGHT + [EXTRA_REFUTED]))
        self.assertEqual(module.admission["extra"]["status"], "refuted")
        self.assertNotEqual(module.admission["pack"]["status"], "refuted")
        self.assertFalse(accept(module).admitted())

    def test_an_unrecognized_family_rejects_the_module(self):
        """(b) Before: cuts tagged "ghost" (never declared, valid on this instance) did not count."""
        module = self.certify(module_of(VALID_EIGHT + [GHOST_VALID]))
        self.assertIn("ghost", module.admission)
        self.assertNotEqual(module.admission["ghost"]["status"], "refuted")
        self.assertFalse(accept(module).admitted())

    def test_an_invalid_ninth_cut_after_eight_valid_ones_refutes_the_family(self):
        """(d) The ninth cut removes a feasible point only an exact certificate finds."""
        module = self.certify(module_of(VALID_EIGHT + [NINTH]))
        row = module.admission["pack"]
        self.assertEqual(row["status"], "refuted")
        self.assertEqual(row["refuted_cuts"][0]["index"], 8)
        self.assertFalse(module.admitted())

    def test_an_invalid_cut_after_the_first_two_hundred_still_refutes_the_family(self):
        """(d) Every cut is checked, not a capped prefix. Before: the validator kept the first 200 distinct cuts of a
        family, the rest were "dropped" unchecked, and the family stayed open for C4."""
        module = self.certify(module_of(FILLER + VALID_EIGHT + [NINTH]))
        row = module.admission["pack"]
        self.assertEqual(row["status"], "refuted", row)
        self.assertEqual(row["refuted_cuts"][0]["index"], 208)
        self.assertFalse(module.admitted())

    def test_a_proved_row_without_a_sound_verdict_is_not_admitted(self):
        """(c) The final check itself: "proved" needs the reviewed proof with verdict "sound", covered, no gaps."""
        module = self.certify(module_of(VALID_EIGHT))
        row = module.admission["pack"]
        for proof in (None, {"accepted": True}, {"accepted": True, "verdict": None, "covered": None, "gaps": []},
                      {"accepted": True, "verdict": "sound", "covered": False, "gaps": []},
                      {"accepted": True, "verdict": "sound", "covered": True, "gaps": ["n is even"]}):
            bare = replace(module, admission={"pack": {**row, "status": "proved", "proof": proof}})
            self.assertFalse(bare.admitted(), proof)

    def test_an_exception_before_the_first_cut_is_inconclusive(self):
        """Plan task 12: separate() raises before any cut, so the validator saw no family at all. Before: the declared
        family was "open" with no checks (fully_checked over nothing) and a sound C4 review admitted it."""
        module = self.certify(module_of(VALID_EIGHT, extra="    raise RuntimeError('separator failed')\n"))
        row = module.admission["pack"]
        self.assertEqual(row["status"], "inconclusive", row)
        self.assertTrue(row["inconclusive"])
        self.assertIn("separate() raised", " ".join(row["incomplete"]))
        self.assertFalse(accept(module).admitted())

    def test_an_invalid_cut_after_eight_valid_ones_and_a_later_exception_still_refutes(self):
        """The ninth cut is refuted although separate() raises in the next round: checks of what was generated count."""
        late = "    if round_index == 1:\n        raise RuntimeError('late failure')\n"
        code = module_of(VALID_EIGHT + [NINTH], extra=late).code.replace("    if round_index > 0:\n        return []\n", "")
        module = self.certify(Strengthening(code=code, families=["pack"], arguments={"pack": ARGUMENT}))
        self.assertEqual(module.admission["pack"]["status"], "refuted")
        self.assertEqual(module.admission["pack"]["refuted_cuts"][0]["index"], 8)
        self.assertFalse(accept(module).admitted())

    def test_a_fully_declared_module_with_a_reviewed_proof_is_admitted(self):
        module = self.certify(module_of(VALID_EIGHT))
        self.assertEqual(set(module.admission), {"pack"})
        self.assertFalse(module.admitted())  # checks alone never approve
        self.assertTrue(accept(module).admitted())


def sample_output(case: str) -> dict:
    """A validator output that stopped certifying after eight cuts (a sample): the ninth was never checked."""
    return {"ok": True, "error": None, "case": case, "separate_errors": [], "known_errors": [], "known_checked": 2,
            "families": {"pack": {"status": "open", "scope": "sample", "cuts": 9, "distinct": 9, "checked": 8,
                                  "violated_known": 0, "certified": 8, "refuted": 0, "open": 0, "unchecked": 1,
                                  "unmapped": 0, "malformed": 0, "refuted_cuts": [], "witness": None,
                                  "notes": ["8 of 9 distinct cut(s) certified: a sample check"]}}}


def crashed_output(case: str) -> dict:
    """A validator run that failed after refuting the ninth cut (its partial output is kept)."""
    row = sample_output(case)["families"]["pack"] | {"status": "open", "scope": None, "checked": 9, "refuted": 1,
                                                     "unchecked": 0,
                                                     "refuted_cuts": [{"index": 8, "source": "mip", "violation": 1.0}],
                                                     "witness": {"source": "mip", "violation": 1.0}}
    return {"ok": False, "error": "RuntimeError: the solver failed\n", "case": case, "separate_errors": [],
            "known_errors": [], "families": {"pack": row}}


def raised_output(case: str) -> dict:
    """A validator run in which separate() raised in its first round: no cut, no family, ok otherwise."""
    return {"ok": True, "error": None, "case": case, "separate_errors": ["RuntimeError: separator failed"],
            "known_errors": [], "known_checked": 2, "families": {}}


def failed_output(case: str) -> dict:
    """A validator run that failed (timed out) before any family was reported."""
    return {"ok": False, "error": "validator timed out", "case": case, "separate_errors": [], "known_errors": [],
            "families": {}}


class CoordinatorAdmission(unittest.TestCase):
    """_Run.admit (C4) with the coordinator harness: A5's C4 review is a test double."""

    def setUp(self):
        self.h = Harness(self)
        state = coordinator.baseline_phase(self.h.problem, self.h.ctx)
        self.assertEqual(state["status"], "released")
        self.h.order.clear()
        self.h.evaluations.clear()

    def run_with(self, module: Strengthening, certify, reviews: list) -> dict:
        h = self.h
        h.applicable = True
        h.modules = [module]
        h.mock_certify.side_effect = certify
        h.reviews["V"] = list(reviews)
        h.outcome = lambda tag, c: (OK, 12.0) if tag.startswith("m1b1+cuts") else (OK, 10.0)
        return coordinator.improve_phase(h.problem, h.ctx)

    @staticmethod
    def rows(admission: dict):
        return lambda p, b, m, cases, known, ctx: replace(m, admission={f: dict(r) for f, r in admission.items()})

    def module_record(self) -> dict:
        return json.loads(next((self.h.ctx.run_dir / "research").rglob("module-1.json")).read_text())

    def assert_excluded(self, state: dict):
        self.assertNotEqual(state["incumbent"]["origin"], "A2+A4")
        self.assertEqual(len(state["hypotheses"]), 1, state["hypotheses"])
        comparison = json.loads((self.h.ctx.run_dir / "comparison.json").read_text())
        self.assertEqual({r["variant"]: r for r in comparison["rows"]}["C"]["skipped"], "no admitted A4 module")

    def test_a_refuted_extra_family_is_rejected(self):
        """(a) Before: "pack" got a sound review and the module entered the solver beside the refuted "extra"."""
        state = self.run_with(module_of(VALID_EIGHT + [EXTRA_REFUTED]),
                              self.rows({"pack": checked("open"), "extra": checked("refuted", witness="w.json")}),
                              [sound_review()])
        self.assert_excluded(state)

    def test_an_unrecognized_family_is_rejected(self):
        """(b) Before: an undeclared family the validator saw (not refuted) was never reviewed and never counted."""
        state = self.run_with(module_of(VALID_EIGHT + [GHOST_VALID]),
                              self.rows({"pack": checked("open"), "ghost": checked("open")}),
                              [sound_review(), sound_review("ghost")])
        self.assert_excluded(state)

    def test_a_pass_without_a_verdict_is_not_a_proof(self):
        """(c) Before: a PASS with no structured verdict was accepted as a proof."""
        state = self.run_with(module_of(VALID_EIGHT), self.rows({"pack": checked("open")}),
                              [Review("C4", PASS, "family pack")])
        self.assert_excluded(state)
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "open"})
        self.assertFalse(self.module_record()["admission"]["pack"]["proof"]["accepted"])

    def test_a_validator_that_stopped_after_eight_cuts_cannot_admit_the_family(self):
        """(d) The real certify reading a validator output whose ninth cut was never checked. Before: "open", then
        approved by the C4 PASS."""
        with mock.patch.object(a4_research, "_validate",
                               side_effect=lambda ctx, source, items, **kw: [sample_output(i["case"]) for i in items]):
            state = self.run_with(module_of(VALID_EIGHT + [NINTH]), REAL_CERTIFY, [sound_review()])
        self.assert_excluded(state)
        self.assertNotIn("review_validity", self.h.names())

    def test_a_refutation_in_a_failed_validator_run_still_refutes(self):
        """(d) Before: a validator error hid the refutation it had already found (the family stayed open for C4)."""
        with mock.patch.object(a4_research, "_validate",
                               side_effect=lambda ctx, source, items, **kw: [crashed_output(i["case"]) for i in items]):
            state = self.run_with(module_of(VALID_EIGHT + [NINTH]), REAL_CERTIFY, [sound_review()])
        self.assert_excluded(state)
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "refuted"})
        self.assertEqual(self.module_record()["admission"]["pack"]["refuted_cuts"][0]["index"], 8)

    def assert_inconclusive(self, output, status: str):
        with mock.patch.object(a4_research, "_validate",
                               side_effect=lambda ctx, source, items, **kw: [output(i["case"]) for i in items]):
            state = self.run_with(module_of(VALID_EIGHT), REAL_CERTIFY, [sound_review()])
        self.assert_excluded(state)
        self.assertNotIn("review_validity", self.h.names())
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": status})

    def test_a_separator_exception_before_the_first_cut_rejects_the_module_before_c4(self):
        """Plan task 12: the real certify on validator outputs where separate() raised before any family was checked.
        Before: "open" with no checks, reviewed at C4 and admitted."""
        self.assert_inconclusive(raised_output, "inconclusive")

    def test_a_validator_failure_with_no_family_checked_rejects_the_module_before_c4(self):
        self.assert_inconclusive(failed_output, "inconclusive")

    def test_a_fully_declared_module_with_reviewed_proofs_is_admitted(self):
        state = self.run_with(module_of(VALID_EIGHT), self.rows({"pack": checked("open")}), [sound_review()])
        self.assertEqual(state["hypotheses"], [])
        self.assertEqual(state["incumbent"]["origin"], "A2+A4")
        proof = self.module_record()["admission"]["pack"]["proof"]
        self.assertEqual((proof["accepted"], proof["covered"], proof["gaps"]), (True, True, []))
        self.assertEqual(proof["assumptions"], ["0/1 variables"])

    def test_only_the_admitted_families_reach_the_model_at_run_time(self):
        """Run time: the released program's separate() drops a cut whose family was never admitted (here one the module
        emits only in a later round, so the checks never saw it). Before: it reached the solver's model."""
        late = '    if round_index == 1:\n        return [({"x[0]": 1.0}, "<=", 0.0, "ghost"), ' + VALID_EIGHT[0] + "]\n"
        state = self.run_with(module_of(VALID_EIGHT, extra=late), self.rows({"pack": checked("open")}),
                              [sound_review()])
        self.assertEqual(state["incumbent"]["origin"], "A2+A4")
        released = self.h.tmp / "released_solve.py"
        released.write_text(self.h.released_source())
        separate = runpy.run_path(str(released), run_name="released")["separate"]
        self.assertEqual(len(separate({}, {}, 0)), 8)
        self.assertEqual([cut[3] for cut in separate({}, {}, 1)], ["pack"])


class EvaluatorInconclusive(unittest.TestCase):
    """Plan task 12: the search's evaluator (fora.evolve_eval, run by the OpenEvolve workers) never scores a module
    whose checks saw nothing because separate() raised or the validator failed: fitness 0, "inconclusive" as an
    artifact for the next prompt. A clean run that produced no cut is still evidence (scored as before)."""

    JOB = {"fixed_solver": read("knapsack_mip.py"), "families": ["pack"], "validate": [{"case": "tiny_instance"}],
           "cases": [], "direction": "maximize"}

    def evaluate(self, outputs):
        from fora import evolve_eval

        with mock.patch.object(evolve_eval, "validate_module", return_value=outputs), \
                mock.patch.object(evolve_eval, "run_cases", side_effect=AssertionError("must not run")), \
                mock.patch.object(evolve_eval, "screen", return_value=None):
            return evolve_eval.evaluate_strengthening(dict(self.JOB), module_of(VALID_EIGHT).code)

    def test_a_separator_exception_or_a_failed_validator_with_no_family_scores_zero(self):
        for output in (raised_output, failed_output):
            with self.subTest(output.__name__):
                metrics, artifacts, _extra = self.evaluate([output("tiny_instance")])
                self.assertEqual((metrics["combined_score"], metrics["inconclusive"]), (0.0, 1.0))
                self.assertIn("inconclusive", artifacts["validity"])


if __name__ == "__main__":
    unittest.main()
