"""A2 (build / repair / integrate) with the fake model on the toy knapsack fixture. Solvers really run in
the algorithm environment on the smallest public case (time limit 5 s)."""

import json
import unittest

from fora import llm
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.types import OK, REVISE, Candidate, Finding, Report, Review, RunResult
from tests.support import Script, make_ctx, toy_problem
from tests.test_a1a2_samples import (BAD_NAMES_MODULE, COVER_MODULE, CRASH, GREEDY, GREEDY_V2, MIP_SOLVER,
                                     a2_reply, formulation_json)


def last_user(request) -> str:
    return request[1][-1]["content"]


class A2Test(unittest.TestCase):
    def setUp(self):
        self.problem = toy_problem()
        self.formulation = a1.parse_formulation(formulation_json(), version=1)
        self.greedy = self.formulation.methods[0]
        self.mip = self.formulation.methods[1]

    def tearDown(self):
        llm.set_responder(None)


class BuildTest(A2Test):
    def test_crash_is_repaired(self):
        fake = Script({"a2": [a2_reply(CRASH), a2_reply(GREEDY)]})
        ctx = make_ctx(fake)
        candidate = a2.build(self.problem, self.formulation, self.greedy, ctx)

        self.assertEqual([r[0] for r in fake.requests], ["a2:build", "a2:fix"])
        build_prompt = last_user(fake.requests[0])
        for needle in ("SOLVER CONTRACT", "Published feasibility checker", "greedy-ratio", "C1 [R1]",
                       "tiny_instance", "EVOLVE-BLOCK-START"):
            self.assertIn(needle, build_prompt)
        self.assertNotIn("MIP EXTENSION", build_prompt)
        fix = last_user(fake.requests[1])
        self.assertIn("status: crash", fix)
        self.assertIn("index bug in the decoder", fix)  # log tail

        self.assertEqual((candidate.origin, candidate.parent, candidate.method), ("A2", None, "greedy-ratio"))
        self.assertEqual(candidate.solver, GREEDY)  # extracted verbatim
        self.assertEqual(candidate.metrics["first_run"]["status"], OK)
        self.assertEqual(candidate.metrics["first_run"]["objective"], 90.0)
        self.assertEqual([h["status"] for h in candidate.metrics["history"]], ["crash", OK])
        self.assertEqual(candidate.metrics["gaps"], [])
        self.assertEqual(candidate.mapping["R1"], "solve: load check")
        self.assertFalse(candidate.uses_mip or candidate.exports_model)
        self.assertEqual(candidate.formulation_version, 1)
        saved = json.loads((ctx.run_dir / "a2" / f"candidate-{candidate.id}.json").read_text())
        self.assertEqual(saved["id"], candidate.id)
        self.assertTrue((ctx.run_dir / "solutions" / candidate.id / "tiny_instance.json").is_file())

    def test_build_fails_after_the_repair_budget(self):
        no_code = "I would use a greedy method."
        fake = Script({"a2": [a2_reply(CRASH), no_code]})
        ctx = make_ctx(fake, overrides={"budget": {"repairs": 1}})
        with self.assertRaises(a2.BuildFailed) as caught:
            a2.build(self.problem, self.formulation, self.greedy, ctx)
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(caught.exception.report.results[0].status, "crash")

    def test_mip_method_detects_the_model_export(self):
        ctx = make_ctx(Script({"a2": [a2_reply(MIP_SOLVER)]}))
        candidate = a2.build(self.problem, self.formulation, self.mip, ctx)
        self.assertTrue(candidate.uses_mip and candidate.exports_model)
        self.assertEqual(candidate.metrics["first_run"]["objective"], 90.0)

    def test_missing_mip_extension_is_requested_then_kept_as_fallback(self):
        fake = Script({"a2": [a2_reply(GREEDY), a2_reply(GREEDY_V2)]})
        ctx = make_ctx(fake, overrides={"budget": {"repairs": 1}})
        candidate = a2.build(self.problem, self.formulation, self.mip, ctx)
        self.assertIn("MIP EXTENSION", last_user(fake.requests[0]))
        self.assertIn("export_model()", last_user(fake.requests[1]))
        self.assertTrue(candidate.metrics["gaps"])
        self.assertFalse(candidate.exports_model)


class RepairTest(A2Test):
    def test_repair_answers_the_review(self):
        current = Candidate(solver=GREEDY, origin="A2", method="greedy-ratio", formulation_version=1)
        review = Review(checkpoint="C1", decision=REVISE, subject=current.id,
                        findings=[Finding(observation="ties are broken by input order", owner="A2", requirement="R3")],
                        feedback={"A2": "break ratio ties deterministically", "A1": "nothing"})
        rows = [RunResult(case="tiny_instance", kind="public", status=OK, message="feasible", objective=90.0,
                          claimed=90.0, seconds=0.1, limit=5),
                RunResult(case="sealed_case_7", kind="stress", status="crash", message="sealed-failure-text",
                          objective=None, claimed=None, seconds=1.0, limit=5, log="sealed-log")]
        fake = Script({"a2": [a2_reply(GREEDY), a2_reply(GREEDY_V2)]})
        ctx = make_ctx(fake)
        repaired = a2.repair(self.problem, self.formulation, current, review, ctx, report=Report(rows))

        prompt = last_user(fake.requests[0])
        self.assertEqual(fake.requests[0][0], "a2:repair")
        self.assertIn("break ratio ties deterministically", prompt)
        self.assertIn("ties are broken by input order", prompt)
        self.assertIn(GREEDY.splitlines()[3], prompt)  # the current code
        self.assertIn("tiny_instance[public] ok", prompt)
        for secret in ("sealed_case_7", "sealed-failure-text", "sealed-log"):  # stress cases stay with A5
            self.assertNotIn(secret, prompt)
        self.assertIn("identical to the current solver", last_user(fake.requests[1]))
        self.assertEqual((repaired.parent, repaired.origin, repaired.solver), (current.id, "A2", GREEDY_V2))
        self.assertEqual(repaired.metrics["first_run"]["status"], OK)


class IntegrateTest(A2Test):
    def solver(self, code=MIP_SOLVER):
        return Candidate(solver=code, origin="A3", method="mip-cuts", uses_mip=True, exports_model=True,
                         formulation_version=1, mapping={"R1": "capacity row"})

    def test_compatible_module(self):
        ctx = make_ctx(Script({}))
        solver = self.solver()
        candidate, reason = a2.integrate(self.problem, solver, COVER_MODULE, ctx)
        self.assertIsNotNone(candidate, reason)
        self.assertTrue(reason.startswith("compatible"), reason)
        self.assertIn("all names in the model", reason)
        self.assertEqual((candidate.origin, candidate.parent, candidate.strengthening),
                         ("A2+A4", solver.id, COVER_MODULE))
        self.assertEqual(candidate.metrics["first_run"]["status"], OK)
        self.assertTrue((ctx.run_dir / "a2" / f"candidate-{candidate.id}.json").is_file())

    def test_unknown_variable_names(self):
        ctx = make_ctx(Script({}))
        candidate, reason = a2.integrate(self.problem, self.solver(), BAD_NAMES_MODULE, ctx)
        self.assertIsNone(candidate)
        self.assertIn("unknown to the solver's model", reason)
        self.assertIn("y_", reason)

    def test_solver_without_model_export(self):
        ctx = make_ctx(Script({}))
        candidate, reason = a2.integrate(self.problem, self.solver(GREEDY), COVER_MODULE, ctx)
        self.assertIsNone(candidate)
        self.assertIn("does not export its model", reason)
        self.assertIn("export_model()", reason)

    def test_module_that_redefines_solver_names(self):
        module = COVER_MODULE + "\n\ndef export_model(instance):\n    return {}\n"
        candidate, reason = a2.integrate(self.problem, self.solver(), module, make_ctx(Script({})))
        self.assertIsNone(candidate)
        self.assertIn("redefines", reason)


if __name__ == "__main__":
    unittest.main()
