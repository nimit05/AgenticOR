"""A1 (formulate / revise / next_method) with the fake model on the toy knapsack fixture."""

import json
import unittest
from unittest import mock

from fora import llm
from fora.agents import a1_formulation as a1
from fora.types import REVISE, Finding, Review
from tests.support import Script, as_json, make_ctx, toy_problem
from tests.test_a1a2_samples import FORMULATION, formulation_json


class FakeMemory:
    def __init__(self, digest_text="- [mathematics, unreviewed] bin packing: assignment model"):
        self.added, self.digests, self.digest_text = [], [], digest_text

    def add(self, kind, record, *, problem=None, private=False):
        self.added.append((kind, record, problem))
        return str(len(self.added))

    def digest(self, text, *, exclude_problem=None, limit=8):
        self.digests.append((text, exclude_problem))
        return self.digest_text


def last_user(request) -> str:
    return request[1][-1]["content"]


class FormulateTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def test_malformed_json_is_sent_back_then_accepted(self):
        fake = Script({"a1": ["I think the model is {not json", as_json(FORMULATION)]})
        ctx = make_ctx(fake)
        problem = toy_problem()
        formulation = a1.formulate(problem, ctx)

        self.assertEqual([r[0] for r in fake.requests], ["a1:formulate", "a1:formulate"])  # no plan call
        self.assertIn("could not be used", last_user(fake.requests[1]))
        self.assertEqual((formulation.version, formulation.author, formulation.model_kind), (1, "A1", "exact"))
        self.assertEqual([r.id for r in formulation.requirements], ["R1", "R2", "R3", "R4"])
        self.assertEqual([(m.rank, m.name) for m in formulation.methods], [(1, "greedy-ratio"), (2, "mip-cuts")])
        self.assertTrue(formulation.methods[1].uses_mip)
        self.assertIn("C1 [R1] capacity: sum_i w_i x_i <= W", formulation.constraints)
        self.assertIn("x[i] in binary", formulation.variables)
        saved = json.loads((ctx.run_dir / "a1" / "formulation-v1.json").read_text())
        self.assertEqual(saved["requirements"][0]["id"], "R1")
        self.assertTrue((ctx.run_dir / "a1" / "literature.json").is_file())
        prompt = last_user(fake.requests[0])
        self.assertIn("Problem toyknap", prompt)
        self.assertIn("tiny_instance", prompt)  # public instance statistics

    def test_gives_up_after_bounded_retries(self):
        bad = as_json(formulation_json(model_kind="approximate"))
        ctx = make_ctx(Script({"a1": [bad] * (1 + a1.FORMAT_RETRIES)}))
        with self.assertRaises(a1.FormulationError):
            a1.formulate(toy_problem(), ctx)

    def test_literature_and_memory(self):
        """With literature on, A1 writes from the literature stage's dossier (no a1:plan call) and still
        consults memory; the stage's own tests are in test_a1a2_literature."""
        dossier = {"version": 1, "problem": "toyknap", "problem_class": "knapsack",
                   "source": {"status": "not found"}, "variant_differences": [],
                   "entries": [{"id": "L1", "title": "Dynamic programming for knapsack", "year": 1999,
                                "doi": "10.1/k", "status": "verified", "role": "exact", "contribution": "DP"}],
                   "methods": [], "ideas": {}, "inequalities": [], "decompositions": [], "preprocessing": [],
                   "bounds": [], "benchmarks": {}}
        methods = json.loads(json.dumps(FORMULATION["methods"]))
        methods[0]["sources"] = ["L1"]
        fake = Script({"a1": [as_json(formulation_json(methods=methods))]})
        ctx = make_ctx(fake, overrides={"run": {"literature": True}})
        ctx.memory = FakeMemory()
        with mock.patch("fora.agents.a1_literature.review", return_value=dossier) as review:
            formulation = a1.formulate(toy_problem(), ctx)

        review.assert_called_once()
        self.assertEqual([r[0] for r in fake.requests], ["a1:formulate"])
        self.assertEqual(ctx.memory.digests[0][1], "toyknap")  # excludes the current problem
        self.assertIn("knapsack", ctx.memory.digests[0][0])  # the dossier's problem class
        prompt = last_user(fake.requests[0])
        self.assertIn("[L1 verified, exact] Dynamic programming for knapsack (1999)", prompt)
        self.assertIn("bin packing: assignment model", prompt)
        kinds = {kind: record for kind, record, _ in ctx.memory.added}
        self.assertEqual(set(kinds), {"mathematics"})  # the literature record is the stage's
        self.assertEqual(kinds["mathematics"]["status"], "unreviewed")
        self.assertEqual(formulation.literature[0]["title"], "Dynamic programming for knapsack")
        saved = json.loads((ctx.run_dir / "a1" / "literature.json").read_text())
        self.assertEqual(saved["methods"]["mip-cuts"][0]["id"], "L1")

    def test_failing_services_do_not_fail_a1(self):
        fake = Script({"a1:plan": ["no plan today"], "a1": [as_json(FORMULATION)]})
        ctx = make_ctx(fake, overrides={"run": {"literature": True}})
        with mock.patch("fora.agents.a1_literature.review", side_effect=OSError("offline")):
            formulation = a1.formulate(toy_problem(), ctx)
        self.assertEqual(formulation.version, 1)
        with mock.patch("fora.agents.a1_literature.review", return_value=None):  # the stage gave up
            llm.set_responder(Script({"a1": [as_json(FORMULATION)]}))
            self.assertEqual(a1.formulate(toy_problem(), ctx).version, 1)


class ValidationTest(unittest.TestCase):
    def parse(self, **changes):
        return a1.parse_formulation(formulation_json(**changes), version=1)

    def assertRejected(self, fragment, **changes):
        with self.assertRaises(ValueError) as caught:
            self.parse(**changes)
        self.assertIn(fragment, str(caught.exception))

    def test_rules(self):
        reqs = FORMULATION["requirements"]
        self.assertRejected("enforced by no constraint", constraints=[
            {"id": "C1", "name": "bound", "expression": "x <= 1", "enforces": ["R2"]}])
        self.assertRejected("unknown requirement ids", constraints=[
            {"id": "C1", "name": "capacity", "expression": "...", "enforces": ["R1", "R9"]}])
        self.assertRejected("objective", requirements=[r for r in reqs if r["kind"] != "objective"])
        self.assertRejected("used twice", requirements=reqs + [reqs[0]])
        self.assertRejected("R1, R2", requirements=[dict(reqs[0], id="1")] + reqs[1:])
        self.assertRejected("model_kind", model_kind="heuristic")
        self.assertRejected("variables", variables="x binary")
        methods = FORMULATION["methods"]
        self.assertRejected("rank", methods=[dict(methods[0], rank=1), dict(methods[1], rank=1)])
        self.assertRejected("experiment", methods=[{k: v for k, v in methods[1].items() if k != "experiment"}])
        self.assertRejected("uses_mip", methods=[dict(methods[1], uses_mip="yes")])
        self.assertRejected("title", literature=[{"year": 2000}])

    def test_feasibility_strategy_is_required_and_names_constraint_ids(self):
        methods = FORMULATION["methods"]
        self.assertRejected('"feasibility" must state',
                            methods=[{k: v for k, v in methods[1].items() if k != "feasibility"}])
        self.assertRejected("names no constraint requirement id",
                            methods=[dict(methods[1], feasibility="a greedy construction that always works")])
        parsed = self.parse()
        self.assertIn("R1", parsed.methods[0].feasibility)
        self.assertIn("Feasibility first:", parsed.text())  # A2 and A5 see the strategy in the formulation

    def test_revision_without_feasibility_keeps_the_earlier_strategy(self):
        first = self.parse()
        data = formulation_json(methods=[{k: v for k, v in m.items() if k != "feasibility"}
                                         for m in FORMULATION["methods"]])
        revised = a1.parse_formulation(data, version=2, previous=first)
        self.assertEqual([m.feasibility for m in revised.methods], [m.feasibility for m in first.methods])

    def test_anytime_time_budget_is_required_and_kept_by_a_revision(self):
        """Decision 4: every method states how it answers any instance size before the internal deadline."""
        methods = FORMULATION["methods"]
        self.assertRejected('"anytime" must state', methods=[{k: v for k, v in methods[1].items() if k != "anytime"}])
        first = self.parse()
        self.assertIn("Time budget and anytime:", first.text())
        data = formulation_json(methods=[{k: v for k, v in m.items() if k != "anytime"} for m in methods])
        revised = a1.parse_formulation(data, version=2, previous=first)
        self.assertEqual([m.anytime for m in revised.methods], [m.anytime for m in first.methods])

    def test_paper_hint(self):
        self.assertEqual(a1.paper_hint("smith1999"), "Smith 1999")
        self.assertEqual(a1.paper_hint("lee2019_abc"), "Lee 2019")
        self.assertIsNone(a1.paper_hint("toyknap"))

    def test_next_method(self):
        formulation = self.parse()
        self.assertEqual(a1.next_method(formulation, []).name, "greedy-ratio")
        self.assertEqual(a1.next_method(formulation, ["greedy-ratio"]).name, "mip-cuts")
        self.assertIsNone(a1.next_method(formulation, ["greedy-ratio", "mip-cuts"]))


class ReviseTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def test_revise_keeps_ids_and_answers_findings(self):
        problem = toy_problem()
        first = a1.parse_formulation(formulation_json(), version=1)
        review = Review(checkpoint="C0", decision=REVISE, subject="v1", findings=[
            Finding(observation="R2 (each item at most once) has no matching model element", owner="A1",
                    requirement="R2", retest="show the domain that enforces R2"),
            Finding(observation="decoder ignores ties", owner="A2")],
            feedback={"A1": "state how R2 is enforced", "A2": "not for A1"})
        dropped = formulation_json(requirements=FORMULATION["requirements"][:3],
                                   responses=[{"finding": "F1", "action": "explained", "detail": "x binary"}])
        added = formulation_json(
            requirements=FORMULATION["requirements"] + [
                {"id": "R5", "kind": "output", "text": "chosen has no duplicate ids"}],
            constraints=FORMULATION["constraints"] + [
                {"id": "C2", "name": "unique ids", "expression": "chosen is a set", "enforces": ["R2", "R5"]}],
            responses=[{"finding": "F1", "action": "changed", "detail": "C2 and the binary domain enforce R2"}])
        fake = Script({"a1": [as_json(dropped), as_json(added)]})
        ctx = make_ctx(fake)
        revised = a1.revise(problem, first, review, ctx)

        prompt = last_user(fake.requests[0])
        self.assertIn("state how R2 is enforced", prompt)
        self.assertNotIn("decoder ignores ties", prompt)  # A2's finding is not A1's to answer
        self.assertIn("missing ['R4']", last_user(fake.requests[1]))
        self.assertEqual(revised.version, 2)
        self.assertEqual([r.id for r in revised.requirements], ["R1", "R2", "R3", "R4", "R5"])
        self.assertIn("F1 (changed)", revised.notes)
        self.assertEqual(revised.literature, first.literature)
        self.assertTrue((ctx.run_dir / "a1" / "formulation-v2.json").is_file())

    def test_every_finding_needs_a_response(self):
        first = a1.parse_formulation(formulation_json(), version=1)
        review = Review(checkpoint="C0", decision=REVISE, subject="v1",
                        findings=[Finding(observation="o", owner="A1")])
        no_answer = as_json(formulation_json(responses=[]))
        ctx = make_ctx(Script({"a1": [no_answer] * (1 + a1.FORMAT_RETRIES)}))
        with self.assertRaises(a1.FormulationError) as caught:
            a1.revise(toy_problem(), first, review, ctx)
        self.assertIn("F1", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
