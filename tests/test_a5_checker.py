"""A5 (independent checker and critic): offline tests with the fake model on the toy knapsack fixture.

Every "model reply" below is scripted (tests.support.Script); A5's own modules (verifier, tiny cases with
brute force) and the candidate solvers really run in the algorithm environment.
"""

import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import engine, instances, llm, recompute
from fora.agents import a5_checker as a5
from fora.types import (CRASH, HOLD, OK, PASS, REGRESSION, REVISE, STRESS, TINY, Candidate, Case, Formulation, Kit,
                        Finding, Method, Report, Requirement, RunResult)
from tests.support import Script, as_json, fenced, make_ctx, toy_problem

INVARIANTS = {"invariants": [
    {"id": "I1", "kind": "constraint", "text": "total weight of the chosen items is at most the capacity"},
    {"id": "I2", "kind": "domain", "text": "each item is chosen at most once"},
    {"id": "I3", "kind": "output", "text": "chosen lists known item ids"},
    {"id": "I4", "kind": "objective", "text": "objective = total value of the chosen items (maximize)"}]}

VERIFIER = '''
def verify(instance, solution):
    items = {it["id"]: it for it in instance.get("items", [])}
    chosen = solution.get("chosen")
    if not isinstance(chosen, list):
        return {"feasible": False, "objective": None, "violations": ["I3 chosen must be a list"]}
    violations = []
    if len(set(chosen)) != len(chosen):
        violations.append("I2 an item is chosen twice")
    unknown = [c for c in chosen if c not in items]
    if unknown:
        violations.append(f"I3 unknown ids {unknown[:5]}")
    weight = sum(items[c]["weight"] for c in set(chosen) if c in items)
    if weight CMP instance["capacity"]:
        violations.append(f"I1 weight {weight} exceeds capacity {instance['capacity']}")
    value = float(sum(items[c]["value"] for c in set(chosen) if c in items))
    return {"feasible": not violations, "objective": value, "violations": violations}
'''
GOOD_VERIFIER = VERIFIER.replace("CMP", ">")
STRICT_VERIFIER = VERIFIER.replace("CMP", ">=")  # misreads "at most": rejects an exactly full knapsack

TINY_MODULE = '''
import itertools


def tiny_instances():
    return [
        {"name": "greedy_trap", "why": "ratio greedy takes item 0; items 1 and 2 fill the knapsack exactly",
         "instance": {"capacity": 10, "items": [{"id": 0, "weight": 6, "value": 7}, {"id": 1, "weight": 5, "value": 5},
                                                {"id": 2, "weight": 5, "value": 5}]}},
        {"name": "tight", "why": "the optimum uses the capacity exactly",
         "instance": {"capacity": 5, "items": [{"id": 0, "weight": 5, "value": 10}, {"id": 1, "weight": 3, "value": 4},
                                               {"id": 2, "weight": 2, "value": 5}]}},
        {"name": "nothing_fits", "why": "the empty choice is optimal",
         "instance": {"capacity": 1, "items": [{"id": 0, "weight": 2, "value": 3}]}},
    ]


def brute_force(instance):
    BUG
    items = instance["items"]
    best, best_ids = -1, None
    for size in range(len(items) + 1):
        for subset in itertools.combinations(items, size):
            if sum(i["weight"] for i in subset) <= instance["capacity"]:
                value = sum(i["value"] for i in subset)
                if value > best:
                    best, best_ids = value, [i["id"] for i in subset]
    return {"feasible": True, "objective": float(best), "why": "all subsets enumerated",
            "solution": {"objective_value": float(best), "chosen": best_ids}}
'''
GOOD_TINY = TINY_MODULE.replace("    BUG\n", "")
CRASHING_TINY = TINY_MODULE.replace("BUG", "raise KeyError('weights')")

GENERATOR = "def generate(seed, scale):\n    return {'instance': {}, 'witness': None}\n"

GREEDY = '''
def solve(instance, time_limit_s):
    if len(instance["items"]) > LIMIT:
        raise RuntimeError("too many items")
    items = sorted(instance["items"], key=lambda it: it["value"] / it["weight"], reverse=True)
    left, chosen, value = instance["capacity"], [], 0
    for it in items:
        if it["weight"] <= left:
            chosen.append(it["id"])
            left -= it["weight"]
            value += it["value"]
    return {"objective_value": float(value), "chosen": chosen}
'''
FEASIBLE = GREEDY.replace("LIMIT", "10**9")
CRASHY = GREEDY.replace("LIMIT", "100")  # crashes on the large held-out case only
OVERFILL = '''
def solve(instance, time_limit_s):
    chosen = [it["id"] for it in instance["items"]]
    return {"objective_value": float(sum(it["value"] for it in instance["items"])), "chosen": chosen}
'''


class FakeInstances:
    """Stands in for the model-facing part of fora.instances (write_generator, generate) following its
    documented layout: <out_dir>/<kind>-<scale>-<seed>.json, witness/<name>.json and expected = {"feasible":
    True, "witness": ...} when the checker (or the given verifier) accepts the witness. Per scale: a large
    (120 items) then a medium (50 items) case; the empty choice is the witness."""

    def __init__(self):
        self.seeds, self.roles = [], []

    def write_generator(self, problem, ctx, *, role, purpose, feedback="", **_contract):
        self.roles.append(role)
        return GENERATOR

    def generate(self, problem, code, ctx, *, kind, scales=None, out_dir, seed, per_scale=1, time_limit=None,
                 verifier=None, timeout=None, knobs=None, prefix=None):
        self.seeds.append(seed)
        out_dir = Path(out_dir)
        (out_dir / "witness").mkdir(parents=True, exist_ok=True)
        cases, index = [], 0
        jobs = [(f"{prefix or kind}-k{i}", [i]) for i in range(len(knobs))] if knobs is not None else \
            [(f"{kind}-{scale:g}", range(per_scale)) for scale in scales]
        for stem, ks in jobs:
            for k in ks:
                rng = random.Random(seed + index)
                instance = {"capacity": 900, "items": [{"id": i, "weight": rng.randint(5, 40), "value": rng.randint(1, 99)}
                                                       for i in range(120 if k == 0 else 50)]}
                name = f"{stem}-{seed + index}"
                index += 1
                path, witness = out_dir / f"{name}.json", out_dir / "witness" / f"{name}.json"
                path.write_text(json.dumps(instance))
                witness.write_text(json.dumps({"objective_value": 0, "chosen": []}))
                if problem.checker:
                    accepted = engine.check(ctx.python, problem.checker, str(path), witness)[0] == OK
                else:
                    try:
                        accepted = bool(verifier and verifier(str(path), str(witness)).get("feasible"))
                    except Exception:
                        accepted = False
                expected = {"feasible": True, "objective": None, "witness": str(witness), "witness_objective": 0.0,
                            "why": "witness accepted"} if accepted else None
                cases.append(Case(name=name, path=str(path), time_limit=time_limit or 5, kind=kind, expected=expected))
        return cases, []


def formulation(objective="maximize sum_i v_i x_i  [R2]"):
    return Formulation(
        version=1, author="A1", problem_class="0/1 knapsack", sets="I: items", parameters="w_i, v_i, capacity C",
        variables="x_i in {0,1}  [R3]", objective=objective, constraints="sum_i w_i x_i <= C  [R1]",
        output_reconstruction="chosen = [i for i in I if x_i = 1]; objective_value = sum v_i x_i",
        requirements=[Requirement("R1", "total weight at most the capacity", "constraint"),
                      Requirement("R2", "maximize the total value", "objective"),
                      Requirement("R3", "each item at most once", "domain")],
        model_kind="exact",
        methods=[Method(name="dp", family="dp", plan="DP over capacity", applies="yes", resources="fits", reproducible="yes",
                        experiment="-", rank=1)])


def critique(decision="PASS", *, feedback=None, untested=("private instances may be larger",), attributions=None,
             findings=()):
    body = {"decision": decision, "feedback": feedback if feedback is not None else {"A1": "No change.", "A2": "No change."},
            "untested": list(untested), "findings": list(findings), "summary": "scripted"}
    if attributions:
        body["attributions"] = attributions
    return as_json(body)


def kit_reply(verifier=GOOD_VERIFIER):
    return as_json(INVARIANTS) + "\n\n" + fenced(verifier)


class A5Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-a5-test-"))
        self.problem = toy_problem()
        self.fake = FakeInstances()
        patches = [mock.patch.object(instances, "write_generator", self.fake.write_generator),
                   mock.patch.object(instances, "generate", self.fake.generate)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(llm.set_responder, None)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def ctx(self, replies: dict, folder: str = "run"):
        self.script = Script(replies)
        return make_ctx(self.script, tmp=self.tmp / folder)

    def kit(self, verifier=GOOD_VERIFIER, folder="run"):
        ctx = self.ctx({"a5:verifier": [kit_reply(verifier)], "a5:tiny": [fenced(GOOD_TINY)],
                        "a5:audit": [as_json({"verdict": "unclear", "requirement": "I1", "explanation": "scripted"})]}, folder)
        return a5.prepare(self.problem, ctx), ctx

    def run_candidate(self, solver, cases, ctx):
        return engine.evaluate(engine.compose(solver), cases, slug=self.problem.slug, python=ctx.python,
                               checker=recompute.checker_for(self.problem, ctx), workers=2,
                               keep=self.tmp / "keep" / str(len(list(self.tmp.glob("keep/*")))))

    def review_file(self, ctx, name):
        return json.loads((ctx.run_dir / "reviews" / name).read_text())


class TestPrepare(A5Base):
    def test_kit_from_the_specification_with_a_disagreeing_verifier(self):
        kit, ctx = self.kit(STRICT_VERIFIER)
        # tiny cases: expectations from enumeration, confirmed by the published checker
        expected = {c.name: c.expected for c in kit.tiny}
        self.assertEqual(set(expected), {"a5_greedy_trap", "a5_tight", "a5_nothing_fits"})
        self.assertEqual(expected["a5_greedy_trap"]["objective"], 10.0)
        self.assertEqual(expected["a5_tight"]["objective"], 10.0)
        self.assertEqual(expected["a5_nothing_fits"]["objective"], 0.0)
        self.assertTrue(all(c.kind == TINY and c.time_limit <= 5 for c in kit.tiny))
        self.assertTrue(all("/cases/tiny/" in c.path and "a5_private" not in c.path for c in kit.tiny))  # shareable
        # the strict verifier disagrees with the checker on the exactly-full optima: recorded, not resolved
        disagreements = [line for line in kit.notes.splitlines() if line.startswith("DISAGREE")]
        self.assertEqual(len(disagreements), 2, kit.notes)
        self.assertTrue(any("greedy_trap" in d for d in disagreements))
        self.assertIn("AUDIT unclear", kit.notes)
        self.assertTrue(expected["a5_tight"]["disputed"])
        self.assertEqual(kit.verifier.strip(), STRICT_VERIFIER.strip())
        # stress: A5's private generator, witnesses accepted by the checker
        self.assertEqual(kit.generator, GENERATOR)
        self.assertEqual(self.fake.roles, ["a5:stress"])
        self.assertEqual(len(kit.stress), 2)
        self.assertTrue(all(c.kind == STRESS and c.expected["feasible"] is True for c in kit.stress))
        self.assertTrue(all("/a5_private/cases/" in c.path for c in kit.stress))
        # saved under a5_private
        folder = ctx.run_dir / "a5_private"
        saved = json.loads((folder / "kit.json").read_text())
        self.assertEqual(Kit.from_dict(saved).notes, kit.notes)
        for name in ("verifier.py", "tiny.py", "generator.py", "checks.json", "state.json", "cases/generator.py"):
            self.assertTrue((folder / name).is_file(), name)
        # independence: fresh contexts from the specification only
        roles = [role for role, _, _ in self.script.requests]
        self.assertEqual(sorted(roles), ["a5:audit", "a5:tiny", "a5:verifier"])
        for role, messages, _ in self.script.requests:
            text = json.dumps(messages)
            self.assertIn("Choose a subset of items", text)
            self.assertNotIn("Formulation", text)
            if role == "a5:tiny":
                self.assertNotIn("def verify", text)  # the enumerator is written apart from the verifier
                self.assertIn("Format example", text)

    def test_tiny_module_repaired_after_a_crash_and_no_audit_when_checks_agree(self):
        ctx = self.ctx({"a5:verifier": [kit_reply()], "a5:tiny": [fenced(CRASHING_TINY), fenced(GOOD_TINY)]})
        kit = a5.prepare(self.problem, ctx)
        tiny_requests = [m for role, m, _ in self.script.requests if role == "a5:tiny"]
        self.assertEqual(len(tiny_requests), 2)
        self.assertIn("Running your module failed", tiny_requests[1][-1]["content"])
        self.assertIn("KeyError", tiny_requests[1][-1]["content"])
        self.assertEqual(len(kit.tiny), 3)
        self.assertNotIn("DISAGREE", kit.notes)
        self.assertFalse(any(c.expected.get("disputed") for c in kit.tiny))

    def test_brute_force_with_a_misread_objective_is_repaired_once(self):
        # brute_force reports twice the value: the checker judges the decisions with the verifier's objective, so
        # nothing looks infeasible, and the objective mismatch triggers one repair of the tiny module
        doubled = GOOD_TINY.replace('"objective": float(best)', '"objective": 2.0 * best').replace(
            '"objective_value": float(best)', '"objective_value": 2.0 * best')
        self.assertNotEqual(doubled, GOOD_TINY)
        ctx = self.ctx({"a5:verifier": [kit_reply()], "a5:tiny": [fenced(doubled), fenced(GOOD_TINY)]})
        kit = a5.prepare(self.problem, ctx)
        tiny_requests = [m for role, m, _ in self.script.requests if role == "a5:tiny"]
        self.assertEqual(len(tiny_requests), 2)
        self.assertIn("brute_force reports", tiny_requests[1][-1]["content"])
        self.assertNotIn("DISAGREE", kit.notes)
        self.assertIn("REPAIRED brute_force objective", kit.notes)
        optima = {c.name: c.expected["objective"] for c in kit.tiny}
        self.assertEqual(optima["a5_greedy_trap"], 10.0)
        self.assertTrue(all(c.expected["feasible"] is True for c in kit.tiny))

    def test_audit_can_correct_the_verifier_with_a_reason(self):
        ctx = self.ctx({"a5:verifier": [kit_reply(STRICT_VERIFIER)], "a5:tiny": [fenced(GOOD_TINY)],
                        "a5:audit": [as_json({"verdict": "verifier_wrong", "requirement": "I1",
                                              "explanation": "'at most the capacity' allows a full knapsack"})
                                     + "\n" + fenced(GOOD_VERIFIER)]})
        kit = a5.prepare(self.problem, ctx)
        self.assertNotIn("DISAGREE", kit.notes)
        self.assertIn("AUDIT verifier corrected", kit.notes)
        self.assertIn("earlier disagreements", kit.notes)
        self.assertEqual(kit.verifier.strip(), GOOD_VERIFIER.strip())
        self.assertTrue(kit.invariants[-1].startswith("I-AUDIT [correction] I1"))  # the stale invariant is amended

    def test_malformed_reply_is_re_asked_with_the_reason(self):
        ctx = self.ctx({"a5:verifier": ["no blocks at all", kit_reply()], "a5:tiny": [fenced(GOOD_TINY)]})
        kit = a5.prepare(self.problem, ctx)
        self.assertTrue(kit.verifier)
        second = [m for role, m, _ in self.script.requests if role == "a5:verifier"][1]
        self.assertIn("Your reply was rejected", second[-1]["content"])


class TestStructure(unittest.TestCase):
    def test_tiny_structure_is_compared_leniently_but_keys_must_match(self):
        public = [instances.signature(json.loads(Path(c.path).read_text())) for c in toy_problem().public]
        self.assertTrue(a5._same_structure({"capacity": 2.5, "items": []}, public))  # float for int, empty list
        self.assertTrue(a5._same_structure({"capacity": 3, "items": [{"id": 0, "weight": 1.0, "value": 2}]}, public))
        self.assertFalse(a5._same_structure({"capacity": 3, "things": []}, public))
        self.assertFalse(a5._same_structure({"capacity": 3, "items": [{"id": 0, "weight": 1}]}, public))
        self.assertFalse(a5._same_structure({"capacity": "3", "items": []}, public))


class TestReviews(A5Base):
    def test_c0_formulation_review(self):
        kit, _ = self.kit()
        ctx = self.ctx({"a5": [
            critique("REVISE", feedback={"A9": "x"}),  # rejected: unknown owner -> re-asked
            critique("REVISE", feedback={"A1": "Add the capacity row for every item subset."},
                     findings=[{"owner": "A1", "observation": "R1 is enforced only for chosen items", "severity": "major",
                                "confirmed": True, "requirement": "R1", "retest": "tiny case a5_tight"}])]})
        review = a5.review_formulation(self.problem, kit, formulation(), ctx)
        self.assertEqual(review.decision, REVISE)
        self.assertEqual(review.checkpoint, "C0")
        self.assertEqual(review.findings[0].requirement, "R1")
        self.assertIn("capacity row", review.feedback["A1"])
        self.assertEqual(len(self.script.requests), 2)
        saved = self.review_file(ctx, "C0-1.json")
        self.assertEqual(saved["decision"], REVISE)
        prompt = json.dumps(self.script.requests[0][1])
        self.assertIn("x_i in {0,1}", prompt)  # from C0 on the critique sees the formulation
        self.assertIn("a5_greedy_trap", prompt)  # and challenges it on the tiny cases

    def test_c0_wrong_direction_cannot_be_passed_by_the_critique(self):
        kit, _ = self.kit()
        ctx = self.ctx({"a5": [critique("PASS", feedback={"A1": "Looks fine."},
                                        attributions={"D1": {"owner": "A1", "hypothesis": "typo", "retest": "C0"}})]})
        review = a5.review_formulation(self.problem, kit, formulation("minimize sum_i v_i x_i [R2]"), ctx)
        self.assertEqual(review.decision, REVISE)
        self.assertEqual(review.findings[0].severity, "critical")
        self.assertEqual(review.findings[0].owner, "A1")
        self.assertEqual(review.findings[0].hypothesis, "typo")

    def test_c1_correctness_defect_with_minimized_witness_and_feedback_for_both(self):
        kit, ctx = self.kit()
        report = self.run_candidate(OVERFILL, [self.problem.public[0], *kit.tiny], ctx)
        reduced = {"instances": [
            {"name": "two", "why": "two items", "instance": {"capacity": 3, "items": [
                {"id": 0, "weight": 2, "value": 1}, {"id": 1, "weight": 2, "value": 1}]}},
            {"name": "one", "why": "one item", "instance": {"capacity": 1, "items": [{"id": 0, "weight": 2, "value": 1}]}}]}
        llm.set_responder(Script({"a5:minimize": [as_json(reduced)], "a5:c1": [critique(
            "REVISE", feedback={"A1": "The model is fine: R1 is stated.", "A2": "The code ignores R1: add the capacity check."},
            attributions={"D1": {"owner": "A2", "hypothesis": "the capacity row was never built", "requirement": "R1",
                                 "retest": "rerun the minimized witness"}})]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(OVERFILL, "A2"), report, ctx)
        self.assertEqual(review.decision, REVISE)
        self.assertEqual(set(review.feedback), {"A1", "A2"})
        first = review.findings[0]
        self.assertEqual((first.owner, first.requirement, first.confirmed), ("A2", "R1", True))
        self.assertTrue(first.witness.endswith("reduced_2.json"), first.witness)  # the smaller failing reduction
        self.assertEqual(review.evidence["minimized"]["witness"], first.witness)
        self.assertTrue(all(r["still_fails"] for r in review.evidence["minimized"]["results"]))
        self.assertTrue(any(r["outcome"] == "defect" for r in review.evidence["cases"]))
        self.assertFalse(any("a5_private" in f"{f.observation} {f.witness}" for f in review.findings if f.owner in ("A1", "A2")))
        self.assertTrue((ctx.run_dir / "reviews" / "C1-1.json").is_file())

    def test_c1_performance_gap_is_not_a_defect_and_both_get_feedback(self):
        kit, ctx = self.kit()
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        script = Script({"a5:c1": [critique("PASS", feedback={"A1": "only A1"}),  # missing A2 -> re-asked
                                   critique("PASS", feedback={"A1": "Model matches the statement.",
                                                              "A2": "Feasible; greedy leaves value on the table."})]})
        llm.set_responder(script)
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertEqual(review.decision, PASS)
        self.assertEqual(len(script.requests), 2)
        self.assertIn('"feedback" needs a non-empty entry', script.requests[1][1][-1]["content"])
        self.assertEqual(set(review.feedback), {"A1", "A2"})
        self.assertTrue(review.untested)
        gaps = [f for f in review.findings if "performance gap" in f.observation.lower()]
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0].severity, "minor")
        outcomes = {r["case"]: r["outcome"] for r in review.evidence["cases"]}
        self.assertEqual(outcomes["a5_greedy_trap"], "gap")
        self.assertEqual(outcomes["a5_nothing_fits"], "optimal")
        prompt = json.dumps(script.requests[0][1])
        self.assertIn("def solve", prompt)  # from C1 on the critique sees the candidate code

    def test_c1_unreproduced_critique_claims_cannot_revise(self):
        kit, ctx = self.kit()
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        holds = {"capacity": 4, "items": [{"id": 0, "weight": 2, "value": 3}, {"id": 1, "weight": 2, "value": 3}]}
        script = Script({"a5:c1": [critique("REVISE", feedback={"A1": "No change.", "A2": "Guard the overflow."}, findings=[
            {"owner": "A2", "observation": "an absurdly large value would overflow", "severity": "critical",
             "confirmed": True, "retest": "value 10**309"},
            {"owner": "A2", "observation": "two equal items might be mishandled", "severity": "major",
             "confirmed": True, "retest": "run it", "instance": holds}])]})
        llm.set_responder(script)
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertEqual(review.decision, PASS)
        self.assertTrue(review.evidence["critique_revise_unbacked"])
        self.assertEqual([r["reproduced"] for r in review.evidence["reproduction"]], [False, False])
        claims = [f for f in review.findings if f.owner == "A2" and "overflow" in f.observation or "equal" in f.observation]
        self.assertTrue(claims and not any(f.confirmed for f in claims))
        self.assertTrue(any(u.startswith("Unreproduced hypothesis") for u in review.untested))
        self.assertEqual(review.evidence["regression_cases"], [])
        self.assertIn("Reproduction rule", json.dumps(script.requests[0][1]))

    def test_c1_reproduced_counterexample_confirms_and_becomes_regression(self):
        kit, ctx = self.kit()
        crashy = GREEDY.replace("LIMIT", "4")  # crashes on five or more items
        report = self.run_candidate(crashy, [self.problem.public[0], *kit.tiny], ctx)
        five = {"capacity": 6, "items": [{"id": i, "weight": 2, "value": i + 1} for i in range(5)]}
        llm.set_responder(Script({"a5:c1": [critique("PASS", feedback={"A1": "No change.", "A2": "Size guard."}, findings=[
            {"owner": "A2", "observation": "solve raises on five items", "severity": "critical", "confirmed": True,
             "retest": "five items", "instance": five}])]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(crashy, "A2"), report, ctx)
        self.assertEqual(review.decision, REVISE)
        record = review.evidence["reproduction"][0]
        self.assertTrue(record["reproduced"])
        self.assertEqual(record["run"]["status"], CRASH)
        case = Case.from_dict(review.evidence["regression_cases"][0])
        self.assertEqual(case.kind, REGRESSION)
        self.assertEqual(case.expected["objective"], 12.0)  # A5's enumeration: items 2, 3, 4
        self.assertTrue(Path(case.path).is_file() and "cases/regression" in case.path)
        claim = next(f for f in review.findings if "five items" in f.observation)
        self.assertTrue(claim.confirmed)
        self.assertEqual(claim.witness, case.path)

    def test_a_team_gets_the_witness_of_a_reproduced_counterexample(self):
        five = {"capacity": 6, "items": [{"id": i, "weight": 2, "value": i + 1} for i in range(5)]}
        for team in (True, False):
            with self.subTest(team=team):
                kit, ctx = self.kit()
                ctx.evaluator = ctx.run_dir if team else None  # only a combined run's team has an evaluator folder
                crashy = GREEDY.replace("LIMIT", "4")
                report = self.run_candidate(crashy, [self.problem.public[0], *kit.tiny], ctx)
                llm.set_responder(Script({"a5:c1": [critique("PASS", feedback={"A1": "No change.", "A2": "Size guard."}, findings=[
                    {"owner": "A2", "observation": "solve raises on five items", "severity": "critical",
                     "confirmed": True, "retest": "five items", "instance": five}])]}))
                review = a5.review_first_run(self.problem, kit, formulation(), Candidate(crashy, "A2"), report, ctx)
                expected = review.evidence["regression_cases"][0]["expected"]
                self.assertEqual("witness" in expected, team)
                if team:
                    self.assertEqual(json.loads(Path(expected["witness"]).read_text())["objective_value"], 12.0)

    def test_c1_unestablished_objection_to_an_accepted_solution_does_not_block(self):
        kit, ctx = self.kit(STRICT_VERIFIER)
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        script = Script({"a5:c1": [critique("PASS"), critique("PASS")], "a5:audit": [as_json(
            {"verdict": "unclear", "requirement": "I1", "explanation": "scripted"})]})
        llm.set_responder(script)
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertEqual(review.decision, PASS)  # the published checker accepts; A5's reading is not established
        held = [f for f in review.findings if "checks disagree" in f.observation]
        self.assertTrue(held and all(f.owner == "A5" and not f.confirmed for f in held))
        self.assertTrue(all("not established" in (f.hypothesis or "") for f in held))
        self.assertTrue(review.evidence["kit_disputes"])
        self.assertEqual(review.evidence["audit"]["verdict"], "unclear")
        self.assertFalse(review.evidence["audit"]["corrected"])
        self.assertIn("a candidate solver under review", json.dumps(script.requests[0][1]))
        again = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertEqual(again.evidence["audit"]["verdict"], "already audited")  # one audit per verifier version
        self.assertEqual([r for r, _, _ in script.requests].count("a5:audit"), 1)

    def test_review_time_audit_corrects_a_misread_verifier(self):
        kit, ctx = self.kit(STRICT_VERIFIER)
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        llm.set_responder(Script({"a5:audit": [as_json({"verdict": "verifier_wrong", "requirement": "I1",
                                                        "explanation": "at most allows equality"}) + "\n\n" + fenced(GOOD_VERIFIER)],
                                  "a5:c1": [critique("PASS")]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertTrue(review.evidence["audit"]["corrected"])
        self.assertEqual(review.decision, PASS)
        self.assertFalse([f for f in review.findings if "checks disagree" in f.observation])
        self.assertEqual(kit.verifier, GOOD_VERIFIER.strip() + "\n")  # the caller's kit carries the correction
        self.assertTrue(any(i.startswith("I-AUDIT") for i in kit.invariants))
        self.assertEqual(a5.load_kit(ctx.run_dir).verifier, kit.verifier)

    def test_review_time_audit_rejects_a_correction_that_still_disagrees(self):
        kit, ctx = self.kit(STRICT_VERIFIER)
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        worse = GOOD_VERIFIER.replace("float(sum(", "1.0 + float(sum(")  # feasible verdicts now, wrong objective
        llm.set_responder(Script({"a5:audit": [as_json({"verdict": "verifier_wrong", "requirement": "I1",
                                                        "explanation": "x"}) + "\n\n" + fenced(worse)],
                                  "a5:c1": [critique("PASS")]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertFalse(review.evidence["audit"]["corrected"])
        self.assertIn("still disagrees", review.evidence["audit"]["why"])
        self.assertEqual(review.decision, PASS)  # A5 itself found its verifier wrong; the checker accepts
        self.assertEqual(kit.verifier, STRICT_VERIFIER.strip() + "\n")

    def test_lax_checker_verdict_keeps_the_objection_blocking(self):
        kit, ctx = self.kit(STRICT_VERIFIER)
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        llm.set_responder(Script({"a5:audit": [as_json({"verdict": "checker_lax", "requirement": "I1",
                                                        "explanation": "scripted"})], "a5:c1": [critique("PASS")]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertEqual(review.decision, HOLD)
        held = [f for f in review.findings if "checks disagree" in f.observation]
        self.assertTrue(held and all(f.owner == "A5" and f.confirmed for f in held))

    def test_disagreements_are_audited_per_kind_and_settled(self):
        def issue(case, text, kind="defect", owner="A5"):
            return a5._Issue(kind, Finding(observation=f"{case} [stress]: {text}", owner=owner), case, accepted=True)

        sparse = issue("s1", "the published checker accepts the solution (objective 5) but A5's independent verifier "
                             "rejects it: I7: y[0] missing key '3'. The independent checks disagree.")
        rounding = issue("s2", "the published checker accepts the solution (objective 5) but A5's independent verifier "
                               "rejects it: I9: shortfall 6e-14. The independent checks disagree.")
        objective = issue("s3", "objective disagreement on a feasible solution: published checker 5 vs A5's verifier 6.",
                          kind="dispute")
        beats = issue("s4", "the published checker accepts ... independent checks disagree. Better than the optimum.",
                      owner="A2")
        self.assertEqual({a5._dispute_kind(i) for i in (sparse, rounding, objective)},
                         {"verifier-rejects:I7", "verifier-rejects:I9", "objective"})
        settled = a5._settle_accepted([sparse, rounding, objective, beats], {"verifier-rejects:I9": "checker_lax"})
        kinds = {i.case: (i.kind, i.blocking, i.finding.confirmed) for i in settled}
        self.assertEqual(kinds["s1"], ("unverified", False, False))
        self.assertEqual(kinds["s2"], ("defect", True, True))  # audited: the checker misses a stated requirement
        self.assertEqual(kinds["s3"], ("unverified", False, False))
        self.assertEqual(kinds["s4"][0], "defect")  # corroborated by A5's proven optimum: stays the author's
        self.assertEqual(a5._decide([i for i in settled if i.case != "s4"]), HOLD)
        self.assertEqual(a5._decide([i for i in settled if i.case in ("s1", "s3")]), PASS)
        self.assertEqual(a5._decide(settled), REVISE)

    def test_c1_infeasible_solution_accepted_by_a_lax_checker(self):
        folder = self.tmp / "laxknap"
        shutil.copytree(self.problem.root, folder)
        checker = folder / "checker" / "feasibility_check.py"
        checker.write_text(checker.read_text().replace('if weight > instance["capacity"]:', "if False:"))
        from fora import problem as problems
        self.problem = problems.load(folder)
        kit, ctx = self.kit()
        report = self.run_candidate(OVERFILL, list(kit.tiny), ctx)
        self.assertTrue(all(r.status == OK for r in report.results))  # the lax checker accepts everything
        llm.set_responder(Script({"a5:minimize": [as_json({"instances": [{"name": "x", "instance": {"capacity": 1, "items": [
            {"id": 0, "weight": 2, "value": 1}]}}]})], "a5:c1": [critique("REVISE", feedback={"A1": "-", "A2": "Respect R1."})]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(OVERFILL, "A2"), report, ctx)
        self.assertEqual(review.decision, REVISE)
        defects = [f for f in review.findings if "verifier rejects" in f.observation]
        self.assertTrue(any("better than A5's proven optimum" in f.observation and f.owner == "A2" for f in defects))

    def test_c2_failed_stress_case_is_disclosed_and_others_stay_sealed(self):
        kit, ctx = self.kit()
        big, medium = kit.stress
        report = self.run_candidate(CRASHY, [*self.problem.public, *kit.tiny, *kit.stress], ctx)
        llm.set_responder(Script({"a5:c2": [critique("REVISE", feedback={
            "A2": f"Fix the crash on large inputs (and check {medium.name})."})]}))
        review = a5.review_baseline(self.problem, kit, formulation(), Candidate(CRASHY, "A2"), report, ctx)
        self.assertEqual(review.decision, REVISE)
        self.assertEqual(review.evidence["disclosed"], [big.name])
        self.assertEqual(review.evidence["stress"], {"cases": 2, "ok": 1, "failed": 1})
        saved = (ctx.run_dir / "reviews" / "C2-1.json").read_text()
        self.assertNotIn(medium.name, saved)
        self.assertNotIn(medium.path, saved)
        self.assertNotIn(medium.name, json.dumps(review.feedback))
        self.assertIn("S2", review.feedback["A2"])
        # even the disclosed name appears only in evidence["disclosed"]; text says "disclosed held-out case #1"
        self.assertEqual(saved.count(big.name), 1)
        crash = [f for f in review.findings if "disclosed held-out case #1" in f.observation]
        self.assertTrue(crash and crash[0].owner == "A2" and crash[0].confirmed and crash[0].witness is None)
        self.assertIn("disclosed held-out case #1", review.feedback["A2"])
        # A5's own critique saw only labels for the sealed case
        self.assertNotIn(medium.name, json.dumps(llm._responder.requests))
        private = json.loads((ctx.run_dir / "a5_private" / "reviews" / "C2-1.json").read_text())
        self.assertIn(medium.name, json.dumps(private))

        # the disclosed case becomes a regression case and is replaced by a fresh held-out case
        updated = a5.disclose(self.problem, kit, review.evidence["disclosed"], ctx)
        self.assertEqual([c.name for c in updated.regression], [big.name])
        regression = updated.regression[0]
        self.assertEqual(regression.kind, REGRESSION)
        self.assertTrue(regression.path.startswith(str(ctx.run_dir / "cases" / "regression")))
        self.assertTrue(regression.expected["feasible"])
        self.assertTrue(Path(regression.expected["witness"]).is_file())
        self.assertEqual(len(updated.stress), 2)
        self.assertIn(medium.name, [c.name for c in updated.stress])
        self.assertNotIn(big.name, [c.name for c in updated.stress])
        self.assertEqual(len(set(self.fake.seeds)), 2)  # a new seed for the fresh case
        self.assertEqual(a5.load_kit(ctx.run_dir).regression[0].name, big.name)

    def test_c3_regression_against_the_incumbent(self):
        kit, ctx = self.kit()
        cases = [*self.problem.public, *kit.tiny]
        incumbent = self.run_candidate(FEASIBLE, cases, ctx)
        broken = Report([RunResult(case=r.case, kind=r.kind, status=CRASH if r.case == "large_instance_1" else r.status,
                                   message="Exited with code 1" if r.case == "large_instance_1" else r.message,
                                   objective=None if r.case == "large_instance_1" else r.objective, claimed=r.claimed,
                                   seconds=r.seconds, limit=r.limit, solution=r.solution, checked=r.checked)
                         for r in incumbent.results])
        llm.set_responder(Script({"a5:c3": [critique("REVISE", feedback={"A3": "The evolved repair loop crashes."})]}))
        review = a5.review_candidate(self.problem, kit, Candidate(FEASIBLE, "A2"), Candidate(FEASIBLE + "\n# v2\n", "A3"),
                                     {"candidate": broken.to_dict(), "incumbent": incumbent, "table": {"B": 1.0}}, ctx)
        self.assertEqual(review.decision, REVISE)
        self.assertTrue(any(f.owner == "A3" and "large_instance_1" in f.observation for f in review.findings))
        self.assertEqual(review.evidence["changes"][0]["candidate"], CRASH)

    def test_stage2_without_a_published_checker(self):
        folder = self.tmp / "nochecker"
        shutil.copytree(self.problem.root, folder)
        meta = json.loads((folder / "problem.json").read_text())
        meta["checker"] = None
        (folder / "problem.json").write_text(json.dumps(meta))
        from fora import problem as problems
        self.problem = problems.load(folder)
        kit, ctx = self.kit()
        self.assertEqual([c.expected["objective"] for c in kit.tiny], [10.0, 10.0, 0.0])  # confirmed by A5's verifier
        self.assertTrue(all(c.expected["checks"]["checker"] is None for c in kit.tiny))
        # held-out witnesses were checked by A5's own verifier (passed lazily to instances.make)
        self.assertTrue(kit.stress and all(c.expected and c.expected["feasible"] for c in kit.stress))
        report = self.run_candidate(OVERFILL, [self.problem.public[0], *kit.tiny], ctx)
        self.assertFalse(any(r.ok or r.checked for r in report.results))  # judged by A5's verifier (fora.recompute)
        llm.set_responder(Script({"a5:minimize": [as_json({"instances": [{"name": "x", "instance": {"capacity": 1, "items": [
            {"id": 0, "weight": 2, "value": 1}]}}]})], "a5:c1": [critique("PASS")]}))
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(OVERFILL, "A2"), report, ctx)
        self.assertEqual(review.decision, REVISE)  # the critique cannot pass what A5's verifier rejects
        self.assertTrue(any("A5's verifier rejects" in f.observation and f.owner == "A2" for f in review.findings))

    def test_spent_call_allowance_holds_but_never_passes(self):
        kit, ctx = self.kit()
        report = self.run_candidate(FEASIBLE, [self.problem.public[0], *kit.tiny], ctx)
        ctx.budget.calls["a5"] = ctx.budget.used.get("a5", 0)  # no a5 calls left
        review = a5.review_first_run(self.problem, kit, formulation(), Candidate(FEASIBLE, "A2"), report, ctx)
        self.assertEqual(review.decision, HOLD)
        self.assertTrue(review.evidence["critique"].startswith("unavailable"))
        self.assertEqual(set(review.feedback), {"A1", "A2"})

    def test_validity(self):
        kit, ctx = self.kit()
        llm.set_responder(Script({}))  # a refutation needs no model call
        refuted = a5.review_validity(self.problem, kit, formulation(), "cover", "proof",
                                     {"status": "refuted", "witness": "w.json"}, ctx)
        self.assertEqual((refuted.decision, refuted.findings[0].owner, refuted.findings[0].witness), (REVISE, "A4", "w.json"))
        verdict = {"verdict": "sound", "assumptions": ["0/1 variables", "positive weights"], "covered": True, "gaps": [],
                   "counterexample": None, "feedback": "Admit the family."}
        llm.set_responder(Script({"a5:validity": [as_json(verdict), as_json(verdict | {"verdict": "incomplete",
                                                                                         "gaps": ["minimality unused"]}),
                                                  as_json(verdict | {"verdict": "flawed", "gaps": ["wrong sign"]})]}))
        sound = a5.review_validity(self.problem, kit, formulation(), "cover", "proof", {"status": "open"}, ctx)
        self.assertEqual(sound.decision, PASS)
        self.assertTrue(sound.untested)
        incomplete = a5.review_validity(self.problem, kit, formulation(), "cover", "proof", {"status": "open"}, ctx)
        self.assertEqual(incomplete.decision, HOLD)
        flawed = a5.review_validity(self.problem, kit, formulation(), "cover", "proof", {"status": "open"}, ctx)
        self.assertEqual(flawed.decision, REVISE)
        self.assertEqual(sorted(p.name for p in (ctx.run_dir / "reviews").glob("C4-*.json")),
                         ["C4-1.json", "C4-2.json", "C4-3.json", "C4-4.json"])

    def test_release_is_deterministic(self):
        kit, ctx = self.kit()
        llm.set_responder(Script({}))  # any model call would fail the test
        native = self.run_candidate(FEASIBLE, [*self.problem.public, *kit.stress], ctx)
        docker = Report([r for r in native.results if r.kind == "public"])
        passed = a5.review_release(self.problem, kit, Candidate(FEASIBLE, "A2"), native, docker, ctx)
        self.assertEqual(passed.decision, PASS)
        self.assertTrue(passed.untested)
        self.assertNotIn(kit.stress[0].name, (ctx.run_dir / "reviews" / "C5-1.json").read_text())
        broken = Report([RunResult(case=r.case, kind=r.kind, status=CRASH, message="ImportError in the image",
                                   objective=None, claimed=None, seconds=1.0, limit=r.limit) for r in docker.results])
        failed = a5.review_release(self.problem, kit, Candidate(FEASIBLE, "A2"), native, broken, ctx)
        self.assertEqual(failed.decision, REVISE)
        self.assertTrue(all(f.owner == "A2" for f in failed.findings if "[docker]" in f.observation))
        both = Candidate("import highspy\nimport ortools\n" + FEASIBLE, "A2")
        self.assertEqual(a5.review_release(self.problem, kit, both, native, docker, ctx).decision, REVISE)


if __name__ == "__main__":
    unittest.main()
