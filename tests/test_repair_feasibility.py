"""Feasibility-first solvers and failure-driven repair (improvements 6 and 14). Owner: five-repair.

    starter/.venv/bin/python -m unittest tests.test_repair_feasibility -v

Failure classes (fora.feasibility), A2's feasibility gate on the toy knapsack (real engine, fake model), A5's
"empty" class, and the coordinator's gate, blocking regression cases and repair loop (mocked agents).
"""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fora import coordinator, feasibility, llm
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (INFEASIBLE, OK, PASS, REGRESSION, REVISE, TIMEOUT, TRAIN, Candidate, Case, Report,
                        RunResult)
from tests.support import Script, make_ctx, toy_problem
from tests.test_a1a2_samples import GREEDY, a2_reply, formulation_json
from tests.test_coord_flow import Harness, review

GIVE_UP = '''import time


# EVOLVE-BLOCK-START
def _order(items):
    return sorted(items, key=lambda it: (-it["value"] / max(it["weight"], 1), it["id"]))
# EVOLVE-BLOCK-END


def solve(instance, time_limit_s):
    start = time.monotonic()
    if len(instance["items"]) > 8:  # the "construction" gives up on larger instances
        return {"objective_value": 0, "chosen": []}
    capacity = instance["capacity"]
    chosen, load = [], 0
    for item in _order(instance["items"]):
        if load + item["weight"] <= capacity:
            chosen.append(item["id"])
            load += item["weight"]
    picked = set(chosen)
    value = sum(it["value"] for it in instance["items"] if it["id"] in picked)
    return {"objective_value": value, "chosen": chosen}
'''
GIVE_UP_V2 = GIVE_UP.replace("> 8:", "> 9:")


def result(case: str, status: str, solution: str | None = None, objective=None, kind=TRAIN) -> RunResult:
    return RunResult(case=case, kind=kind, status=status, message="feasible" if status == OK else "Infeasible: x",
                     objective=objective, claimed=objective, seconds=0.1, limit=5, solution=solution, checked=True)


class Files:
    def __init__(self, test: unittest.TestCase):
        self.root = Path(tempfile.mkdtemp(prefix="fora-feas-"))
        test.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def json(self, name: str, data) -> str:
        path = self.root / name
        path.write_text(json.dumps(data))
        return str(path)


class FailureClassTest(unittest.TestCase):
    def setUp(self):
        self.files = Files(self)
        self.witness = self.files.json("w.json", {"objective_value": 100, "chosen": list(range(1, 41))})
        self.case = Case("c", self.files.json("c.json", {}), 5, TRAIN,
                         expected={"feasible": True, "witness": self.witness, "witness_objective": 100.0})

    def classify(self, status, solution, objective=None, direction="maximize"):
        path = self.files.json("s.json", solution) if solution is not None else None
        return feasibility.classify(result("c", status, path, objective), self.case, direction=direction)

    def test_empty_is_its_own_class(self):
        self.assertEqual(self.classify(INFEASIBLE, {"objective_value": 0, "chosen": []})["class"], feasibility.EMPTY)
        self.assertEqual(self.classify(INFEASIBLE, {"objective_value": 3, "chosen": [1]})["class"],
                         feasibility.EMPTY)  # near-empty: 1 of the witness's 40 decision entries (< 5%)
        self.assertEqual(self.classify(INFEASIBLE, {"objective_value": 3, "chosen": list(range(1, 30))})["class"],
                         INFEASIBLE)
        # a feasible but empty answer far from the witness (maximize: 0 vs 100) is empty, not a mere gap
        self.assertEqual(self.classify(OK, {"objective_value": 0, "chosen": []}, 0.0)["class"], feasibility.EMPTY)
        self.assertEqual(self.classify(OK, {"objective_value": 50, "chosen": list(range(1, 30))}, 50.0)["class"],
                         feasibility.GAP)
        self.assertIsNone(self.classify(OK, {"objective_value": 99, "chosen": list(range(1, 30))}, 99.0)["class"])
        self.assertEqual(self.classify(TIMEOUT, None)["class"], TIMEOUT)
        self.assertTrue(feasibility.is_feasibility_failure(feasibility.EMPTY))
        self.assertFalse(feasibility.is_feasibility_failure(feasibility.GAP))

    def test_atoms_ignore_the_objective_and_blank_values(self):
        self.assertEqual(feasibility.decision_atoms({"objective_value": 7, "x": [0, 0, 1], "y": {"a": None}}), 1)
        self.assertEqual(feasibility.decision_atoms({"objective_value": 7}), 0)

    def test_a6_counts_a_near_empty_rejected_answer_as_an_empty_defeat(self):
        problem = toy_problem()
        path = self.files.json("s.json", {"objective_value": 3, "chosen": [1]})
        row = a6.classify(problem, self.case, result("c", INFEASIBLE, path), gap=0.1)
        self.assertEqual((row["defeat"], row["class"]), ("empty", feasibility.EMPTY))
        self.assertIn("empty", a6.FEASIBILITY_DEFEATS)
        self.assertNotIn("gap", a6.FEASIBILITY_DEFEATS)


class A5EmptyClassTest(unittest.TestCase):
    def test_empty_decisions_on_a_known_feasible_case_are_an_empty_defect(self):
        files = Files(self)
        case = Case("train-k0", files.json("i.json", {}), 5, TRAIN, expected={"feasible": True, "witness_objective": 50})
        path = files.json("s.json", {"objective_value": 0, "chosen": []})
        row, issues = a5._classify(result("train-k0", INFEASIBLE, path), case, None, "maximize", "A2", False)
        self.assertEqual(row["outcome"], "empty")
        self.assertEqual(row["class"], feasibility.EMPTY)
        defect = next(i for i in issues if i.kind == "defect")
        self.assertIn("EMPTY decisions", defect.finding.observation)
        self.assertTrue(defect.locked and defect.finding.confirmed)
        self.assertEqual((defect.finding.owner, defect.finding.witness), ("A2", case.path))
        # a non-empty rejected answer keeps the "infeasible" wording
        path2 = files.json("s2.json", {"objective_value": 5, "chosen": [1, 2, 3]})
        row2, issues2 = a5._classify(result("train-k0", INFEASIBLE, path2), case, None, "maximize", "A2", False)
        self.assertEqual(row2["outcome"], "defect")
        self.assertIn("published checker rejects", issues2[0].finding.observation)


class A2GateTest(unittest.TestCase):
    """The feasibility gate on the toy knapsack: the gate case has 12 items and a planted witness."""

    def setUp(self):
        self.files = Files(self)
        self.problem = toy_problem()
        self.formulation = a1.parse_formulation(formulation_json(), version=1)
        self.method = self.formulation.methods[0]
        items = [{"id": i, "weight": 3 + i % 5, "value": 10 + 7 * i % 23} for i in range(12)]
        witness = self.files.json("gate.witness.json", {"objective_value": 10, "chosen": [0]})
        self.gate = [Case("train-k0-1", self.files.json("train-k0-1.json", {"capacity": 20, "items": items}), 5,
                          TRAIN, expected={"feasible": True, "witness": witness, "witness_objective": 10.0})]

    def tearDown(self):
        llm.set_responder(None)

    def test_empty_answer_on_the_gate_goes_back_to_a2(self):
        fake = Script({"a2": [a2_reply(GIVE_UP), a2_reply(GREEDY)]})
        ctx = make_ctx(fake)
        candidate = a2.build(self.problem, self.formulation, self.method, ctx, gate=self.gate)
        build = fake.requests[0][1][-1]["content"]
        for needle in ("4a. Feasibility first", "Feature-rich training instances", "train-k0-1",
                       "Feasibility first (A1's strategy)"):
            self.assertIn(needle, build)
        self.assertEqual([r[0] for r in fake.requests], ["a2:build", "a2:fix"])
        fix = fake.requests[1][1][-1]["content"]
        self.assertIn("EMPTY OR NEAR-EMPTY DECISIONS", fix)
        self.assertIn("known feasible solution", fix)
        self.assertNotIn("objective 10", fix)
        self.assertEqual(candidate.solver, GREEDY)
        self.assertEqual(candidate.metrics["gate"]["failed"], [])
        self.assertEqual([h["gate_failures"] for h in candidate.metrics["history"]], [1, 0])

    def test_a_build_still_failing_the_gate_is_only_the_fallback(self):
        fake = Script({"a2": [a2_reply(GIVE_UP), a2_reply(GIVE_UP_V2)]})
        ctx = make_ctx(fake, overrides={"budget": {"repairs": 1}})
        candidate = a2.build(self.problem, self.formulation, self.method, ctx, gate=self.gate)
        self.assertEqual(candidate.metrics["gate"]["failed"], ["train-k0-1"])
        self.assertEqual(candidate.metrics["gate"]["witnesses"], {"train-k0-1": self.gate[0].path})


class CoordinatorGateTest(unittest.TestCase):
    def witnessed_train(self, h: Harness):
        build = h.a6_build

        def built(*args, **kw):
            out = build(*args, **kw)
            out["train"] = [replace(c, expected={"feasible": True}) for c in out["train"]]
            return out

        h.mock_a6_build.side_effect = built

    def test_baseline_builds_a6_datasets_and_gates_a2_before_c1(self):
        h = Harness(self, overrides={"data": {"gate": 1}})
        self.witnessed_train(h)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        self.assertIn(("a6_build", False), h.order)  # datasets without an incumbent, in the baseline phase
        self.assertEqual(state["gate"], ["train-0"])
        self.assertEqual(h.gates[0], ["train-0"])  # A2's build received the gate
        c1, c2 = h.evaluations[0][1], h.evaluations[1][1]
        self.assertIn("train-0", [c.name for c in c1])
        self.assertIn("train-0", [c.name for c in c2])
        # the improve phase reuses them: A6 runs its adversarial loop only
        h.order.clear()
        coordinator.improve_phase(h.problem, h.ctx)
        call = h.mock_a6_build.call_args
        self.assertTrue(call.kwargs.get("existing"))

    def test_gate_off_keeps_the_old_order(self):
        h = Harness(self, overrides={"data": {"gate": 0}})
        coordinator.baseline_phase(h.problem, h.ctx)
        self.assertNotIn(("a6_build", False), h.order)
        self.assertEqual([c.name for c in h.evaluations[0][1]], [h.problem.public[0].name, "tiny-a"])


class RepairLoopTest(unittest.TestCase):
    """A6 finds that the released baseline answers a witnessed case with empty decisions."""

    def setup(self, *, defeat="empty", block=None, fixed=lambda tag: "r" in tag):
        overrides = {"data": {"gate": 0, "adversary": {"block": block}}} if block else {"data": {"gate": 0}}
        h = Harness(self, overrides=overrides)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        self.base_id, self.base_source = state["incumbent"]["id"], h.released_source()
        build = h.a6_build

        def built(*args, **kw):
            out = build(*args, **kw)
            out["adversarial"]["train"] = [replace(c, expected={"feasible": True, "defeat": defeat,
                                                                "why": "A6 adversarial case"})
                                           for c in out["adversarial"]["train"]]
            return out

        h.mock_a6_build.side_effect = built
        h.outcome = lambda tag, c: (INFEASIBLE, None) if c.name.endswith("adv-train-x") and not fixed(tag) \
            else (OK, 10.0)
        h.order.clear()
        h.evaluations.clear()
        return h

    def test_feasibility_defeat_blocks_and_is_repaired(self):
        h = self.setup()
        state = coordinator.improve_phase(h.problem, h.ctx)
        regression = [c["name"] for c in json.loads((h.ctx.run_dir / coordinator.KIT).read_text())["regression"]]
        self.assertIn("block-adv-train-x", regression)
        repair = state["repairs"][0]
        self.assertEqual(repair["failing"], ["block-adv-train-x"])
        self.assertEqual((repair["owner"], repair["sources"], repair["outcome"]), ("A1/A2", ["A6"], "resolved"))
        self.assertTrue(repair["attempts"] and repair["attempts"][0]["owners"] == ["A2"])
        self.assertNotEqual(state["incumbent"]["id"], self.base_id)
        self.assertEqual(state["baseline"]["id"], state["incumbent"]["id"])  # the repaired solver is the new baseline
        self.assertIn(self.base_id, [v["id"] for v in state["verified"]])
        self.assertIn("r", h.released_source().splitlines()[0])
        self.assertTrue(any(e["event"] == "blocked" for e in state["history"]))  # A5's PASS was overruled
        # every repaired candidate reran every regression case at its checkpoint (C2: the runs with sealed cases)
        repaired = [cases for tag, cases in h.evaluations if "r" in tag and any(c.kind == "stress" for c in cases)]
        self.assertTrue(repaired and all("block-adv-train-x" in [c.name for c in cases] for cases in repaired))

    def test_unresolved_repair_keeps_the_released_incumbent(self):
        h = self.setup(fixed=lambda tag: False)
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["repairs"][0]["outcome"], "unresolved")
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        self.assertEqual(h.released_source(), self.base_source)
        self.assertTrue(any("failure-driven repair unresolved" in u for u in state["unresolved"]))
        attempts = state["repairs"][0]["attempts"]
        self.assertGreaterEqual(len(attempts), 2)  # routed repeatedly until the same-failure limit / method switch
        # plan task 4: the attempt a method switch leaves behind is recorded too, never lost with the switch
        self.assertIn(["method switch"], [a["owners"] for a in attempts])
        self.assertTrue(all(a["failing"] for a in attempts if a["owners"] == ["method switch"]))

    def test_quality_only_defeat_stays_non_blocking_evidence(self):
        h = self.setup(defeat="gap")
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["repairs"], [])
        self.assertEqual(state["incumbent"]["id"], self.base_id)

    def test_block_none_switch_keeps_defeats_as_evidence(self):
        h = self.setup(block="none")
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["repairs"], [])
        self.assertFalse(any(c.name.startswith("block-") for c in h.kit.regression))

    def test_blocked_challenger_cannot_be_promoted(self):
        h = self.setup(fixed=lambda tag: False)
        h.evolved = [Candidate(solver="# TAG:H1\n" + "def solve(i, t):\n    return {}\n", origin="A3", method="m1")]
        h.outcome = lambda tag, c: (INFEASIBLE, None) if c.name.endswith("adv-train-x") else (
            (OK, 12.0) if tag == "H1" else (OK, 10.0))
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        rows = {r["variant"]: r for r in comparison["rows"]}
        self.assertTrue(any("block-adv-train-x" in b for b in rows["H"]["blockers"]))


class BlockingUnitTest(unittest.TestCase):
    def test_an_ok_but_empty_answer_on_a_blocking_case_blocks(self):
        h = Harness(self, overrides={"data": {"gate": 0}})
        coordinator.baseline_phase(h.problem, h.ctx)
        files = Files(self)
        witness = files.json("w.json", {"objective_value": 50, "chosen": [1, 2]})
        case = Case("block-x", files.json("x.json", {}), 5, REGRESSION,
                    expected={"feasible": True, "witness": witness, "witness_objective": 50.0, "blocking": True})
        unknown = Case("reg-unknown", case.path, 5, REGRESSION, expected={"feasible": None})
        run = coordinator._Run(h.problem, h.ctx)
        run.kit = replace(run.kit, regression=[case, unknown])
        empty = files.json("s.json", {"objective_value": 0, "chosen": []})
        report = Report([result("block-x", OK, empty, 0.0, REGRESSION),
                         result("reg-unknown", INFEASIBLE, None, None, REGRESSION)])
        self.assertEqual(run.blocking_failures(report), ["block-x"])  # unknown feasibility never blocks here
        revised = run.enforce_blocking(review("C2", PASS), report)
        self.assertEqual(revised.decision, REVISE)
        self.assertEqual(revised.findings[-1].owner, "A2")
        self.assertEqual(revised.findings[-1].witness, case.path)


class SelectionGateTest(unittest.TestCase):
    def test_empty_answer_on_a_known_feasible_case_fails_the_hard_gate(self):
        from fora import selection

        files = Files(self)
        witness = files.json("w.json", {"objective_value": 50, "chosen": [1, 2]})
        case = Case("block-x", files.json("x.json", {}), 5, REGRESSION,
                    expected={"feasible": True, "witness": witness, "witness_objective": 50.0})
        empty = files.json("s.json", {"objective_value": 0, "chosen": []})
        runs = [Report([result("block-x", OK, empty, 0.0, REGRESSION)])]
        policy = selection.Policy()
        blockers = selection.gates(runs, [case], known_feasible=set(), sealed=set(), policy=policy, margin=False,
                                   direction="maximize")
        self.assertTrue(any("empty decisions on known-feasible cases ['block-x']" in b for b in blockers), blockers)
        self.assertEqual(selection.gates(runs, [case], known_feasible=set(), sealed=set(), policy=policy,
                                         margin=False), [])  # without a direction: the earlier gates only
        sealed = selection.gates(runs, [case], known_feasible=set(), sealed={"block-x"}, policy=policy, margin=False,
                                 direction="maximize")
        self.assertTrue(any("1 sealed case(s)" in b for b in sealed) and not any("block-x" in b for b in sealed))


class GateChoiceAndReleaseTest(unittest.TestCase):
    def test_gate_prefers_feature_rich_witnessed_cases_and_release_blocks_on_them(self):
        h = Harness(self, overrides={"data": {"gate": 1}})
        run = coordinator._Run(h.problem, h.ctx)
        records = h.ctx.run_dir / "cases" / "train" / "records.json"
        records.parent.mkdir(parents=True, exist_ok=True)
        records.write_text(json.dumps({"t-none": {"levels": {"features": "none"}},
                                       "t-all": {"levels": {"features": "all"}}}))
        small, large = h.problem.public[0].path, h.problem.public[-1].path
        train = [Case("t-none", small, 5, TRAIN, expected={"feasible": True}),
                 Case("t-all", large, 5, TRAIN, expected={"feasible": True}),
                 Case("t-unknown", small, 5, TRAIN)]
        run.st["cases"] = {TRAIN: [c.to_dict() for c in train]}
        run.choose_gate(train)
        self.assertEqual(run.st["gate"], ["t-all"])  # every optional feature active beats a smaller plain case
        self.assertEqual([c.name for c in run.gate_cases()], ["t-all"])

    def test_c5_gate_fails_on_a_blocking_regression_failure(self):
        h = Harness(self, overrides={"data": {"gate": 0}})
        state = coordinator.baseline_phase(h.problem, h.ctx)
        case = Case("block-z", h.problem.public[0].path, 5, REGRESSION, expected={"feasible": True})
        kit = replace(h.kit, regression=[case])
        h.ctx.save(coordinator.KIT, kit.to_dict())
        h.outcome = lambda tag, c: (INFEASIBLE, None) if c.name == "block-z" else (OK, 10.0)
        state["incumbent"]["released"] = False
        record = coordinator.release(h.problem, h.ctx, state)
        self.assertFalse(record["passed"])
        self.assertTrue(any("blocking regression cases failed for feasibility" in g for g in record["gate"]))


class LoaderTest(unittest.TestCase):
    def test_the_loader_never_rebinds_solver_globals(self):
        """A solver helper named like a loader variable (here `_name`, `_file`, `_args`) must survive the fixed
        loader: the old loader's `for _name in ...` turned such a helper into a string at run time."""
        from fora import engine
        from tests.support import algo_python

        solver = ("_args = 'kept'\n\n\ndef _name(i):\n    return f'x[{i}]'\n\n\ndef _file():\n    return 1\n\n\n"
                  "def solve(instance, time_limit_s):\n    names = [_name(it['id']) for it in instance['items']]\n"
                  "    assert _args == 'kept' and _file() == 1 and names\n"
                  "    return {'objective_value': 0, 'chosen': []}\n")
        problem = toy_problem()
        report = engine.evaluate(engine.compose(solver), [problem.public[0]], slug=problem.slug, python=algo_python(),
                                 checker=problem.checker, workers=1)
        self.assertEqual(report.results[0].status, OK, report.results[0].log)


class AttributionTest(unittest.TestCase):
    """Who owns a failure on a blocking case, by ablation (A4 module, A3 change, else A1/A2 via A5)."""

    def setUp(self):
        self.h = Harness(self, overrides={"data": {"gate": 0}})
        coordinator.baseline_phase(self.h.problem, self.h.ctx)
        self.run = coordinator._Run(self.h.problem, self.h.ctx)
        self.case = Case("block-y", self.h.problem.public[0].path, 5, REGRESSION, expected={"feasible": True})
        self.run.kit = replace(self.run.kit, regression=[self.case])

    def test_a4_owns_a_failure_that_disappears_without_its_module(self):
        base = self.run.candidate(self.run.st["baseline"])
        with_module = replace(base, origin="A2+A4", strengthening="# TAG:cut\ndef separate(i, p, r):\n    return []\n")
        self.h.outcome = lambda tag, c: (INFEASIBLE, None) if "cut" in tag else (OK, 10.0)
        owner, start = self.run.attribute(with_module, [self.case])
        self.assertEqual(owner, "A4")
        self.assertIsNone(start.strengthening)

    def test_a3_owns_a_failure_its_baseline_does_not_have(self):
        evolved = Candidate(solver="# TAG:H9\ndef solve(i, t):\n    return {}\n", origin="A3", method="m1")
        self.h.outcome = lambda tag, c: (INFEASIBLE, None) if tag == "H9" else (OK, 10.0)
        owner, start = self.run.attribute(evolved, [self.case])
        self.assertEqual((owner, start.id), ("A3", self.run.st["baseline"]["id"]))

    def test_otherwise_a5_attributes_it_to_a1_or_a2(self):
        base = self.run.candidate(self.run.st["baseline"])
        self.h.outcome = lambda tag, c: (INFEASIBLE, None)
        self.assertEqual(self.run.attribute(base, [self.case])[0], "A1/A2")


if __name__ == "__main__":
    unittest.main()
