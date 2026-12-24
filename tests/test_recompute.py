"""The independent objective without a published checker (fora/recompute.py, docs/INDEPENDENT-OBJECTIVE.md). Offline:
toy knapsack problems whose checker is None, hand-written A5 kits, the real engine and the real verifier processes.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_recompute.py' -v
"""

import json
import shutil
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fora import coordinator, docker_gate, engine, evidence, evolve_eval, instances, recompute, selection
from fora.agents import a3_evolution, a5_checker
from fora.types import (CHECKER_ERROR, INFEASIBLE, OK, PUBLIC, TINY, TRAIN, VALIDATION, BudgetExceeded, Candidate, Case,
                        Kit, Report, RunResult)
from tests.support import algo_python, make_ctx, toy_problem
from tests.test_paired import NAMES, Paired

VERIFIER = '''
def verify(instance, solution):
    items = {it["id"]: it for it in instance["items"]}
    chosen = solution.get("chosen")
    if not isinstance(chosen, list) or len(set(chosen)) != len(chosen) or any(i not in items for i in chosen):
        return {"feasible": False, "objective": None, "violations": ["I1: chosen must list distinct item ids"]}
    if sum(items[i]["weight"] for i in chosen) > instance["capacity"]:
        return {"feasible": False, "objective": None, "violations": ["I2: over capacity"]}
    return {"feasible": True, "objective": float(sum(items[i]["value"] for i in chosen)), "violations": []}
'''
SECOND = VERIFIER + "\n# written apart\n"
COUNTS_ITEMS = VERIFIER.replace('float(sum(items[i]["value"] for i in chosen))', "float(len(chosen))")
SUBTLE = VERIFIER.replace('for i in chosen)), "violations"', 'for i in chosen) + (len(chosen) > 1)), "violations"')
CRASHES = "def verify(instance, solution):\n    raise RuntimeError('SECRET-SOURCE')\n"
ECHOES = VERIFIER.replace('float(sum(items[i]["value"] for i in chosen))', 'solution["objective_value"]')
ACCEPTS_ALL = '''
def verify(instance, solution):
    try:
        value = float(sum(it["value"] for it in instance["items"] if it["id"] in solution["chosen"]))
    except TypeError:
        value = 0.0
    return {"feasible": True, "objective": value, "violations": []}
'''
BRUTE = '''
from itertools import combinations
def tiny_instances():
    return []
def brute_force(instance):
    best = max((c for r in range(len(instance["items"]) + 1) for c in combinations(instance["items"], r)
                if sum(i["weight"] for i in c) <= instance["capacity"]), key=lambda c: sum(i["value"] for i in c))
    value = float(sum(i["value"] for i in best)) + EXTRA
    return {"feasible": True, "objective": value, "why": "",
            "solution": {"objective_value": value, "chosen": [i["id"] for i in best]}}
'''
ONE = {"capacity": 1, "items": [{"id": 0, "weight": 1, "value": 3}]}
TWO = {"capacity": 2, "items": [{"id": 0, "weight": 1, "value": 3}, {"id": 1, "weight": 1, "value": 4}]}


def claims(value: str) -> str:
    """A solver that takes every item and reports `value` (an expression over the true total)."""
    return ("def solve(instance, time_limit_s):\n"
            "    total = float(sum(it['value'] for it in instance['items']))\n"
            f"    return {{'objective_value': {value}, 'chosen': [it['id'] for it in instance['items']]}}\n")


HONEST, LIAR = claims("total"), claims("total + 1.0")


class Judged(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-recompute-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.python = algo_python()
        self.problem = replace(toy_problem(), checker=None)
        recompute._examined.clear()

    def write(self, name: str, data) -> str:
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return str(path)

    def case(self, name: str, instance: dict = ONE, kind: str = VALIDATION, reference: float | None = None) -> Case:
        expected = {"feasible": True, "witness_objective": reference} if reference is not None else None
        return Case(name, self.write(f"cases/{name}.json", instance), 10, kind, expected=expected)

    def kit(self, run: str, verifier: str, tiny: tuple[dict, ...] = (ONE,), *, extra: str = "0") -> Path:
        """A run folder with an A5 kit: `tiny` instances whose optimum takes every item, and an enumeration that is
        off by `extra`."""
        folder = self.tmp / run
        cases = []
        for k, instance in enumerate(tiny):
            value = float(sum(i["value"] for i in instance["items"]))
            solution = self.write(f"{run}/tiny/{k}.solution.json",
                                  {"objective_value": value, "chosen": [i["id"] for i in instance["items"]]})
            cases.append(Case(f"a5_{k}", self.write(f"{run}/tiny/{k}.json", instance), 5, TINY,
                              expected={"feasible": True, "objective": value, "solution": solution}))
        self.write(f"{run}/a5_private/kit.json", Kit(["I1"], verifier, cases, []).to_dict())
        (folder / "a5_private" / "tiny.py").write_text(BRUTE.replace("EXTRA", extra))
        return folder

    def pair(self, first: str = VERIFIER, second: str = SECOND, **kw) -> recompute.Judge:
        return recompute.Judge(self.python, [self.kit("opus", first, **kw), self.kit("gpt", second, **kw)])

    def run_on(self, solver: str, checker, *cases: Case, keep: Path | None = None) -> list[RunResult]:
        return engine.evaluate(engine.compose(solver), cases, slug="toy", python=self.python, checker=checker,
                               keep=keep).results

    def one(self, solver: str, checker, instance: dict = TWO) -> RunResult:
        return self.run_on(solver, checker, self.case("one", instance))[0]


class RankingTests(Judged):
    def compare(self, checker) -> dict:
        one = {"capacity": 1, "items": [{"id": 0, "weight": 1, "value": 1}]}
        cases = [self.case(f"v{k}", one | {"capacity": k + 1}, reference=1.0) for k in range(5)]
        texts = {"honest": HONEST, "liar": LIAR}
        return selection.head_to_head(
            ["honest", "liar"], cases,
            lambda name, batch, label, seed: Report(self.run_on(texts[name], checker, *batch)),
            incumbent=None, direction="maximize", policy=selection.Policy(min_ordinary=5, min_adversarial=0))

    def test_five_cases_the_liar_with_the_same_decisions_never_beats_the_honest_solver(self):
        decision = self.compare(self.pair())
        self.assertEqual((decision["outcome"], decision["winner"]), (selection.FIRST, "honest"))
        self.assertEqual(decision["profiles"]["honest"]["Q"], 1.0)
        self.assertTrue(decision["blockers"]["liar"])

    def test_nothing_is_ranked_while_the_verifiers_disagree_or_none_exists(self):
        for checker in (self.pair(second=SUBTLE.replace("> 1", "> 0"), tiny=()), None):
            decision = self.compare(checker)
            self.assertEqual((decision["outcome"], decision["winner"]), (selection.HOLD, None))
            self.assertFalse(decision["incumbent_failures"])


class JudgeTests(Judged):
    def test_two_verifiers_agree_and_only_their_value_counts(self):
        judge = self.pair()
        row = self.one(HONEST, judge)
        self.assertEqual((row.status, row.objective, row.checked), (OK, 7.0, False))
        self.assertEqual(row.verifier_count, 2)
        self.assertIn("2 independent verifiers", row.message)
        self.assertEqual(self.one(claims("total + 1e-7"), judge).objective, 7.0)  # within tolerance: never the claim
        for lie in (LIAR, claims("total - 1.0")):
            row = self.one(lie, judge)
            self.assertEqual((row.status, row.objective), (INFEASIBLE, None))
            self.assertIn("recomputed from the decisions=7.0", row.message)

    def test_a_rejection_by_both_is_the_solvers_failure(self):
        row = self.one(HONEST, self.pair(), TWO | {"capacity": 1})
        self.assertEqual((row.status, row.objective), (INFEASIBLE, None))
        self.assertIn("I2: over capacity", row.message)

    def test_a_single_kit_run_says_that_it_rests_on_one_verifier(self):
        judge = recompute.Judge(self.python, [self.kit("solo", VERIFIER)])
        row = self.one(HONEST, judge)
        self.assertIn("by one independent verifier", row.message)
        self.assertEqual(row.verifier_count, 1)
        self.assertEqual(self.one(LIAR, judge).status, INFEASIBLE)

    def test_matching_folder_names_do_not_hide_a_disagreement(self):
        runs = [self.kit("A/verify-gpt", SUBTLE), self.kit("B/verify-gpt", VERIFIER)]
        for order in (runs, runs[::-1]):
            row = self.one(HONEST, recompute.Judge(self.python, order))
            self.assertEqual((row.status, row.verifier_count), (CHECKER_ERROR, 0))

    def test_a_crash_on_either_negative_probe_is_a_failed_self_test(self):
        for condition, why in (('solution["objective_value"] != 3', "wrong reported objective"),
                               ('not isinstance(solution["chosen"], list)', "malformed decisions")):
            bad = VERIFIER.replace("    items =", f"    if {condition}: raise ValueError('SECRET')\n    items =")
            row = self.one(HONEST, self.pair(second=bad))
            self.assertEqual(row.status, CHECKER_ERROR)
            self.assertIn(why, row.message)
            self.assertNotIn("SECRET", row.message)

    def test_a_missing_or_copied_second_verifier_is_not_an_agreement(self):
        first = self.kit("opus", VERIFIER)
        for second in (self.tmp / "none", self.kit("copy", VERIFIER), self.kit("blank", " ")):
            row = self.one(HONEST, recompute.Judge(self.python, [first, second]))
            self.assertEqual((row.status, row.objective, row.measured), (CHECKER_ERROR, None, False))
            self.assertIn("1 of 2", row.message)

    def test_damaged_kit_or_example_gives_no_verdict(self):
        judge = self.pair()
        self.write("gpt/tiny/0.solution.json", [])
        self.assertEqual(self.one(HONEST, judge).status, CHECKER_ERROR)
        self.write("gpt/a5_private/kit.json", {"verifier": SECOND, "tiny": [None]})
        self.assertEqual(self.one(HONEST, judge).status, CHECKER_ERROR)

    def test_a_crash_is_never_a_verdict_and_never_shows_the_verifiers_source(self):
        for judge in (self.pair(second=CRASHES, tiny=()), recompute.Judge(self.python, [self.kit("s", CRASHES, ())])):
            row = self.one(HONEST, judge)
            self.assertEqual(row.status, CHECKER_ERROR)
            self.assertIn("gave no verdict", row.message)
            self.assertNotIn("SECRET", row.message)

    def test_a_verifier_defective_on_its_own_tiny_cases_never_judges(self):
        for source, why in ((COUNTS_ITEMS, "enumerated optimum"), (ECHOES, "reported objective"),
                            (ACCEPTS_ALL, "malformed decisions"), (CRASHES, "enumerated optimum")):
            row = self.one(HONEST, self.pair(second=source))
            self.assertEqual(row.status, CHECKER_ERROR, why)
            self.assertIn("gpt's verifier is defective", row.message)
            self.assertIn(why, row.message)
            self.assertNotIn("opus", row.message)

    def test_a_disagreement_names_the_verifier_its_own_enumeration_refutes_and_still_holds(self):
        opus, gpt = self.kit("opus", VERIFIER, (TWO,)), self.kit("gpt", SUBTLE, (ONE,))  # gpt's own case misses it
        row = self.one(HONEST, recompute.Judge(self.python, [opus, gpt]))
        self.assertEqual((row.status, row.objective), (CHECKER_ERROR, None))
        self.assertIn("gpt's verifier is defective: it fails opus's tiny case a5_0", row.message)
        self.assertEqual(self.run_on(HONEST, recompute.Judge(self.python, [opus, gpt]), self.case("x", ONE))[0].status,
                         OK)  # where both agree the answer is measured

    def test_a_disagreement_its_tiny_cases_cannot_explain_blames_nobody(self):
        opus, gpt = self.kit("opus", VERIFIER, (TWO,)), self.kit("gpt", SUBTLE, (ONE,), extra="1")
        row = self.one(HONEST, recompute.Judge(self.python, [opus, gpt]))
        self.assertEqual(row.status, CHECKER_ERROR)
        self.assertIn("do not show which one is wrong", row.message)

    def test_the_examination_and_the_diagnosis_run_once_per_kit(self):
        judge = recompute.Judge(self.python, [self.kit("opus", VERIFIER, (TWO,)), self.kit("gpt", SUBTLE, (ONE,))])
        with mock.patch.object(recompute, "_examine", wraps=recompute._examine) as examined, \
                mock.patch.object(recompute, "diagnose", wraps=recompute.diagnose) as diagnosed:
            self.run_on(HONEST, judge, *(self.case(f"c{k}", TWO | {"capacity": 2 + k}) for k in range(4)))
        self.assertEqual((examined.call_count, diagnosed.call_count), (2, 2))

    def test_a_changed_example_under_the_same_name_and_value_is_examined_again(self):
        run = self.kit("opus", VERIFIER, (TWO,))
        first = recompute.Verifier(run, a5_checker.load_kit(run))
        before = first.digest
        self.assertEqual(recompute.examine(self.python, first), "")
        self.write("opus/tiny/0.solution.json", {"objective_value": 7.0, "chosen": [0]})  # worth 3
        again = recompute.Verifier(run, a5_checker.load_kit(run))
        self.assertNotEqual(again.digest, before)
        self.assertIn("enumerated optimum", recompute.examine(self.python, again))

    def test_a_deadline_interrupts_the_verification_and_scores_nothing(self):
        answer = Path(self.write("answer.json", {"objective_value": 7.0, "chosen": [0, 1]}))
        with self.assertRaises(BudgetExceeded):
            self.pair()(self.case("late", TWO).path, answer, 7.0, deadline=time.time() - 1)


class CallerTests(Judged):
    def test_with_a_published_checker_nothing_changes(self):
        published = toy_problem()
        ctx = make_ctx(tmp=self.kit("run", VERIFIER))
        ctx.kit_runs = (ctx.run_dir,)
        self.assertEqual(recompute.checker_for(published, ctx), published.checker)
        self.assertEqual(recompute.latest(ctx.settings, published, self.python), published.checker)
        self.assertEqual(recompute.job_entry(published, ctx), {})
        with mock.patch.object(a5_checker, "_verify_many", side_effect=AssertionError("no verifier runs")):
            row = self.run_on(HONEST, published.checker, self.case("p", TWO))[0]
        self.assertEqual((row.status, row.message, row.objective, row.checked), (OK, "feasible", 7.0, True))

    def test_the_coordinators_evaluation_of_a_problem_without_a_checker(self):
        ctx = make_ctx(tmp=self.kit("run", VERIFIER))
        run = coordinator._Run(self.problem, ctx)
        rows = {}
        for name, solver in (("honest", HONEST), ("liar", LIAR)):
            rows[name] = run.evaluate(Candidate(solver=solver, origin="A2"), [self.case("t", TWO, TRAIN)], "C1")
        self.assertEqual(rows["honest"].objectives(), {"t": 7.0})
        self.assertEqual((rows["liar"].objectives(), rows["liar"].feasible), ({}, 0))

    def test_the_final_step_judges_every_contender_with_both_tracks_kits(self):
        h = Paired(self)
        h.problem = replace(h.problem, checker=None)
        seen = []
        inner = engine.evaluate.side_effect

        def spy(source, cases, **kw):
            seen.append((str(kw.get("keep") or ""), kw["checker"]))
            return inner(source, cases, **kw)

        engine.evaluate.side_effect = spy
        h.run()
        tracks = {(h.run_dir / n).resolve() for n in NAMES}
        final = [c for keep, c in seen if f"{h.run_dir}/final" in keep]
        self.assertTrue(final)
        for judge in final:
            self.assertEqual((set(judge.runs), judge.required), (tracks, 2))
        for name in NAMES:  # inside a track: its own kit alone
            for judge in (c for keep, c in seen if f"{h.run_dir}/{name}/" in keep):
                self.assertEqual((judge.runs, judge.required), ([(h.run_dir / name).resolve()], 1))

    def test_docker_answers_are_judged_from_the_decisions_and_unjudged_ones_hold_c5(self):
        case = self.case("p", TWO, PUBLIC)

        def replayed(claimed, solution=True):
            kept = self.write("image/p.json", {"objective_value": claimed, "chosen": [0, 1]}) if solution else None
            return Report([RunResult("p", PUBLIC, OK, "ok", claimed, claimed, 1.0, 10, solution=kept)])

        def gate(report, checker):
            found = docker_gate.recheck(report, [case], python=self.python, checker=checker)
            return docker_gate.verdict(found)[0], found.results[0].objective

        judge = self.pair()
        self.assertEqual(docker_gate.recheck(replayed(7.0), [case], python=self.python,
                                             checker=judge).results[0].verifier_count, 2)
        self.assertEqual(gate(replayed(7.0), judge), ("pass", 7.0))
        self.assertEqual(gate(replayed(8.0), judge), ("fail", None))
        self.assertEqual(gate(replayed(7.0), None), ("incomplete", None))
        self.assertEqual(gate(replayed(7.0, solution=False), judge), ("incomplete", None))

    def test_a_search_gains_nothing_by_lying_and_its_job_holds_no_verifier_code(self):
        ctx = make_ctx(tmp=self.kit("run", VERIFIER))
        case = self.case("t", TWO, TRAIN)
        formulation = SimpleNamespace(text=lambda: "model")
        job = a3_evolution.build_job(self.problem, Candidate(solver=HONEST, origin="A2"), formulation, [case],
                                     {"t": 7.0}, ctx, out_dir=self.tmp / "out", iterations=1, top=1, max_calls=1)
        job = json.loads(json.dumps(job))
        self.assertNotIn("def verify", json.dumps(job))
        self.assertNotIn("a5_private", json.dumps(job["phases"]))
        scores = {}
        for name, solver in (("honest", HONEST), ("liar", LIAR)):
            metrics, artifacts, _ = evolve_eval.evaluate_solver(job, solver)
            scores[name] = metrics["combined_score"]
            self.assertNotIn("def verify", json.dumps(artifacts))
        self.assertEqual(scores, {"honest": 1.0, "liar": 0.0})

    def test_stored_evidence_is_bound_to_the_verifiers_that_judged_it(self):
        case, keep = self.case("t", TWO, TRAIN), self.tmp / "keep"

        def evaluated(judge):
            store = evidence.Store(self.tmp / "store", python=self.python, checker=judge, slug="toy", workers=1)
            return evidence.evaluate(HONEST, [case], store=store, keep=keep, origin={}, run=lambda todo: Report(
                self.run_on(HONEST, judge, *todo, keep=keep)))[1]

        judge = recompute.Judge(self.python, [self.kit("run", VERIFIER)])
        self.assertEqual((set(evaluated(judge)), set(evaluated(judge))), (set(), {"t"}))
        self.kit("run", SECOND)  # the kit's verifier was corrected
        self.assertEqual(set(evaluated(judge)), set())

    def test_a_replay_outside_a_run_uses_the_newest_runs_kits(self):
        settings = SimpleNamespace(runs_dir=self.tmp / "runs")
        slug = self.problem.slug
        self.assertEqual(recompute.latest(settings, self.problem, self.python).verifiers(), [])
        self.kit(f"runs/{slug}/R1", VERIFIER)
        time.sleep(0.02)
        for name, source in (("opus", VERIFIER), ("gpt", SECOND), ("final", SECOND)):
            self.kit(f"runs/{slug}/R2/{name}", source)
        judge = recompute.latest(settings, self.problem, self.python)
        self.assertEqual({r.parent.name for r in judge.runs}, {"R2"})
        self.assertEqual((len(judge.runs), judge.required), (2, 2))

    def test_a_combined_run_before_its_first_kit_prevents_single_verifier_replay(self):
        settings = SimpleNamespace(runs_dir=self.tmp / "runs")
        self.kit(f"runs/{self.problem.slug}/old", VERIFIER)
        (settings.runs_dir / self.problem.slug / "new" / "team").mkdir(parents=True)
        judge = recompute.latest(settings, self.problem, self.python)
        self.assertEqual((judge.required, judge.runs), (2, []))

    def test_combined_replay_cannot_fall_back_to_two_untested_claim_echoes(self):
        settings = SimpleNamespace(runs_dir=self.tmp / "runs")
        prefix = f"runs/{self.problem.slug}/old"
        (settings.runs_dir / self.problem.slug / "new" / "team").mkdir(parents=True)
        self.kit(f"{prefix}/opus", ECHOES, ())
        self.kit(f"{prefix}/gpt", ECHOES + "\n# second", ())
        self.assertEqual(self.one(LIAR, recompute.latest(settings, self.problem, self.python)).status, CHECKER_ERROR)
        self.kit(f"{prefix}/opus", VERIFIER)
        self.kit(f"{prefix}/gpt", SECOND)
        self.assertEqual(self.one(LIAR, recompute.latest(settings, self.problem, self.python)).status, INFEASIBLE)

    def test_a_witness_reference_is_the_recomputed_value_or_none(self):
        ctx = make_ctx(tmp=self.kit("run", VERIFIER))
        instance = Path(self.case("w", TWO).path)

        def check(value, name):
            witness = Path(self.write(f"{name}.json", {"objective_value": value, "chosen": [0, 1]}))
            return instances._check_witness(self.problem, ctx, instance, witness, self.tmp / "made", name, None)[:2]

        self.assertEqual(check(7.0, "good")[0]["witness_objective"], 7.0)
        expected, problem = check(9.0, "lie")
        self.assertIsNone(expected)
        self.assertIn("recomputed from the decisions=7.0", problem)
        ctx.kit_runs = (ctx.run_dir, self.tmp / "none")
        self.assertEqual(check(7.0, "alone"), (None, None))  # the second kit is missing: unverified, not rejected

    def test_a5_reads_a_false_claim_as_the_solvers_defect_and_an_unsettled_row_as_nobodys(self):
        case = self.case("p", TWO, PUBLIC)
        accepts = {"feasible": True, "objective": 7.0, "violations": [], "error": None}
        rejects = {"feasible": False, "objective": None, "violations": ["I2"], "error": None}

        def kinds(status, message, verdict):
            row = RunResult("p", PUBLIC, status, message, None, 8.0, 1.0, 10)
            return [i.kind for i in a5_checker._classify(row, case, verdict, "maximize", "A2", False)[1]]

        self.assertEqual(kinds(INFEASIBLE, recompute.REJECTED + "one independent verifier)", accepts), ["defect"])
        self.assertEqual(kinds(CHECKER_ERROR, recompute.UNSETTLED + ": they disagree.", rejects), ["unverified"])


if __name__ == "__main__":
    unittest.main()
