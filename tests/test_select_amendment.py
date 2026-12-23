"""Amendment P0-1: one comparison rule for every replacement (fora.selection.head_to_head), offline.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_select_amendment.py' -v
"""

import json
import unittest
from dataclasses import replace
from unittest import mock

from fora import config, coordinator, registry, selection, suites
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, HOST_SLEPT, NO_OUTPUT, OK, PUBLIC, REGRESSION, STRESS, TINY, TRAIN, VALIDATION,
                        Candidate, Case, Report, RunResult)
from tests.test_coord_flow import Harness, tagged
from tests.test_select_evidence import Scripted
from tests.test_select_flow import SelectFlowBase

REF = 100.0  # every scored case's checker-verified witness objective (maximization)


def witnessed(name: str, kind: str = VALIDATION) -> Case:
    return Case(name, "", 10, kind, expected={"feasible": True, "witness_objective": REF})


# The pilot suite: three ordinary and two adversarial validation cases, plus the weight-0 required cases.
CASES = [Case("public-1", "", 10, PUBLIC), witnessed("v1"), witnessed("v2"), witnessed("v3"),
         witnessed("a1", ADV_VALIDATION), witnessed("a2", ADV_VALIDATION),
         Case("tiny-1", "", 10, TINY, expected={"feasible": True, "objective": REF}),
         Case("train-1", "", 10, TRAIN), Case("regression-1", "", 10, REGRESSION, expected={"feasible": True})]


class Fake:
    """run(name, cases, label, seed) for head_to_head: objectives per contender and case (100 = a tie with the
    reference); a value may be a status (crash, no_output) or HOST_SLEPT (never measured). Records every call."""

    def __init__(self, table: dict[str, dict[str, object]]):
        self.table = table
        self.calls: list[tuple[str, tuple[str, ...], str]] = []

    def __call__(self, name, cases, label, seed):
        self.calls.append((name, tuple(c.name for c in cases), label))
        rows = []
        for c in cases:
            value = self.table[name].get(c.name, REF)
            status = value if isinstance(value, str) else OK
            rows.append(RunResult(case=c.name, kind=c.kind, status=status, message=status,
                                  objective=None if isinstance(value, str) else float(value),
                                  claimed=None, seconds=1.0, limit=c.time_limit, checked=True))
        return Report(rows)


def decide(table: dict, incumbent: str | None = "incumbent", policy: selection.Policy | None = None) -> dict:
    return selection.head_to_head(list(table), CASES, Fake(table), incumbent=incumbent, direction="maximize",
                                  policy=policy or selection.Policy())


class AcceptanceTests(unittest.TestCase):
    def test_public_gain_cannot_buy_an_ordinary_validation_loss(self):
        """References 100 (maximize): objectives [104, 98] on public and ordinary validation cannot displace
        [100, 100]; every other required case is a tie."""
        table = {"incumbent": {}, "challenger": {"public-1": 104.0, "v1": 98.0}}
        decision = decide(table)
        self.assertEqual(decision["outcome"], selection.KEEP, decision["why"])
        self.assertIsNone(decision["winner"])
        verdict = decision["rows"]["challenger"]
        self.assertFalse(verdict["accept"])
        self.assertIn("no reproducible gain", verdict["why"])
        self.assertLess(verdict["gain"]["V"], 0)  # the public 1.04 carries no weight; v1 0.98 is a loss
        challenger = decision["profiles"]["challenger"]
        self.assertAlmostEqual(challenger["V"], (0.98 + 1 + 1) / 3, places=6)
        self.assertEqual(challenger["A"], 1.0)
        # the old per-kind mean of the two differing cases would have preferred it: (1.04 + 0.98) / 2 > 1
        self.assertGreater((1.04 + 0.98) / 2, 1.0)

    def test_a_missing_measurement_cannot_win_on_a_smaller_denominator(self):
        """[99, missing] cannot beat [100, 90]: never measured (host slept through every retry) -> hold."""
        table = {"incumbent": {"v1": 100.0, "v2": 90.0}, "challenger": {"v1": 99.0, "v2": HOST_SLEPT}}
        fake = Fake(table)
        decision = selection.head_to_head(list(table), CASES, fake, incumbent="incumbent", direction="maximize",
                                          policy=selection.Policy())
        self.assertEqual(decision["outcome"], selection.HOLD)
        self.assertIn("incomplete measurement", decision["why"])
        self.assertIsNone(decision["winner"])
        retried = decision["measurement"]["retried"]
        self.assertTrue(retried and all("v2" in r["cases"] for r in retried))
        # the retry reran the affected case for EVERY contender, under the same limits
        reruns = [(n, cases) for n, cases, label in fake.calls if "retry" in label]
        self.assertEqual({n for n, _ in reruns}, {"challenger", "incumbent"})
        self.assertTrue(all(cases == ("v2",) for _, cases in reruns), reruns)

    def test_a_missing_output_on_a_required_case_blocks(self):
        """[99, missing] cannot beat [100, 90]: no output on a witnessed case is a measured failure -> blocked."""
        for status in (NO_OUTPUT, CRASH):
            table = {"incumbent": {"v1": 100.0, "v2": 90.0}, "challenger": {"v1": 99.0, "v2": status}}
            decision = decide(table)
            self.assertEqual(decision["outcome"], selection.KEEP, decision["why"])
            self.assertIn("blocked", decision["rows"]["challenger"]["why"])
            self.assertIn("v2", "; ".join(decision["blockers"]["challenger"]))

    def test_a_real_improvement_is_promoted_and_ranked(self):
        table = {"incumbent": {}, "small": {"v1": 101.0}, "large": {"v1": 103.0, "v2": 102.0, "a1": 104.0},
                 "lopsided": {"v1": 120.0, "a2": 94.0}}
        decision = decide(table)
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        self.assertEqual(decision["ranking"], ["large", "small"])  # by Q; "lopsided" drops 0.06 on a2
        self.assertIn("worst-case regression on a2", decision["rows"]["lopsided"]["why"])
        self.assertEqual(decision["settings"]["weights"], {"ordinary": 0.7, "adversarial": 0.3})

    def test_references_are_the_fixed_witnesses_and_missing_ones_hold_before_running(self):
        unreferenced = [Case(c.name, c.path, c.time_limit, c.kind) if c.name == "v3" else c for c in CASES]
        fake = Fake({"incumbent": {}, "challenger": {"v1": 110.0}})
        decision = selection.head_to_head(["incumbent", "challenger"], unreferenced, fake, incumbent="incumbent",
                                          direction="maximize", policy=selection.Policy())
        self.assertEqual(decision["outcome"], selection.HOLD)
        self.assertIn("insufficient independent cases: 2 ordinary", decision["why"])
        self.assertIn("v3 (missing reference)", decision["why"])
        self.assertEqual(fake.calls, [])  # nothing ran: the defective suite is held before results are opened
        decision = decide({"incumbent": {"v1": 50.0}, "challenger": {"v1": 60.0}})
        self.assertEqual(decision["plan"]["references"]["v1"], REF)  # never the incumbent's own objective
        self.assertAlmostEqual(decision["profiles"]["challenger"]["per_case"]["v1"]["score"], 0.6)

    def test_paired_measurement_alternates_and_repeats_a_difficult_case_per_group(self):
        table = {"incumbent": {}, "challenger": {"v1": 101.0}}
        fake = Fake(table)
        decision = selection.head_to_head(list(table), CASES, fake, incumbent="incumbent", direction="maximize",
                                          policy=selection.Policy(repeats=2))
        self.assertEqual(decision["measurement"]["order"],
                         [["incumbent", "challenger"], ["challenger", "incumbent"], ["incumbent", "challenger"]])
        repeated = {c.name for c in decision["plan"]["repeat"]}
        self.assertEqual(len(repeated & {"v1", "v2", "v3"}), 1)
        self.assertEqual(len(repeated & {"a1", "a2"}), 1)
        self.assertEqual(len(decision["runs"]["challenger"]), 3)  # the full round and two repeat rounds

    def test_noise_is_half_the_largest_repeat_range_and_weighted_70_30(self):
        cases = CASES
        plan = selection.plan(cases, selection.Policy())
        runs = [Report([RunResult(c.name, c.kind, OK, "", REF, REF, 1.0, 10) for c in cases]),
                Report([RunResult("v1", VALIDATION, OK, "", 90.0, 90.0, 1.0, 10),
                        RunResult("a1", ADV_VALIDATION, OK, "", 80.0, 80.0, 1.0, 10)])]
        prof = selection.profile(runs, cases, plan, "maximize", selection.Policy())
        self.assertEqual(prof["noise"], {"ordinary": 0.05, "adversarial": 0.1})
        steady = selection.profile(runs[:1], cases, plan, "maximize", selection.Policy())
        verdict = selection.judge(steady | {"blockers": []}, prof, selection.Policy())
        self.assertEqual(verdict["noise"], {"V": 0.05, "Q": round(0.7 * 0.05 + 0.3 * 0.1, 6)})

    def test_a_failing_incumbent_is_suspended_and_the_no_incumbent_rule_applies(self):
        table = {"incumbent": {"v2": CRASH}, "weaker": {"v1": 97.0}, "broken": {"a1": CRASH}}
        decision = decide(table)
        self.assertEqual(decision["suspend"], "incumbent")
        self.assertEqual(decision["incumbent_failures"], ["v2"])
        self.assertEqual(decision["outcome"], selection.FIRST)  # sent to C5 without claiming an improvement
        self.assertEqual(decision["winner"], "weaker")
        self.assertIn("no improvement claimed", decision["rows"]["weaker"]["why"])
        self.assertFalse(decision["rows"]["broken"]["accept"])
        # decision 3: nothing qualifies -> never unresolved: the best AVAILABLE solver is the fallback, ranked by
        # (1) every public case, (2) fewest blocking failures, (3) Q; the suspended incumbent takes part
        nobody = decide({"incumbent": {"v2": CRASH}, "broken": {"a1": CRASH}})
        self.assertEqual(nobody["outcome"], selection.FALLBACK)
        self.assertEqual(nobody["suspend"], "incumbent")
        self.assertEqual([r["name"] for r in nobody["fallback"]], ["broken", "incumbent"])  # Q 0.85 vs 0.7667
        self.assertEqual(nobody["winner"], "broken")
        self.assertEqual(nobody["fallback"][0]["tier"], "fallback")  # it passes the public case
        self.assertTrue(any("blocking feasibility failure" in u for u in nobody["fallback"][0]["unresolved"]))

    def test_fallback_ranking_follows_the_three_criteria_in_order(self):
        # (1) a public failure ranks below any public pass, however good its score; (2) then fewer blocking
        # failures beat a better Q; (3) Q decides among equals
        table = {"fails-public": {"public-1": CRASH, "v1": 120.0},
                 "two-blocking": {"regression-1": CRASH, "tiny-1": CRASH, "v1": 120.0},
                 "one-blocking-low": {"regression-1": CRASH, "v1": 50.0},
                 "one-blocking-high": {"regression-1": CRASH, "v1": 90.0}}
        decision = decide(table, incumbent=None)
        self.assertEqual(decision["outcome"], selection.FALLBACK)
        self.assertEqual([r["name"] for r in decision["fallback"]],
                         ["one-blocking-high", "one-blocking-low", "two-blocking", "fails-public"])
        self.assertEqual(decision["fallback"][-1]["tier"], "last-resort")
        self.assertEqual(decision["fallback"][-1]["public_failed"], ["public-1"])

    def test_a_checker_error_is_a_defective_test_never_a_solver_failure(self):
        table = {"incumbent": {}, "challenger": {"v1": 120.0, "v2": CHECKER_ERROR}}
        fake = Fake(table)
        decision = selection.head_to_head(list(table), CASES, fake, incumbent="incumbent", direction="maximize",
                                          policy=selection.Policy())
        self.assertEqual(decision["outcome"], selection.HOLD)  # retried for both, still unjudged: hold
        self.assertIn("defective test", decision["why"])
        self.assertEqual(decision["blockers"]["challenger"], [])  # never counted as the solver's failure
        self.assertTrue(any("retry" in label and name == "incumbent" for name, _, label in fake.calls))

    def test_adversarial_validation_weighs_30_percent_and_unknown_kinds_nothing(self):
        policy = selection.Policy()
        adversarial = witnessed("a9", ADV_VALIDATION)
        self.assertEqual((selection.case_class(adversarial), policy.weight(adversarial)), ("adversarial", 0.3))
        odd = Case("odd-1", "", 10, "mystery", expected={"feasible": True, "witness_objective": REF})
        self.assertEqual(policy.weight(odd), 0.0)  # never a fallback weight of 1
        with self.assertLogs("fora.selection", level="WARNING") as logged:
            plan = selection.plan([*CASES, odd], policy)
        self.assertEqual(plan["unknown_kinds"], {"odd-1": "mystery"})
        self.assertNotIn("odd-1", plan["scored"])
        self.assertIn("odd-1", logged.output[0])

    def test_no_incumbent_ranks_against_the_references(self):
        decision = decide({"x": {"v1": 101.0}, "y": {"v1": 105.0}}, incumbent=None)
        self.assertEqual((decision["outcome"], decision["ranking"]), (selection.FIRST, ["y", "x"]))


class Timed(Scripted):
    """Scripted (tests.test_select_evidence: a list of values is consumed one per attempt, so [first, repeat]) with
    per-contender seconds overrides."""

    def __init__(self, table: dict, seconds: dict | None = None):
        super().__init__(table)
        self.seconds = seconds or {}

    def __call__(self, name, cases, label, seed):
        report = super().__call__(name, cases, label, seed)
        mine = self.seconds.get(name) or {}
        return Report([replace(r, seconds=mine.get(r.case, r.seconds)) for r in report.results])


def decide_on(table: dict, cases: list[Case], *, policy: selection.Policy | None = None,
              incumbent: str | None = "incumbent", seconds: dict | None = None) -> dict:
    return selection.head_to_head(list(table), cases, Timed(table, seconds), incumbent=incumbent, direction="maximize",
                                  policy=policy or selection.Policy())


def scored(name: str, kind: str = VALIDATION, **expected) -> Case:
    return Case(name, "", 10, kind, expected={"feasible": True, "witness_objective": REF} | expected)


# Plan task 8: five ordinary and three adversarial cases in construction families (template k<i>); the preselected
# difficult repeat of each group is declared (val-k0-2, hard-k0-6), so the only ordinary repeat is in family k0.
FAMILIES = [Case("public-1", "", 10, PUBLIC), scored("val-k0-1"), scored("val-k0-2", difficulty=9),
            scored("val-k1-3"), scored("val-k2-4"), scored("val-k3-5"), scored("hard-k0-6", ADV_VALIDATION, difficulty=9),
            scored("hard-k1-7", ADV_VALIDATION), scored("hard-k2-8", ADV_VALIDATION)]


class PromotionScoreTests(unittest.TestCase):
    """Plan task 8: only A5's ordinary and adversarial validation carry quality weight (Q = 0.70 V + 0.30 A); noise is
    half the largest within-case repeat range of either solver per group, never zero by default; replacement needs
    both gains above max(0.0002, noise), no scored drop above 0.05 and a 5% runtime margin on each timed run."""

    def test_no_weight_zero_kind_can_buy_a_promotion(self):
        kinds = {PUBLIC: "public-1", TINY: "tiny-1", TRAIN: "train-1", REGRESSION: "regression-1"}
        for kind, name in kinds.items():
            with self.subTest(kind=kind):
                decision = decide({"incumbent": {}, "challenger": {name: 150.0}})
                self.assertEqual(decision["outcome"], selection.KEEP, decision["why"])
                self.assertEqual(decision["profiles"]["challenger"]["Q"], decision["profiles"]["incumbent"]["Q"])
        policy = selection.Policy()
        for kind in (PUBLIC, TINY, TRAIN, REGRESSION, STRESS, "probe", "final"):
            self.assertEqual(policy.weight(Case("x", "", 10, kind)), 0.0, kind)
        self.assertEqual((policy.weight(scored("v")), policy.weight(scored("a", ADV_VALIDATION))), (0.7, 0.3))

    def test_the_defaults_are_the_amendment_pilot_settings(self):
        policy = selection.Policy.from_settings(config.load())
        self.assertEqual((policy.min_ordinary, policy.min_adversarial, policy.min_gain, policy.worst_drop,
                          policy.min_margin, policy.weights), (3, 2, 2e-4, 0.05, 0.05, {"ordinary": 0.7,
                                                                                       "adversarial": 0.3}))
        self.assertGreaterEqual(policy.repeats, 1)
        self.assertGreaterEqual(policy.retries, 1)

    def test_scores_average_repeats_within_cases_then_cases_within_groups(self):
        table = {"incumbent": {}, "challenger": {"val-k0-2": [104.0, 100.0], "hard-k0-6": [100.0, 110.0]}}
        decision = decide_on(table, FAMILIES)
        mine = decision["profiles"]["challenger"]
        self.assertAlmostEqual(mine["V"], (1.0 + 1.02 + 1.0 + 1.0 + 1.0) / 5, places=6)
        self.assertAlmostEqual(mine["A"], (1.05 + 1.0 + 1.0) / 3, places=6)
        self.assertAlmostEqual(mine["Q"], 0.7 * mine["V"] + 0.3 * mine["A"], places=6)
        self.assertEqual(mine["noise"], {"ordinary": 0.02, "adversarial": 0.05})
        self.assertEqual(mine["repeated"], {"ordinary": 1, "adversarial": 1})
        verdict = decision["rows"]["challenger"]
        self.assertEqual(verdict["noise"], {"V": 0.02, "Q": round(0.7 * 0.02 + 0.3 * 0.05, 6)})
        self.assertEqual(verdict["required"], {"V": 0.02, "Q": round(0.7 * 0.02 + 0.3 * 0.05, 6)})

    def test_without_a_measured_repeat_the_noise_is_unknown_and_the_decision_holds(self):
        """Never zero uncertainty: a comparison whose repeats did not run has no noise estimate (insufficient
        evidence), whatever the gain."""
        table = {"incumbent": {}, "challenger": {name: 110.0 for name in ("v1", "v2", "v3", "a1", "a2")}}
        decision = selection.head_to_head(list(table), CASES, Fake(table), incumbent="incumbent", direction="maximize",
                                          policy=selection.Policy(), rounds=0)
        self.assertEqual(decision["outcome"], selection.HOLD, decision["why"])
        self.assertIn("insufficient evidence", decision["why"])
        self.assertIn("no repeated ordinary or adversarial validation case", decision["why"])
        self.assertEqual(decision["report"]["decision"]["evidence"], "insufficient")
        self.assertFalse(decision["report"]["challengers"]["challenger"]["accepted"])
        first = selection.head_to_head(["challenger"], CASES, Fake(table), incumbent=None, direction="maximize",
                                       policy=selection.Policy(), rounds=0)
        self.assertEqual(first["outcome"], selection.HOLD, first["why"])  # a first release too

    def test_removing_the_only_repeat_reports_insufficient_evidence(self):
        """The largest contributing family holds the only ordinary repeat: the reduced suite keeps its minimum counts
        and references but has no repeat to measure noise, so it reports insufficient evidence, never a gain."""
        table = {"incumbent": {}, "challenger": {"val-k0-1": 103.0, "val-k0-2": [103.0, 103.0], "val-k1-3": 102.0,
                                                 "val-k2-4": 102.0, "val-k3-5": 102.0, "hard-k0-6": [102.0, 102.0],
                                                 "hard-k1-7": 102.0, "hard-k2-8": 102.0}}
        decision = decide_on(table, FAMILIES)
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        mine = decision["report"]["challengers"]["challenger"]
        self.assertEqual(mine["largest_family"]["family"], "ordinary/template k0")
        without = mine["without_largest_family"]
        self.assertEqual(without["cases"], {"ordinary": 3, "adversarial": 3})  # the minimum counts still hold
        self.assertFalse(without["accept"], without)
        self.assertEqual((without["evidence"], without["outcome"]), ("insufficient", selection.HOLD))
        self.assertIn("no repeated ordinary validation case", without["why"])
        self.assertTrue(mine["depends_on_largest_family"])

    def test_an_ordinary_gain_is_required_for_a_replacement(self):
        """Without ordinary validation evidence on either side (a protocol allowing zero ordinary cases), a combined
        gain alone never replaces an eligible incumbent."""
        cases = [Case("public-1", "", 10, PUBLIC), scored("a1", ADV_VALIDATION), scored("a2", ADV_VALIDATION)]
        table = {"incumbent": {}, "challenger": {"a1": 110.0, "a2": 110.0}}
        decision = decide_on(table, cases, policy=selection.Policy(min_ordinary=0))
        self.assertEqual(decision["outcome"], selection.KEEP, decision["why"])
        self.assertIn("no ordinary validation evidence", decision["rows"]["challenger"]["why"])
        first = decide_on(table, cases, policy=selection.Policy(min_ordinary=0), incumbent=None)
        self.assertEqual(first["outcome"], selection.FIRST, first["why"])  # a first release reports absolute results

    def test_each_replacement_threshold_is_enforced(self):
        base = {"val-k0-1": 101.0, "val-k0-2": [101.0, 101.0], "val-k1-3": 101.0, "val-k2-4": 101.0,
                "val-k3-5": 101.0, "hard-k0-6": [101.0, 101.0], "hard-k1-7": 101.0, "hard-k2-8": 101.0}
        self.assertEqual(decide_on({"incumbent": {}, "challenger": base}, FAMILIES)["outcome"], selection.PROMOTE)
        # a drop above 0.05 on one scored case
        dropped = decide_on({"incumbent": {}, "challenger": base | {"hard-k2-8": 94.0}}, FAMILIES)
        self.assertEqual(dropped["outcome"], selection.KEEP)
        self.assertIn("worst-case regression", dropped["rows"]["challenger"]["why"])
        # an ordinary gain within the ordinary noise (repeat range 0.04 -> noise 0.02)
        noisy = decide_on({"incumbent": {}, "challenger": base | {"val-k0-2": [99.0, 103.0]}}, FAMILIES)
        self.assertEqual(noisy["outcome"], selection.KEEP)
        self.assertIn("ordinary gain", noisy["rows"]["challenger"]["why"])
        # a gain no larger than 0.0002
        tiny = {k: ([100.01, 100.01] if isinstance(v, list) else 100.01) for k, v in base.items()}
        self.assertEqual(decide_on({"incumbent": {}, "challenger": tiny}, FAMILIES)["outcome"], selection.KEEP)
        # less than 5% of a time limit left on one timed run
        slow = decide_on({"incumbent": {}, "challenger": base}, FAMILIES, seconds={"challenger": {"val-k3-5": 9.6}})
        self.assertEqual(slow["outcome"], selection.KEEP)
        self.assertIn("runtime margin", slow["rows"]["challenger"]["why"])

    def test_a_measured_failure_is_kept_when_infrastructure_holds_the_decision(self):
        table = {"incumbent": {}, "challenger": {"val-k1-3": CRASH, "val-k2-4": HOST_SLEPT}}
        decision = decide_on(table, FAMILIES)
        self.assertEqual(decision["outcome"], selection.HOLD, decision["why"])
        self.assertIn("incomplete measurement", decision["why"])
        self.assertTrue(any("val-k1-3" in b for b in decision["blockers"]["challenger"]), decision["blockers"])
        self.assertIn("solver", {a["cause"] for a in decision["measurement"]["attempts"]
                                 if a["contender"] == "challenger" and a["case"] == "val-k1-3"})
        self.assertFalse(decision["report"]["challengers"]["challenger"]["accepted"])

    def test_results_are_shown_by_scale_and_construction_family(self):
        cases = [Case("public-1", "", 10, PUBLIC), scored("val-k0-1", size_level=0.0), scored("val-k0-2", size_level=0.45),
                 scored("val-k1-3", size_level=1.0, difficulty=9), scored("val-k2-4", scale="near-failure"),
                 scored("hard-k0-6", ADV_VALIDATION, size_level=1.5, difficulty=9), scored("hard-k1-7", ADV_VALIDATION)]
        table = {"incumbent": {}, "challenger": {"val-k0-1": 102.0, "val-k1-3": [104.0, 104.0],
                                                 "hard-k0-6": [101.0, 101.0]}}
        report = decide_on(table, cases)["report"]
        self.assertEqual(report["scales"], {"ordinary/small": 1, "ordinary/medium": 1, "ordinary/large": 1,
                                            "ordinary/near-failure": 1, "adversarial/extreme": 1,
                                            "adversarial/unlabelled": 1})
        mine = report["by_scale"]["challenger"]
        self.assertEqual(mine["ordinary/small"], {"cases": 1, "mean": 1.02})
        self.assertEqual(mine["ordinary/large"], {"cases": 1, "mean": 1.04})
        self.assertEqual(mine["adversarial/extreme"], {"cases": 1, "mean": 1.01})
        self.assertEqual(report["by_scale"]["incumbent"]["ordinary/large"], {"cases": 1, "mean": 1.0})
        families = report["by_family"]["challenger"]
        self.assertEqual(families["ordinary/template k0"], {"cases": 2, "mean": 1.01})
        self.assertEqual(families["adversarial/template k1"], {"cases": 1, "mean": 1.0})


class OneEvaluatorFlowTests(SelectFlowBase):
    """The improve phase's comparison and the release contest both go through selection.head_to_head, and every
    decision is recorded in state.json "decisions" with its pilot settings."""

    def test_suites_frozen_compared_retired_and_c5_bound_to_the_one_winner(self):
        """The merged path end to end: A5's suites drawn and frozen before search (3 ordinary, 2 adversarial),
        the comparison under the one rule, the suites retired by its decision, C5's final suite bound to the
        single winner; the next comparison draws fresh suites."""
        h = self.h
        h.evolved = [self.cand("H1")]
        h.outcome = lambda tag, c: (OK, 12.0) if tag == "H1" else (OK, 10.0)
        with mock.patch.object(selection, "head_to_head", wraps=selection.head_to_head) as rule:
            state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["origin"], "A3")
        # one final comparison against the anchor B; it is the published version, so no separate contest
        self.assertEqual([call.kwargs.get("incumbent") for call in rule.call_args_list], ["B"])
        decision = [d for d in state["decisions"] if d["kind"] == "promotion"][-1]
        self.assertEqual(decision["outcome"], "promote")
        self.assertEqual(sorted(i.split("-")[0] for i in decision["suite_ids"]), ["adv", "val"])
        self.assertTrue(all(len(h_) == 64 for h_ in decision["contenders"]))
        self.assertEqual(decision["settings"]["weights"], {"ordinary": 0.7, "adversarial": 0.3})
        kinds = [c["kind"] for c in decision["cases"]]
        self.assertEqual((kinds.count(VALIDATION), kinds.count(ADV_VALIDATION)), (3, 2))
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertEqual(comparison["plan"]["counts"], {"ordinary": 3, "adversarial": 2})
        store = suites.Store.of(h.ctx.settings, "toyknap")
        for sid in decision["suite_ids"]:  # one comparison per suite
            self.assertEqual(store.suite(sid)["status"], "retired")
        winner = registry.sha256(h.released_source())
        finals = [s for s in store.suites(kind=suites.FINAL) if s.get("bound")]
        self.assertEqual(finals[-1]["bound"]["candidate"], winner)  # C5 verified the single frozen winner
        self.assertEqual(finals[-1]["status"], "retired")
        with self.assertRaises(suites.Bound):  # and never ranks another candidate on that opened suite
            store.bind(finals[-1]["id"], "0" * 64)
        # the next comparison draws fresh suites
        h.evolved = [self.cand("H2")]
        h.outcome = lambda tag, c: (OK, 13.0) if tag == "H2" else ((OK, 12.0) if tag == "H1" else (OK, 10.0))
        state = coordinator.improve_phase(h.problem, h.ctx)
        later = [d for d in state["decisions"] if d["kind"] == "promotion"][-1]
        self.assertFalse(set(later["suite_ids"]) & set(decision["suite_ids"]))

    def test_scored_cases_never_reach_the_authors_and_retire_with_the_decision(self):
        """Plan task 8: A3's search gets development cases only, the failure history fed to A2's prompts names no
        scored case, and every scored suite the decision opened is retired by it."""
        h = self.h
        h.evolved = [self.cand("H1")]
        h.outcome = lambda tag, c: (OK, 12.0) if tag == "H1" else (OK, 10.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        decision = [d for d in state["decisions"] if d["kind"] == "promotion"][-1]
        scored = {c["name"] for c in decision["cases"] if c["group"]}
        self.assertEqual(len(scored), 5)
        given = {name for step in h.order if step[0] == "evolve" for name in step[3]}
        self.assertTrue(given)
        self.assertFalse(given & scored, given & scored)
        history = h.ctx.run_dir / "failure-history.json"
        if history.is_file():
            text = history.read_text()
            self.assertFalse([n for n in scored if n in text])
        store = suites.Store.of(h.ctx.settings, "toyknap")
        self.assertEqual({store.suite(sid)["status"] for sid in decision["suite_ids"]}, {"retired"})

    def test_no_decision_passes_with_fewer_than_three_ordinary_and_two_adversarial_cases(self):
        h = Harness(self)
        h.suite_names[VALIDATION] = ["validation-0", "validation-1"]  # every A5 draw falls short of the minimum
        base = coordinator.baseline_phase(h.problem, h.ctx)["incumbent"]["id"]
        h.evolved = [Candidate(solver=tagged("H1"), origin="A3", method="m1", parent=base)]
        h.outcome = lambda tag, c: (OK, 20.0) if tag == "H1" else (OK, 10.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["id"], base)  # a large gain cannot pass on thin evidence
        self.assertTrue(any(not row.get("sufficient", True) for row in state["suites"]["log"]
                            if row.get("kind") == VALIDATION))  # the store marked the suite short
        decision = [d for d in state["decisions"] if d["kind"] == "promotion"][-1]
        self.assertEqual(decision["outcome"], "hold")
        self.assertIn("insufficient independent cases: 2 ordinary", decision["why"])
        self.assertEqual(decision["suite_ids"], [])  # nobody ran them: they are not used up

    def test_a_new_run_contests_the_published_version_under_the_same_rule(self):
        h = self.h
        from tests.support import make_ctx

        ctx2 = make_ctx(None, tmp=h.tmp / "runs" / "toyknap" / "r2")
        ctx2.settings.root = h.tmp
        ctx2.memory = mock.MagicMock()
        h.outcome = lambda tag, c: (OK, 12.0) if tag.startswith("m1b") and tag != "m1b1" else (OK, 10.0)
        with mock.patch.object(selection, "head_to_head", wraps=selection.head_to_head) as rule:
            state2 = coordinator.baseline_phase(h.problem, ctx2)
        self.assertEqual([call.kwargs.get("incumbent") for call in rule.call_args_list], ["published"])
        contest = state2["decisions"][-1]
        self.assertEqual((contest["kind"], contest["outcome"]), ("release", "promote"))
        # fresh frozen suites of this run, never the opened C5 final suite (which verifies the new version alone)
        kinds = [c["kind"] for c in contest["cases"]]
        self.assertEqual((kinds.count(VALIDATION), kinds.count(ADV_VALIDATION)), (3, 2))
        self.assertFalse([c["name"] for c in contest["cases"] if c["name"].startswith("final")])
        store = suites.Store.of(ctx2.settings, "toyknap")
        self.assertEqual(len(contest["suite_ids"]), 2)
        for sid in contest["suite_ids"]:  # this run's own suites, retired with the contest's decision
            self.assertEqual((store.suite(sid)["run"].split("/")[-1], store.suite(sid)["status"]), ("r2", "retired"))
        self.assertEqual(state2["status"], "released")
        self.assertNotIn(tagged("m1b1").splitlines()[0], h.released_source())


    def contest_with_history(self, docker_ok):
        """Amendment section 1 in the release contest: every eligible historical version joins it (suspended ones
        never); a winning one goes through C5 on its exact bytes (natively and in Docker, faked) like any winner."""
        h = self.h
        from fora import engine
        from tests.support import make_ctx

        key = registry.key_of(h.problem, h.ctx.settings)
        older, broken = engine.compose(tagged("hist-old")), engine.compose(tagged("hist-bad"))
        kept = h.tmp / "old-reviews" / "C2-1.json"  # a kept review binding: who wrote the old bytes (issue 01)
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps({"checkpoint": "C2", "decision": "PASS", "subject": "old"}))
        kept.with_name("C2-1.binding.json").write_text(json.dumps({"checkpoint": "C2", "subject": "old",
                                                                   "author_models_used": ["gpt-6.3-astra"]}))
        for text in (older, broken):
            registry.save_record(h.ctx.settings, key, text.encode(), info={"origin": "A2", "candidate": "old"},
                                 reviews=[kept])
            registry.add_eligible(h.ctx.settings, key, registry.sha256(text), why="an earlier verified version")
        registry.suspend(h.ctx.settings, key, registry.sha256(broken), why="confirmed infeasible answer")
        published = registry.view(h.ctx.settings, key)["incumbent"]
        ctx2 = make_ctx(None, tmp=h.tmp / "runs" / "toyknap" / "r2", overrides={"run": {"docker": True}})
        ctx2.settings.root = h.tmp
        ctx2.memory = mock.MagicMock()
        h.docker_ready, h.docker_ok, h.docker_stress_ok = True, docker_ok, docker_ok
        values = {"hist-old": 14.0, "hist-bad": 20.0}
        h.outcome = lambda tag, c: (OK, values.get(tag, 12.0 if tag.startswith("m1b") and tag != "m1b1" else 10.0))
        state2 = coordinator.baseline_phase(h.problem, ctx2)
        contest = [d for d in state2["decisions"] if d["kind"] == "release"][-1]
        self.assertEqual(contest["historical"], [registry.sha256(older)])  # the suspended one never takes part
        self.assertEqual(contest["winner"], registry.sha256(older))
        self.assertFalse(state2["release"]["published"])  # the new version was kept out
        c5 = json.loads((ctx2.run_dir / "historical" / registry.sha256(older)[:12] / "state.json").read_text())
        return h, state2, c5, registry.view(h.ctx.settings, key), published, registry.sha256(older)

    def test_an_older_eligible_version_wins_the_release_contest_passes_c5_and_is_republished(self):
        h, state2, c5, view, published, older = self.contest_with_history(lambda tag: True)
        record = c5["releases"][-1]
        self.assertEqual((record["passed"], record["docker"]["status"]), (True, "pass"))
        self.assertTrue(c5["datasets"]["stress_c5"][-1]["suite"])  # a fresh final suite, bound to these bytes
        self.assertEqual(view["incumbent"], older)  # re-published after C5
        self.assertIn(published, view["eligible"])
        self.assertTrue(any(e["event"] == "historical version re-published" for e in state2["history"]))

    def test_a_historical_contest_winner_failing_c5_keeps_the_published_version(self):
        h, state2, c5, view, published, older = self.contest_with_history(lambda tag: tag != "hist-old")
        self.assertEqual((c5["releases"][-1]["passed"], c5["releases"][-1]["outcome"]), (False, "block"))
        self.assertEqual(view["incumbent"], published)  # the eligible incumbent stays; no runner-up is ranked
        self.assertIsNone(view["fallback"])
        self.assertTrue(any(e["event"] == "historical version not re-published" for e in state2["history"]))

if __name__ == "__main__":
    unittest.main()
