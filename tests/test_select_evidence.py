"""Evidence rules of the comparison (issue register 05, 06 and 16; fora/selection.py), offline.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_select_evidence.py' -v

05: a retry can never erase a measured crash (an append-only record of every attempt; matched attempts for quality,
    every valid observation for failure checks; infrastructure failures apart from solver failures).
06: a confirmed feasibility failure of the incumbent is processed even when the decision holds.
16: every comparison reports per-group scores, the largest contributing case family, repeat variability and the
    result with that family removed.
Plan task 5: the fallback ranking compares the pool on matched evidence (a missing measurement never wins by averaging
    fewer cases; no solver benefits from dropping its worst observation; quality only on complete, sufficiently
    populated scored sets; a deterministic tie break), and a suspended reference needs the same completeness.
"""

import itertools
import unittest
from dataclasses import replace

from fora import coordinator, fallback, selection
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, HOST_SLEPT, INFEASIBLE, OK, PUBLIC, REGRESSION, TINY,
                        TRAIN, VALIDATION, Case, Report, RunResult)
from tests.test_select_flow import SelectFlowBase

REF = 100.0  # every scored case's checker-verified witness objective (maximization)


def witnessed(name: str, kind: str = VALIDATION, **extra) -> Case:
    return Case(name, "", 10, kind, expected={"feasible": True, "witness_objective": REF, **extra})


CASES = [Case("public-1", "", 10, PUBLIC), witnessed("v1"), witnessed("v2"), witnessed("v3"),
         witnessed("a1", ADV_VALIDATION), witnessed("a2", ADV_VALIDATION),
         Case("tiny-1", "", 10, TINY, expected={"feasible": True, "objective": REF}),
         Case("train-1", "", 10, TRAIN), Case("regression-1", "", 10, REGRESSION, expected={"feasible": True})]


class Scripted:
    """run(name, cases, label, seed): per contender and case a value, or a list of values consumed one per attempt
    (the last one repeats). A value is an objective, a failure status (crash, infeasible ...), HOST_SLEPT (the host
    slept through the run: not measured) or CHECKER_ERROR (the published checker could not judge it)."""

    def __init__(self, table: dict[str, dict[str, object]]):
        self.table = table
        self.seen: dict[tuple[str, str], int] = {}
        self.calls: list[tuple[str, tuple[str, ...], str]] = []

    def value(self, name: str, case: str):
        entry = self.table[name].get(case, REF)
        if not isinstance(entry, list):
            return entry
        k = self.seen.get((name, case), 0)
        self.seen[(name, case)] = k + 1
        return entry[min(k, len(entry) - 1)]

    def __call__(self, name, cases, label, seed):
        self.calls.append((name, tuple(c.name for c in cases), label))
        rows = []
        for c in cases:
            value = self.value(name, c.name)
            status = value if isinstance(value, str) else OK
            rows.append(RunResult(case=c.name, kind=c.kind, status=status, message=status,
                                  objective=None if isinstance(value, str) else float(value), claimed=None,
                                  seconds=1.0, limit=c.time_limit, checked=status != CHECKER_ERROR))
        return Report(rows)


def compare(table: dict, *, cases=None, incumbent: str | None = "incumbent", policy=None, sealed=frozenset()) -> dict:
    return selection.head_to_head(list(table), cases or CASES, Scripted(table), incumbent=incumbent,
                                  direction="maximize", policy=policy or selection.Policy(), sealed=set(sealed))


class RetryKeepsMeasuredFailures(unittest.TestCase):
    """Issue 05. Before: the retry loop replaced the earlier rows, so a crash measured in the first attempt vanished
    when the retry (asked for because ANOTHER contender's row was missing) passed, and the challenger was promoted."""

    def test_the_original_crash_still_blocks_promotion_after_a_successful_retry(self):
        # the challenger crashes on the public case while the incumbent's measurement of it is missing; on the retry
        # (every contender reruns the case) both pass. The challenger is clearly better on validation.
        table = {"incumbent": {"public-1": [HOST_SLEPT, REF]},
                 "challenger": {"public-1": [CRASH, REF], "v1": 110.0, "v2": 110.0, "v3": 110.0, "a1": 110.0}}
        decision = compare(table)
        self.assertNotEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        self.assertIsNone(decision["winner"])
        blockers = "; ".join(decision["blockers"]["challenger"])
        self.assertIn("failed public cases ['public-1']", blockers)
        self.assertIn("inconsistent across repeated runs", blockers)
        # the append-only record keeps both attempts of the challenger, the crash as a SOLVER failure
        rows = [a for a in decision["measurement"]["attempts"] if a["contender"] == "challenger" and a["case"] == "public-1"]
        self.assertEqual([(a["attempt"], a["status"], a["cause"]) for a in rows],
                         [(0, CRASH, selection.SOLVER_FAILURE), (1, OK, selection.OK_ATTEMPT)])
        self.assertEqual([(a["contender"], a["case"], a["status"]) for a in decision["measurement"]["superseded"]],
                         [("challenger", "public-1", CRASH)])
        # the incumbent's missing row was infrastructure, never its failure
        inc = [a for a in decision["measurement"]["attempts"] if a["contender"] == "incumbent" and a["case"] == "public-1"]
        self.assertEqual(inc[0]["cause"], selection.INFRASTRUCTURE)
        self.assertEqual(inc[0]["detail"], "host sleep")
        self.assertEqual(decision["measurement"]["infrastructure"], {"host sleep": 1})
        self.assertIsNone(decision["suspend"])
        self.assertEqual(decision["profiles"]["challenger"]["failures"], 1)

    def test_a_crash_on_a_scored_case_is_not_averaged_away_by_the_retry(self):
        table = {"incumbent": {"v1": [HOST_SLEPT, REF]},
                 "challenger": {"v1": ["infeasible", 120.0], "v2": 120.0, "v3": 120.0, "a1": 120.0, "a2": 120.0}}
        decision = compare(table)
        self.assertEqual(decision["outcome"], selection.KEEP, decision["why"])
        self.assertIn("v1", "; ".join(decision["blockers"]["challenger"]))

    def test_quality_uses_the_matched_attempt_of_every_contender(self):
        # the challenger's first v2 answer (90) has no matching incumbent measurement; the retry measured both at 100
        table = {"incumbent": {"v2": [HOST_SLEPT, REF]}, "challenger": {"v2": [90.0, REF]}}
        decision = compare(table)
        self.assertEqual(decision["profiles"]["challenger"]["per_case"]["v2"]["scores"], [1.0])
        self.assertEqual(decision["profiles"]["incumbent"]["per_case"]["v2"]["scores"], [1.0])
        self.assertEqual(decision["outcome"], selection.KEEP)  # a tie; no blocker: 90 was a feasible answer
        self.assertEqual(decision["blockers"]["challenger"], [])

    def test_host_sleep_alone_triggers_a_retry_without_penalizing_the_solver(self):
        table = {"incumbent": {}, "challenger": {"public-1": [HOST_SLEPT, REF], "v1": 110.0, "v2": 110.0,
                                                 "v3": 110.0, "a1": 110.0}}
        decision = compare(table)
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        self.assertEqual(decision["winner"], "challenger")
        self.assertEqual(decision["blockers"]["challenger"], [])
        self.assertEqual(decision["profiles"]["challenger"]["failures"], 0)
        self.assertEqual(decision["profiles"]["challenger"]["infrastructure"], 1)

    def test_host_sleep_through_every_retry_holds_and_blocks_no_one(self):
        table = {"incumbent": {"public-1": HOST_SLEPT}, "challenger": {"v1": HOST_SLEPT, "v2": 110.0}}
        decision = compare(table)
        self.assertEqual(decision["outcome"], selection.HOLD)
        self.assertIn("incomplete measurement", decision["why"])
        self.assertEqual(decision["blockers"]["challenger"], [])
        self.assertIsNone(decision["suspend"])  # the incumbent's unmeasured public case is no failure
        self.assertEqual(decision["incumbent_failures"], [])
        self.assertEqual(decision["measurement"]["infrastructure"], {"host sleep": 4})  # 2 rows x (attempt + retry)

    def test_an_unavailable_runner_is_infrastructure(self):
        calls = []

        def run(name, cases, label, seed):
            calls.append((name, label))
            if name == "challenger" and label == "compare":
                raise OSError("no worker slot")
            return Scripted({name: {}})(name, cases, label, seed)

        decision = selection.head_to_head(["incumbent", "challenger"], CASES, run, incumbent="incumbent",
                                          direction="maximize", policy=selection.Policy())
        self.assertEqual(decision["blockers"]["challenger"], [])
        self.assertEqual(decision["measurement"]["infrastructure"], {"runner unavailable": len(CASES)})
        self.assertEqual(decision["outcome"], selection.KEEP)  # the retry measured everything: a tie


class IncompleteEvidenceStillSuspends(unittest.TestCase):
    """Issue 06. Before: decide() returned HOLD before setting the suspension flag, so an incumbent with a confirmed
    feasibility failure stayed eligible whenever another contender lacked a measurement."""

    def test_a_held_comparison_still_suspends_an_incumbent_that_crashed_on_a_public_case(self):
        table = {"incumbent": {"public-1": CRASH}, "challenger": {"v1": HOST_SLEPT}}
        decision = compare(table)
        self.assertEqual(decision["outcome"], selection.HOLD)
        self.assertIn("incomplete measurement", decision["why"])
        self.assertEqual(decision["suspend"], "incumbent")
        self.assertEqual(decision["incumbent_failures"], ["public-1"])
        self.assertIn("suspended", decision["why"])

    def test_a_checker_error_or_a_missing_measurement_alone_never_suspends(self):
        for value in (CHECKER_ERROR, HOST_SLEPT):
            table = {"incumbent": {"public-1": value, "regression-1": value}, "challenger": {"v1": HOST_SLEPT}}
            decision = compare(table)
            self.assertEqual(decision["outcome"], selection.HOLD, value)
            self.assertIsNone(decision["suspend"], value)
            self.assertEqual(decision["incumbent_failures"], [], value)

    def test_a_crash_the_retry_did_not_repeat_still_suspends_the_incumbent(self):
        table = {"incumbent": {"public-1": [CRASH, REF]}, "challenger": {"public-1": [HOST_SLEPT, REF]}}
        decision = compare(table)
        self.assertEqual(decision["suspend"], "incumbent")
        self.assertEqual(decision["incumbent_failures"], ["public-1"])


# Scored cases named as the generators name them: the k<i> of a name is the [data] knob template it was drawn from.
FAMILY_CASES = [Case("public-1", "", 10, PUBLIC),
                witnessed("val-k0-11"), witnessed("val-k0-12"), witnessed("val-k1-13", difficulty=5.0),
                witnessed("hard-k0-21", ADV_VALIDATION, difficulty=5.0), witnessed("hard-k1-22", ADV_VALIDATION),
                Case("regression-1", "", 10, REGRESSION, expected={"feasible": True})]


class GeneralizationReport(unittest.TestCase):
    """Issue 16: every comparison reports per-group scores, the largest contributing case family, repeat
    variability and the result with that family removed (a report: the decision rule itself is unchanged)."""

    def test_a_gain_carried_by_one_family_is_reported_and_does_not_survive_its_removal(self):
        # the challenger gains 3% on the two cases of ordinary template k0 only; everything else ties
        table = {"incumbent": {}, "challenger": {"val-k0-11": 103.0, "val-k0-12": 103.0}}
        decision = compare(table, cases=FAMILY_CASES)
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])  # the rule is unchanged
        report = decision["report"]
        self.assertEqual(report["baseline"], "incumbent")
        self.assertEqual(report["families"], {"ordinary/template k0": 2, "ordinary/template k1": 1,
                                              "adversarial/template k0": 1, "adversarial/template k1": 1})
        groups = report["groups"]
        self.assertAlmostEqual(groups["challenger"]["V"], (1.03 + 1.03 + 1.0) / 3, places=6)
        self.assertEqual((groups["challenger"]["A"], groups["incumbent"]["V"], groups["incumbent"]["A"]), (1.0, 1.0, 1.0))
        self.assertEqual(groups["challenger"]["cases"], {"ordinary": 3, "adversarial": 2})
        mine = report["challengers"]["challenger"]
        self.assertEqual(mine["largest_family"]["family"], "ordinary/template k0")
        self.assertAlmostEqual(mine["largest_family"]["share_of_gain"], 1.0, places=3)
        self.assertAlmostEqual(mine["contributions"]["ordinary/template k0"], mine["gain_Q"], places=6)
        without = mine["without_largest_family"]
        self.assertEqual(without["cases"], {"ordinary": 1, "adversarial": 2})
        self.assertFalse(without["accept"])
        self.assertAlmostEqual(without["gain"]["Q"], 0.0, places=6)
        self.assertTrue(mine["accepted"])
        self.assertTrue(mine["depends_on_largest_family"])
        self.assertIn("not an input", report["portal"])

    def test_a_gain_spread_over_families_survives_the_removal_of_the_largest(self):
        # issue 16 rechecks the minimum counts after the removal: on FAMILY_CASES (three ordinary cases, two of them
        # in template k0) the reduced suite has one ordinary case, so it is insufficient evidence, never a gain; the
        # spread gain on a suite that keeps the minimums is ReportAgreesWithDecision's third test
        table = {"incumbent": {}, "challenger": {"val-k0-11": 103.0, "val-k0-12": 102.0, "val-k1-13": 102.0,
                                                 "hard-k0-21": 102.0, "hard-k1-22": 102.0}}
        mine = compare(table, cases=FAMILY_CASES)["report"]["challengers"]["challenger"]
        self.assertEqual(mine["largest_family"]["family"], "ordinary/template k0")
        without = mine["without_largest_family"]
        self.assertTrue(mine["accepted"])
        self.assertFalse(without["accept"])
        self.assertEqual(without["evidence"], "insufficient")
        self.assertIn("insufficient independent cases: 1 ordinary", without["why"])

    def test_repeat_variability_is_reported_per_group_and_per_repeated_case(self):
        table = {"incumbent": {}, "challenger": {"val-k1-13": [100.0, 104.0], "hard-k0-21": [100.0, 90.0]}}
        report = compare(table, cases=FAMILY_CASES, policy=selection.Policy(repeats=1))["report"]
        variability = report["repeat_variability"]["challenger"]
        self.assertEqual(variability["noise"], {"ordinary": 0.02, "adversarial": 0.05})
        self.assertEqual(variability["cases"]["val-k1-13"], {"runs": 2, "range": 0.04, "scores": [1.0, 1.04]})
        self.assertEqual(variability["cases"]["hard-k0-21"]["range"], 0.1)
        self.assertEqual(report["repeat_variability"]["incumbent"]["noise"], {"ordinary": 0.0, "adversarial": 0.0})

    def test_without_an_incumbent_contributions_are_against_the_fixed_references_and_sealed_names_stay_out(self):
        table = {"first": {"hard-k1-22": 110.0}}
        sealed = {c.name for c in FAMILY_CASES if selection.group(c)}
        decision = compare(table, cases=FAMILY_CASES, incumbent=None, sealed=sealed)
        self.assertEqual(decision["outcome"], selection.FIRST)
        report = decision["report"]
        self.assertEqual(report["baseline"], "fixed references (score 1)")
        mine = report["challengers"]["first"]
        self.assertEqual(mine["largest_family"]["family"], "adversarial/template k1")
        self.assertAlmostEqual(mine["gain_Q"], 0.3 * 0.1 / 2, places=6)
        self.assertAlmostEqual(mine["without_largest_family"]["gain_Q"], 0.0, places=6)
        text = repr(report)
        self.assertFalse(any(name in text for name in sealed), text)

    def test_the_decision_record_carries_the_report(self):
        table = {"incumbent": {}, "challenger": {"val-k0-11": 103.0}}
        decision = compare(table, cases=FAMILY_CASES)
        rec = selection.record(decision, kind="promotion", contenders={"incumbent": "a" * 64, "challenger": "b" * 64},
                               incumbent="incumbent", cases=FAMILY_CASES, digests={})
        self.assertEqual(rec["report"]["hashes"], {"incumbent": "a" * 64, "challenger": "b" * 64})
        self.assertEqual(rec["report"]["challengers"]["challenger"]["largest_family"]["family"], "ordinary/template k0")

    def test_case_families(self):
        self.assertEqual(selection.case_family(witnessed("val-k3-80000123")), "ordinary/template k3")
        self.assertEqual(selection.case_family(witnessed("x", family="tree depth 9")), "ordinary/tree depth 9")
        self.assertEqual(selection.case_family(witnessed("x", ADV_VALIDATION, suite_id="adv-7")), "adversarial/suite adv-7")
        self.assertEqual(selection.case_family(witnessed("o-tiny-a")), "ordinary")


def _accepting(value, path="report") -> list[str]:
    """Every place in a report that claims an acceptance (a key "accept" or "accepted" set to True)."""
    found = []
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("accept", "accepted") and v is True:
                found.append(f"{path}.{k}")
            found += _accepting(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            found += _accepting(v, f"{path}[{i}]")
    return found


# A suite that keeps both minimums (3 ordinary, 2 adversarial) after its largest family is removed: five ordinary cases
# (template k0 twice, k1, k2, k3) and three adversarial ones, plus weight-0 public, training and regression cases.
WIDE_CASES = [Case("public-1", "", 10, PUBLIC), Case("train-1", "", 10, TRAIN),
              Case("regression-1", "", 10, REGRESSION, expected={"feasible": True}),
              witnessed("val-k0-1"), witnessed("val-k0-2"), witnessed("val-k1-3"), witnessed("val-k2-4"),
              witnessed("val-k3-5", difficulty=5.0), witnessed("hard-k0-6", ADV_VALIDATION, difficulty=5.0),
              witnessed("hard-k1-7", ADV_VALIDATION), witnessed("hard-k2-8", ADV_VALIDATION)]


class ReportAgreesWithDecision(unittest.TestCase):
    """Issue 16. Before: the report judged each challenger with the bare quality rule, so a comparison held for an
    incomplete measurement still reported accepted=True, and removing the largest family judged whatever was left, even
    zero ordinary cases. After: the report's acceptance is the full decision's (evidence completeness, eligibility,
    blockers), the reduced suite is decided again with its minimum counts and references rechecked, insufficient
    evidence is said so, and score differences stay descriptive."""

    def test_the_held_amendment_fixture_reports_a_hold_everywhere(self):
        # tests/test_select_amendment.py's suite: v1 110, v2 never measured (host slept through every retry), a1 110
        table = {"incumbent": {}, "challenger": {"v1": 110.0, "v2": HOST_SLEPT, "a1": 110.0}}
        decision = compare(table)
        self.assertEqual(decision["outcome"], selection.HOLD, decision["why"])
        report = decision["report"]
        self.assertEqual(report["decision"]["outcome"], selection.HOLD)
        self.assertEqual(report["decision"]["evidence"], "incomplete")
        mine = report["challengers"]["challenger"]
        self.assertFalse(mine["accepted"])
        self.assertTrue(mine["verdict"].startswith("hold"), mine["verdict"])
        without = mine["without_largest_family"]
        self.assertFalse(without["accept"])
        self.assertEqual(without["outcome"], selection.HOLD)
        self.assertFalse(mine["depends_on_largest_family"])
        self.assertEqual(_accepting(report), [])
        self.assertGreater(mine["gain_Q"], 0)  # the descriptive score difference is still shown, apart from the decision

    def test_a_reduced_suite_below_either_minimum_reports_insufficient_evidence(self):
        # ordinary: the largest family ("ordinary", all three cases) removed leaves zero ordinary cases
        table = {"incumbent": {}, "challenger": {"v1": 103.0, "v2": 103.0, "v3": 103.0, "a1": 110.0}}
        decision = compare(table)
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        mine = decision["report"]["challengers"]["challenger"]
        self.assertTrue(mine["accepted"])
        self.assertEqual(mine["largest_family"]["family"], "ordinary")
        without = mine["without_largest_family"]
        self.assertEqual(without["cases"], {"ordinary": 0, "adversarial": 2})
        self.assertFalse(without["accept"], without)
        self.assertEqual((without["evidence"], without["outcome"]), ("insufficient", selection.HOLD))
        self.assertIn("insufficient independent cases: 0 ordinary", without["why"])
        self.assertTrue(mine["depends_on_largest_family"])
        # adversarial: the largest family (adversarial template k5, two of three cases) removed leaves one
        cases = [Case("public-1", "", 10, PUBLIC), witnessed("val-k0-1"), witnessed("val-k1-2"), witnessed("val-k2-3"),
                 witnessed("val-k3-4"), witnessed("hard-k5-1", ADV_VALIDATION), witnessed("hard-k5-2", ADV_VALIDATION),
                 witnessed("hard-k6-3", ADV_VALIDATION)]
        table = {"incumbent": {}, "challenger": {"val-k0-1": 101.0, "val-k1-2": 101.0, "val-k2-3": 101.0,
                                                 "val-k3-4": 101.0, "hard-k5-1": 120.0, "hard-k5-2": 120.0}}
        decision = compare(table, cases=cases, policy=selection.Policy(worst_drop=0.5))
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        mine = decision["report"]["challengers"]["challenger"]
        self.assertEqual(mine["largest_family"]["family"], "adversarial/template k5")
        without = mine["without_largest_family"]
        self.assertEqual(without["cases"], {"ordinary": 4, "adversarial": 1})
        self.assertFalse(without["accept"], without)
        self.assertEqual(without["evidence"], "insufficient")
        self.assertIn("insufficient independent cases: 1 adversarial", without["why"])
        # a full suite below a minimum holds before anything runs, and its report says so
        decision = compare({"incumbent": {}, "challenger": {"v1": 110.0}}, cases=[c for c in CASES if c.name != "a2"])
        self.assertEqual(decision["outcome"], selection.HOLD)
        self.assertEqual((decision["report"]["decision"]["outcome"], decision["report"]["decision"]["evidence"]),
                         (selection.HOLD, "insufficient"))
        self.assertEqual(_accepting(decision["report"]), [])

    def test_a_complete_spread_gain_still_reports_a_gain_without_the_largest_family(self):
        # gains over every family; public, training and regression cases (weight 0) gain far more and change nothing
        table = {"incumbent": {}, "challenger": {"val-k0-1": 103.0, "val-k0-2": 103.0, "val-k1-3": 102.0,
                                                 "val-k2-4": 102.0, "val-k3-5": 102.0, "hard-k0-6": 102.0,
                                                 "hard-k1-7": 102.0, "hard-k2-8": 102.0, "public-1": 150.0,
                                                 "train-1": 150.0, "regression-1": 150.0}}
        decision = compare(table, cases=WIDE_CASES)
        self.assertEqual(decision["outcome"], selection.PROMOTE, decision["why"])
        report = decision["report"]
        self.assertEqual((report["decision"]["outcome"], report["decision"]["evidence"]), (selection.PROMOTE, "complete"))
        mine = report["challengers"]["challenger"]
        self.assertTrue(mine["accepted"])
        self.assertEqual(mine["verdict"], "accepted")
        self.assertEqual(mine["largest_family"]["family"], "ordinary/template k0")
        self.assertTrue(all(f.startswith(("ordinary/", "adversarial/")) for f in mine["contributions"]))
        without = mine["without_largest_family"]
        self.assertEqual(without["cases"], {"ordinary": 3, "adversarial": 3})
        self.assertTrue(without["accept"], without)
        self.assertEqual((without["evidence"], without["outcome"]), ("complete", selection.PROMOTE))
        self.assertGreater(without["gain"]["Q"], without["required"]["Q"])
        self.assertFalse(mine["depends_on_largest_family"])

    def test_a_blocked_or_kept_challenger_is_never_reported_accepted(self):
        # a crash on a witnessed case blocks the challenger whatever its scores; the reduced suite keeps the block
        table = {"incumbent": {}, "challenger": {"val-k0-1": 120.0, "val-k0-2": 120.0, "val-k1-3": 120.0,
                                                 "val-k2-4": 120.0, "val-k3-5": CRASH}}
        decision = compare(table, cases=WIDE_CASES, policy=selection.Policy(worst_drop=1.0))
        self.assertEqual(decision["outcome"], selection.KEEP, decision["why"])
        mine = decision["report"]["challengers"]["challenger"]
        self.assertFalse(mine["accepted"])
        self.assertEqual(mine["verdict"], "not accepted")
        self.assertIn("blocked", mine["why"])
        self.assertEqual(_accepting(decision["report"]), [])


class ComparisonJsonReport(SelectFlowBase):
    """Issue 16 in the improve phase's comparison.json."""

    def test_comparison_json_carries_the_report(self):
        h = self.h
        h.evolved = [self.cand("H1")]
        h.outcome = lambda tag, c: (OK, 11.0 if tag == "H1" else 10.0)
        coordinator.improve_phase(h.problem, h.ctx)
        report = self.comparison()["report"]
        self.assertTrue(report["challengers"])
        name, entry = next(iter(report["challengers"].items()))
        self.assertIn(name, report["groups"])
        self.assertIn("largest_family", entry)
        self.assertIn("without_largest_family", entry)


# ------------------------------------------------------------- plan task 5: the fallback pool on matched evidence

FALLBACK_CASES = [Case("public-1", "", 10, PUBLIC), witnessed("v1"), witnessed("v2"), witnessed("v3"),
                  witnessed("a1", ADV_VALIDATION), witnessed("a2", ADV_VALIDATION),
                  Case("regression-1", "", 10, REGRESSION, expected={"feasible": True})]


def fallback_ranking(table: dict, *, cases=None, minimum: dict | None = None, shas: dict | None = None,
                     sealed=frozenset(), runner: Scripted | None = None) -> list[dict]:
    """The coordinator's fallback ranking (_Run.fallback_measure, fallback_ranking) on scripted runs: ONE common
    measurement of every contender on the same cases, limits and retries (no repeats), a profile on the plan with the
    minimum counts lifted, fora.fallback.row_of per contender, fora.fallback.rank over all of them."""
    cases = cases or FALLBACK_CASES
    policy = replace(selection.Policy(), min_ordinary=0, min_adversarial=0)
    plan = selection.plan(cases, policy)
    found = selection.measure(list(table), cases, [], runner or Scripted(table), rounds=0, retries=policy.retries,
                              label="fallback")
    known = selection.required_feasible(cases)
    extra = {} if minimum is None else {"minimum": minimum}
    rows = [fallback.row_of(n, found["observed"][n], cases, direction="maximize", known_feasible=known,
                            sealed=set(sealed), sha256=(shas or {}).get(n, f"{n}-sha256"), **extra,
                            profile=selection.profile(found["runs"][n], cases, plan, "maximize", policy,
                                                      observed=found["observed"][n]))
            for n in table]
    return fallback.rank(rows)


class FallbackMatchedEvidence(unittest.TestCase):
    """Plan task 5: the fallback pool is compared on matched evidence. Before: profile() averaged each validation group
    over the cases a contender happened to have measured, so ordinary ratios [missing, 1.3, 1.3] (V 1.3, Q 1.21)
    outranked [0.5, 1.4, 1.4] (V 1.1, Q 1.07) with adversarial means of 1.0: the solver won by dropping its worst
    observation. A missing measurement is now retried under the same conditions, disclosed, never a failure, and never
    an advantage."""

    def test_a_missing_ordinary_case_never_wins_by_averaging_two(self):
        table = {"complete": {"v1": 50.0, "v2": 140.0, "v3": 140.0},
                 "partial": {"v1": HOST_SLEPT, "v2": 130.0, "v3": 130.0}}
        runner = Scripted(table)
        ranked = fallback_ranking(table, runner=runner)
        by = {r["name"]: r for r in ranked}
        self.assertEqual([r["name"] for r in ranked], ["complete", "partial"])
        self.assertEqual((by["complete"]["V"], by["complete"]["A"], by["complete"]["Q"]), (1.1, 1.0, 1.07))
        self.assertIsNone(by["partial"]["Q"])  # the comparative quality claim is withheld, never a V over two cases
        self.assertIn("v1", by["partial"]["quality_withheld"])
        self.assertEqual(by["partial"]["incomplete"], ["v1"])
        self.assertEqual(by["complete"]["incomplete"], [])
        self.assertEqual((by["partial"]["blocking_count"], by["partial"]["unknown"]), (0, 1))  # no invented failure
        self.assertTrue(any("v1" in u and "without a measured outcome" in u for u in by["partial"]["unresolved"]))
        # retried under the same conditions: every contender reran the missing case, nothing else
        self.assertEqual(sorted((n, cases) for n, cases, label in runner.calls if label == "fallback-retry-1"),
                         [("complete", ("v1",)), ("partial", ("v1",))])
        # sealed names never leave: the disclosure counts them
        sealed = {"v1", "v2", "v3", "a1", "a2"}
        ranked = fallback_ranking(table, sealed=sealed)
        self.assertEqual([r["name"] for r in ranked], ["complete", "partial"])
        self.assertEqual(ranked[1]["incomplete"], ["1 sealed case(s)"])
        self.assertFalse(any(n in str(ranked[1]["unresolved"]) for n in sealed))

    def test_a_missing_required_regression_never_wins(self):
        table = {"complete": {"v1": 100.0, "v2": 100.0, "v3": 100.0},
                 "partial": {"regression-1": HOST_SLEPT, "v1": 130.0, "v2": 130.0, "v3": 130.0}}
        ranked = fallback_ranking(table)
        self.assertEqual([r["name"] for r in ranked], ["complete", "partial"])
        partial = ranked[1]
        self.assertEqual((partial["blocking_count"], partial["unknown"]), (0, 1))
        self.assertEqual(partial["required_unmeasured"], ["regression-1"])
        self.assertEqual(partial["incomplete"], ["regression-1"])
        self.assertEqual(partial["Q"], 1.21)  # its scored set is complete: shown, but matched feasibility ranks first
        self.assertTrue(any("regression-1" in u for u in partial["unresolved"]))

    def test_a_solver_never_benefits_from_dropping_its_worst_observation(self):
        rival = {"v1": 100.0, "v2": 100.0, "v3": 100.0}

        def place(ranked: list[dict]) -> int:
            return [r["name"] for r in ranked].index("solver")

        for case in ("public-1", "v1", "a1", "regression-1"):
            for worst in (50.0, INFEASIBLE, CRASH):
                kept = place(fallback_ranking({"rival": rival, "solver": {"v2": 130.0, "v3": 130.0, case: worst}}))
                dropped = place(fallback_ranking({"rival": rival, "solver": {"v2": 130.0, "v3": 130.0,
                                                                             case: HOST_SLEPT}}))
                self.assertGreaterEqual(dropped, kept, f"{case}: {worst}")

    def test_identical_evidence_breaks_ties_deterministically(self):
        shas = {"a": "3" * 64, "b": "1" * 64, "c": "2" * 64}
        orders = {tuple(r["name"] for r in fallback_ranking({n: {} for n in perm}, shas=shas))
                  for perm in itertools.permutations("abc")}
        self.assertEqual(orders, {("b", "c", "a")})  # by full SHA-256, whatever order the pool came in

    def test_quality_is_compared_only_on_a_sufficiently_populated_scored_set(self):
        cases = [Case("public-1", "", 10, PUBLIC), witnessed("v1"), witnessed("a1", ADV_VALIDATION)]
        policy = selection.Policy()
        ranked = fallback_ranking({"high": {"v1": 150.0}, "low": {"v1": 100.0}}, cases=cases,
                                  minimum={"ordinary": policy.min_ordinary, "adversarial": policy.min_adversarial},
                                  shas={"high": "2" * 64, "low": "1" * 64})
        self.assertEqual([r["Q"] for r in ranked], [None, None])
        self.assertTrue(all("insufficient evidence" in r["quality_withheld"] for r in ranked))
        self.assertEqual([r["name"] for r in ranked], ["low", "high"])  # the deterministic tie break, no quality claim


class SuspendedReferenceCompleteness(unittest.TestCase):
    """Plan task 5: a non-competing suspended reference needs the same complete scored set as the contender it is
    set against. Before: against_reference averaged the reference over the cases it measured, so a reference missing
    its weakest ordinary case flagged a quality regression on unequal denominators."""

    def test_a_partial_reference_reports_insufficient_evidence_and_warns_of_nothing(self):
        decision = compare({"challenger": {}}, incumbent=None)
        self.assertEqual(decision["outcome"], selection.FIRST)
        policy = selection.Policy()

        def reference(values: dict, sealed=frozenset()) -> dict:
            found = selection.reference_profile("reference", CASES, Scripted({"reference": values}),
                                                plan_=decision["plan"], direction="maximize", policy=policy)
            return found | {"against": selection.against_reference(decision["profiles"]["challenger"],
                                                                   found["profile"], policy, set(sealed))}

        partial = reference({"v1": HOST_SLEPT, "v2": 130.0, "v3": 130.0})
        self.assertTrue(partial["incomplete"])
        against = partial["against"]
        self.assertFalse(against[selection.QUALITY_REGRESSION])  # V 1.3 over two cases is no evidence
        self.assertEqual(against["evidence"], "insufficient evidence")
        self.assertEqual(against["missing"], {"contender": [], "reference": ["v1"]})
        self.assertIsNone(against["gain"])
        sealed = reference({"v1": HOST_SLEPT, "v2": 130.0, "v3": 130.0}, sealed={"v1", "v2", "v3"})["against"]
        self.assertEqual(sealed["missing"]["reference"], ["1 sealed case(s)"])
        complete = reference({"v1": 130.0, "v2": 130.0, "v3": 130.0})["against"]
        self.assertEqual(complete["evidence"], "complete")
        self.assertTrue(complete[selection.QUALITY_REGRESSION])  # a valid warning on identical, complete sets


if __name__ == "__main__":
    unittest.main()
