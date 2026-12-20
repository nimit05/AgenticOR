"""Evidence rules of the comparison (issue register 05, 06 and 16; fora/selection.py), offline.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_select_evidence.py' -v

05: a retry can never erase a measured crash (an append-only record of every attempt; matched attempts for quality,
    every valid observation for failure checks; infrastructure failures apart from solver failures).
06: a confirmed feasibility failure of the incumbent is processed even when the decision holds.
16: every comparison reports per-group scores, the largest contributing case family, repeat variability and the
    result with that family removed.
"""

import unittest

from fora import selection
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, HOST_SLEPT, OK, PUBLIC, REGRESSION, TINY, TRAIN,
                        VALIDATION, Case, Report, RunResult)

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


if __name__ == "__main__":
    unittest.main()
