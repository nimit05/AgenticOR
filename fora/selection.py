"""One comparison rule for every replacement (amendment sections 3 and 4; improvement items 5, 15 and 18).

Standard library only. The same evaluator decides the improve phase's comparison (fora.coordinator: B, I, H...,
C, HC), the release contest against the published version and the cross-track head-to-head (fora.tracks). Only
the coordinator's final comparison promotes; the screen before it (and A3/A4's evaluator) uses DEVELOPMENT cases
only (public, tiny, train, regression), never a validation case.

Order of a decision (head_to_head):
  1. Plan, before any contender runs: the scored cases are the ordinary validation cases (kind VALIDATION) and
     the adversarial validation cases (kind ADV_VALIDATION). Each must carry a checker-verified witness objective
     (case.expected["witness_objective"] with expected["feasible"] True): that is its fixed reference. A case
     without one is excluded with the reason recorded (missing reference, unverified witness), never scored.
     Fewer than `min_ordinary` / `min_adversarial` referenced cases: HOLD (insufficient independent cases),
     nothing runs. One difficult case per group is preselected for the repeats.
  2. Paired measurement: every contender on the same cases, limits, repeat schedule and seeds (where solve()
     takes `seed`), the execution order alternating by round. Times are the engine's wall time of the whole
     process (startup, imports, output, exit). A row the host slept through, a runner that failed or a missing
     row is retried for EVERY contender under identical limits (`retries`); still incomplete: HOLD (never
     compare different denominators). Every attempt is kept, append-only (issue 05): the quality averages use the
     matched attempt every contender ran, the failure checks every valid observation, so a retry never erases a
     measured failure; host sleep, an unavailable runner, a missing row and a checker error are infrastructure
     failures, retried and then held, never counted against the solver.
  3. Hard gates (feasibility first), every case of every kind: an invalid answer, crash, timeout, missing or
     oversized output, or empty decisions on a case known to be feasible blocks the contender; inconsistent
     feasibility across repeats blocks; less than `min_margin` of the limit left on any timed run blocks. A
     confirmed feasibility failure of the INCUMBENT suspends it (the caller records it in the registry) and the
     no-incumbent rule applies; it is processed even when the decision holds (insufficient or incomplete evidence,
     issue 06), while a checker error or a missing measurement alone never suspends anyone.
  4. Scores: objectives recomputed by the published checker, scored with the official direction-aware score
     against the fixed references; repeats averaged per case, cases averaged per group:
         V = mean ordinary score, A = mean adversarial score, Q = 0.70 V + 0.30 A
     Public, tiny, train, regression, A6 probes and stress cases weigh 0 (gates only). Noise per group: half the
     largest repeat range of either solver in that group; combined noise with the same weights. A group whose
     measured cases include no repeated one has UNKNOWN noise (plan task 8): the decision holds with insufficient
     evidence, never with zero uncertainty (unrepeated).
  5. Acceptance against an eligible incumbent (an ordinary gain is always required: without ordinary validation
     evidence on both sides nothing replaces it): ordinary gain > max(min_gain, ordinary noise) AND combined gain >
     max(min_gain, combined noise) AND no scored case drops more than `worst_drop`. Qualifying challengers rank
     by Q, then the worst case, then the runtime margin (differences within min_gain are ties). An inconclusive
     result or a tie keeps the incumbent.
  6. No eligible incumbent: contenders passing every gate rank against the fixed references; the best goes to C5
     without claiming an improvement. None qualifies: FALLBACK (decision 3, never "unresolved"): every contender
     that ran (a suspended incumbent too) is ranked by the fallback criteria (fora.fallback: passes every public
     case, then fewest required cases not shown to pass, then Q on matched scored sets; plan task 5) and the best is
     the "winner" the caller designates as the problem's fallback (never eligible, flagged). UNRESOLVED remains only
     for "no contender ran at all": the caller then runs the rest of the guaranteed chain (the coordinator's rescue).

The pilot numbers (weights, thresholds, minimum counts, repeats) come from fora.toml [selection], are fixed per
experiment and are recorded in every decision (Policy.record()).
"""

from __future__ import annotations

import ast
import logging
import math
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from fora import feasibility, transfer
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, HOST_SLEPT, INVALID_JSON, KINDS, MEMORY, NO_OUTPUT, PUBLIC,
                        REGRESSION, STRESS, TIMEOUT, TINY, TOO_LARGE, TRAIN, VALIDATION, BudgetExceeded, Case, Report,
                        RunResult, score)

MISSING = frozenset({CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE})  # no usable output
ORDINARY, ADVERSARIAL = "ordinary", "adversarial"
GROUPS = {VALIDATION: ORDINARY, ADV_VALIDATION: ADVERSARIAL}  # the only kinds with ranking weight
DEVELOPMENT = frozenset({PUBLIC, TINY, TRAIN, REGRESSION})  # what a screen may run
KNOWN_KINDS = frozenset(KINDS) | {ADV_VALIDATION}
log = logging.getLogger("fora.selection")


def measured(row: RunResult) -> bool:
    """A measurement of the solver. Not one: a run the host slept through, a runner that failed (both
    HOST_SLEPT), and an answer the published checker could not judge (CHECKER_ERROR: a defective test, never the
    solver's failure; amendment section 4: replace the test or hold)."""
    return row.measured and row.status != CHECKER_ERROR


# The cause of one attempt (issue 05): a measured answer, a measured failure of the SOLVER (it blocks, whatever a
# later retry shows), or an INFRASTRUCTURE failure (no measurement of the solver at all: retried, then the decision
# holds; it never penalizes the solver).
OK_ATTEMPT, SOLVER_FAILURE, INFRASTRUCTURE = "ok", "solver", "infrastructure"


def cause(row: RunResult) -> tuple[str, str]:
    """(class, detail) of one attempt: ("ok", "ok"); ("solver", its status: crash, timeout, memory, no or invalid or
    oversized output, an answer the checker rejected); ("infrastructure", what was missing: "host sleep", "runner
    unavailable", "missing measurement", "checker error (defective test)")."""
    if row.status == CHECKER_ERROR:
        return INFRASTRUCTURE, "checker error (defective test)"
    if not row.measured:
        text = str(row.message or "")
        detail = ("runner unavailable" if "runner unavailable" in text else
                  "missing measurement" if "missing measurement" in text else "host sleep")
        return INFRASTRUCTURE, detail
    return (OK_ATTEMPT, OK_ATTEMPT) if row.ok else (SOLVER_FAILURE, str(row.status))
# Decision outcomes
PROMOTE, KEEP, HOLD, FIRST, UNRESOLVED = "promote", "keep", "hold", "first", "unresolved"
FALLBACK = "fallback"  # no eligible incumbent and nothing qualifies: the best available solver by the fallback criteria
DEFAULTS = {
    "weights": {ORDINARY: 0.70, ADVERSARIAL: 0.30},  # share of the promotion score per validation group
    "min_gain": 2e-4,         # the smallest gain that counts (ordinary and combined), and the ranking tie band
    "worst_drop": 0.05,       # largest allowed score drop on any scored case
    "min_margin": 0.05,       # 1 - max(seconds / limit) over every timed run must stay at least this
    "min_ordinary": 3,        # referenced ordinary validation cases required, else HOLD
    "min_adversarial": 2,     # referenced adversarial validation cases required, else HOLD
    "repeats": 1,             # extra rounds on the repeat subset (one difficult case per group); at least 1
    "repeat_cases": 0,        # further scored cases in the repeat subset (the cheapest first)
    "retries": 1,             # reruns of unmeasured rows (every contender, identical limits) before a HOLD
    "screen": True,           # progressive evaluation on development cases (comparison and A3/A4's evaluator)
    "screen_share": 0.25,     # screen limit = max(screen_min_s, share x limit), never above the limit
    "screen_min_s": 5,
    "screen_cases": 3,        # the smallest public case, then the smallest other development cases
    "screen_tolerance": 0.02,  # paired screen score below 1 - tolerance (anchor = 1) is out
    "finalists": 2,           # challengers that go on to the full comparison
    "max_challengers": 6,     # A3 candidates (and others) entering the screen
    "sealed": True,           # the sealed C2 stress set joins the full comparison (feasibility gate, weight 0)
}


def section(settings, name: str) -> dict:
    """A raw fora.toml section (with --set overrides) from fora.config.Settings, {} when absent."""
    extra = getattr(settings, "extra", None) or {}
    value = (extra.get("sections") or {}).get(name)
    return dict(value) if isinstance(value, dict) else {}


@dataclass
class Policy:
    weights: dict = field(default_factory=lambda: dict(DEFAULTS["weights"]))
    min_gain: float = DEFAULTS["min_gain"]
    worst_drop: float = DEFAULTS["worst_drop"]
    min_margin: float = DEFAULTS["min_margin"]
    min_ordinary: int = DEFAULTS["min_ordinary"]
    min_adversarial: int = DEFAULTS["min_adversarial"]
    repeats: int = DEFAULTS["repeats"]
    repeat_cases: int = DEFAULTS["repeat_cases"]
    retries: int = DEFAULTS["retries"]
    screen: bool = DEFAULTS["screen"]
    screen_share: float = DEFAULTS["screen_share"]
    screen_min_s: int = DEFAULTS["screen_min_s"]
    screen_cases: int = DEFAULTS["screen_cases"]
    screen_tolerance: float = DEFAULTS["screen_tolerance"]
    finalists: int = DEFAULTS["finalists"]
    max_challengers: int = DEFAULTS["max_challengers"]
    sealed: bool = DEFAULTS["sealed"]
    matched: bool = False  # combined final comparison only
    advisory: bool = False  # extreme cases never veto; only a public failure removes the incumbent (docs/PROTECTION.md)

    @property
    def threshold(self) -> float:
        """The smallest gain that counts (the former budget.threshold of the comparison)."""
        return self.min_gain

    @staticmethod
    def from_settings(settings) -> "Policy":
        raw = section(settings, "selection")
        given = {str(k): float(v) for k, v in dict(raw.get("weights") or {}).items()}
        unknown = sorted(set(given) - set(DEFAULTS["weights"]))
        if unknown:
            raise ValueError(f"[selection] weights may name only {sorted(DEFAULTS['weights'])} (the validation groups); "
                             f"{unknown} have no ranking weight under the amendment: remove them")
        weights = dict(DEFAULTS["weights"]) | given
        values = {k: raw.get(k, v) for k, v in DEFAULTS.items() if k != "weights"}
        return Policy(weights=weights, min_gain=float(values["min_gain"]), worst_drop=float(values["worst_drop"]),
                      min_margin=float(values["min_margin"]), min_ordinary=max(0, int(values["min_ordinary"])),
                      min_adversarial=max(0, int(values["min_adversarial"])),
                      repeats=max(1, int(values["repeats"])),  # the amendment: at least one repeat
                      repeat_cases=max(0, int(values["repeat_cases"])), retries=max(0, int(values["retries"])),
                      screen=bool(values["screen"]), screen_share=float(values["screen_share"]),
                      screen_min_s=max(1, int(values["screen_min_s"])), screen_cases=max(0, int(values["screen_cases"])),
                      screen_tolerance=float(values["screen_tolerance"]), finalists=max(1, int(values["finalists"])),
                      max_challengers=max(1, int(values["max_challengers"])), sealed=bool(values["sealed"]))

    def weight(self, case: Case | str) -> float:
        """Ranking weight of a case (or a group name): the group's weight for ordinary and adversarial validation
        cases, 0 for every other kind, an unknown one included (never a fallback weight of 1)."""
        name = case if isinstance(case, str) else group(case)
        return float(self.weights.get(name, 0.0)) if name in GROUPS.values() else 0.0

    def screen_limit(self, limit: int) -> int:
        return int(min(limit, max(self.screen_min_s, round(limit * self.screen_share))))

    def screen_config(self) -> dict:
        """What A3/A4's evaluator needs (the evolve job's "screen" field)."""
        return {"enabled": self.screen, "cases": self.screen_cases, "share": self.screen_share,
                "min_s": self.screen_min_s, "tolerance": self.screen_tolerance}

    def record(self) -> dict:
        """The pilot settings recorded in every decision."""
        return {"weights": dict(self.weights), "min_gain": self.min_gain, "worst_drop": self.worst_drop,
                "min_margin": self.min_margin, "min_ordinary": self.min_ordinary,
                "min_adversarial": self.min_adversarial, "repeats": self.repeats, "repeat_cases": self.repeat_cases,
                "retries": self.retries, **({"ordering": "matched_mean"} if self.matched else {}),
                **({"extremes": "advisory"} if self.advisory else {})}


def group(case: Case) -> str | None:
    """The validation group a case is scored in (None: weight 0, a gate only)."""
    return GROUPS.get(case.kind)


def case_class(case: Case) -> str:
    """The case's role in a comparison record: its validation group, else its kind."""
    return group(case) or case.kind


def _size(case: Case) -> int:
    try:
        return Path(case.path).stat().st_size
    except OSError:
        return 0


def screen_cases(cases: list[Case], policy: Policy) -> list[Case]:
    """The cheap first stage, on DEVELOPMENT cases only (never validation or sealed cases): the smallest public
    case, then the smallest other development cases, each with its reduced limit. Empty when screening would not
    be cheaper than the full evaluation."""
    if not policy.screen or policy.screen_cases <= 0:
        return []
    pool = [c for c in cases if c.kind in DEVELOPMENT]
    publics = sorted((c for c in pool if c.kind == PUBLIC), key=lambda c: (_size(c), c.name))
    others = sorted((c for c in pool if c.kind != PUBLIC), key=lambda c: (_size(c), c.time_limit, c.name))
    chosen = (publics[:1] + others + publics[1:])[:policy.screen_cases]
    reduced = [replace(c, time_limit=policy.screen_limit(c.time_limit)) for c in chosen]
    full = sum(c.time_limit for c in cases)
    if not reduced or sum(c.time_limit for c in reduced) >= 0.6 * full:
        return []  # nothing to save: the screen would cost about as much as the full run
    return reduced


def takes_seed(solver: str) -> bool:
    """solve() has a `seed` parameter (then reruns pass a new seed through the loader, fora.engine.compose)."""
    try:
        tree = ast.parse(solver)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "solve":
            names = [a.arg for a in node.args.args + node.args.kwonlyargs]
            return "seed" in names
    return False


# ------------------------------------------------------------------------------------------------ plan


def reference(case: Case) -> tuple[float | None, str | None]:
    """(fixed reference, None) of a scored case: its checker-verified witness objective; else (None, reason)."""
    expected = case.expected or {}
    value = expected.get("witness_objective")
    numeric = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if expected.get("feasible") is not True:
        return None, "unverified witness" if numeric or expected.get("witness") else "missing reference"
    if not numeric:
        return None, "missing reference"
    return float(value), None


def _difficulty(case: Case) -> tuple:
    """Larger is harder: a declared difficulty, else the instance size, then the time limit."""
    declared = (case.expected or {}).get("difficulty")
    declared = float(declared) if isinstance(declared, (int, float)) and not isinstance(declared, bool) else -1.0
    return (declared, _size(case), case.time_limit, case.name)


def plan(cases: list[Case], policy: Policy) -> dict:
    """Fixed before any contender runs: the scored cases and their references, the excluded cases with the
    reason, the counts per group, the preselected difficult case per group and the repeat subset, and the hold
    reason when the evidence is insufficient."""
    scored: list[Case] = []
    excluded: dict[str, str] = {}
    references: dict[str, float] = {}
    unknown = {c.name: c.kind for c in cases if c.kind not in KNOWN_KINDS}
    if unknown:  # never a scored kind: weight 0, a gate only, and said so
        log.warning("cases of unknown kinds get weight 0: %s", unknown)
    for case in cases:
        if group(case) is None:
            continue
        value, why = reference(case)
        if why:
            excluded[case.name] = why
            continue
        references[case.name] = value
        scored.append(case)
    counts = {g: sum(1 for c in scored if group(c) == g) for g in (ORDINARY, ADVERSARIAL)}
    hold = []
    for g, needed in ((ORDINARY, policy.min_ordinary), (ADVERSARIAL, policy.min_adversarial)):
        if counts[g] < needed:
            hold.append(f"insufficient independent cases: {counts[g]} {g} validation case(s) with a verified "
                        f"reference, {needed} required")
    if not scored and not hold:
        hold.append("no scored validation case")
    if excluded and hold:
        hold.append("excluded " + ", ".join(f"{n} ({why})" for n, why in sorted(excluded.items())))
    difficult = {}
    for g in (ORDINARY, ADVERSARIAL):
        members = [c for c in scored if group(c) == g]
        if members:
            difficult[g] = max(members, key=_difficulty).name
    repeat = [c for c in scored if c.name in difficult.values()]
    rest = sorted((c for c in scored if c.name not in difficult.values()), key=lambda c: (c.time_limit, _size(c), c.name))
    repeat += rest[:policy.repeat_cases]
    if policy.repeats <= 0:
        repeat = []
    return {"scored": [c.name for c in scored], "references": references, "excluded": excluded, "counts": counts,
            "difficult": difficult, "repeat": repeat, "hold": "; ".join(hold) or None,
            "groups": {c.name: group(c) for c in scored}, "unknown_kinds": unknown}


def repeat_subset(cases: list[Case], policy: Policy) -> list[Case]:
    """The cases rerun in every extra round: the difficult case of each group (preselected), plus
    `repeat_cases` other scored cases."""
    return list(plan(cases, policy)["repeat"])


# --------------------------------------------------------------------------------------------- measuring


def rows_by_case(runs: list[Report]) -> dict[str, list[RunResult]]:
    out: dict[str, list[RunResult]] = {}
    for report in runs:
        for row in report.results:
            out.setdefault(row.case, []).append(row)
    return out


def anchor_objectives(runs: list[Report]) -> dict[str, float]:
    """The anchor's objective per case (its first feasible run): the paired reference of a screen."""
    out: dict[str, float] = {}
    for report in runs:
        for row in report.results:
            if row.ok and row.objective is not None and row.case not in out:
                out[row.case] = row.objective
    return out


def _unmeasured(case: Case, why: str) -> RunResult:
    return RunResult(case=case.name, kind=case.kind, status=HOST_SLEPT, message=f"not measured: {why}",
                     objective=None, claimed=None, seconds=0.0, limit=case.time_limit)


def _complete(report: Report, cases: list[Case]) -> Report:
    """One row per case, in case order; a missing row becomes an unmeasured placeholder."""
    rows = {r.case: r for r in report.results}
    return Report([rows.get(c.name) or _unmeasured(c, "missing measurement") for c in cases])


def measure(names: list[str], cases: list[Case], repeat: list[Case], run: Callable, *, rounds: int, retries: int,
            seeded: dict[str, bool] | None = None, label: str = "compare", propagate_budget: bool = False) -> dict:
    """Paired measurement. `run(name, cases, label, seed)` evaluates one contender and returns a Report. Round 0:
    every case; rounds 1..`rounds`: the repeat subset, with seed k for a contender whose solve() takes one. The
    order of the contenders alternates by round. Rows not measured (host slept, runner failed, row missing, an
    answer the published checker could not judge) are rerun for EVERY contender under identical limits and seeds,
    up to `retries` times.

    Two views of the same evidence (issue 05). "runs" holds, per contender and round, the MATCHED attempt of each
    case (the latest attempt, which every contender ran): the quality averages use it, so no two contenders are ever
    compared on different denominators. "observed" holds every Report in the order it was produced, and "attempts"
    an append-only row per attempt (contender, round, attempt, case, status, cause): a retry never replaces an
    earlier measured failure there, so the failure checks (gates, the incumbent's suspension, the fallback ranking)
    see every valid observation. An infrastructure failure (host sleep, unavailable runner, missing row, checker
    error) is retried and then held, never counted against the solver.

    Returns {"runs": {name: [Report per round]}, "observed": {name: [Report, ...]}, "attempts": [...], "order":
    [[names]], "retried": [...], "incomplete": [[round, case], ...], "superseded": [solver failures a retry
    re-measured]}."""
    seeded = seeded or {}
    schedule = [(0, list(cases), None)] + [(k, list(repeat), k) for k in range(1, rounds + 1) if repeat]
    runs: dict[str, list[Report]] = {n: [] for n in names}
    observed: dict[str, list[Report]] = {n: [] for n in names}
    attempts: list[dict] = []
    order: list[list[str]] = []

    def one(name: str, batch: list[Case], seed: int | None, tag: str, k: int, attempt: int) -> Report:
        try:
            report = _complete(run(name, batch, tag, seed if seeded.get(name) else None), batch)
        except Exception as error:  # noqa: BLE001 - an unavailable runner is a missing measurement, never a failure
            if propagate_budget and isinstance(error, BudgetExceeded):
                raise  # an interrupted development study cannot be retried within its deadline
            report = Report([_unmeasured(c, f"runner unavailable: {type(error).__name__}: {str(error)[:200]}")
                             for c in batch])
        observed[name].append(report)  # append-only: nothing below ever removes or rewrites an observation
        for r in report.results:
            klass, detail = cause(r)
            attempts.append({"contender": name, "round": k, "attempt": attempt, "case": r.case, "status": r.status,
                             "cause": klass, "detail": detail, "seconds": round(float(r.seconds or 0.0), 3)})
        return report

    for k, batch, seed in schedule:
        turn = list(names) if k % 2 == 0 else list(reversed(names))
        order.append(turn)
        tag = label if k == 0 else f"{label}-repeat-{k}"
        reports = {n: one(n, batch, seed, tag, k, 0) for n in turn}
        for n in names:
            runs[n].append(reports[n])
    retried = []
    for attempt in range(1, retries + 1):
        todo = []
        for k, batch, seed in schedule:
            missing = {r.case for n in names for r in runs[n][k].results if not measured(r)}
            if missing:
                todo.append((k, [c for c in batch if c.name in missing], seed))
        if not todo:
            break
        for k, batch, seed in todo:
            turn = list(names) if (k + attempt) % 2 == 0 else list(reversed(names))
            tag = (label if k == 0 else f"{label}-repeat-{k}") + f"-retry-{attempt}"
            fresh = {n: {r.case: r for r in one(n, batch, seed, tag, k, attempt).results} for n in turn}
            for n in names:  # the matched view moves to the attempt every contender ran; "observed" keeps both
                runs[n][k] = Report([fresh[n].get(r.case, r) for r in runs[n][k].results])
            retried.append({"round": k, "cases": [c.name for c in batch], "attempt": attempt})
    incomplete = sorted({(k, r.case) for n in names for k, rep in enumerate(runs[n]) for r in rep.results
                         if not measured(r)})
    matched = {(n, k, r.case): r.status for n in names for k, rep in enumerate(runs[n]) for r in rep.results}
    superseded = [a for a in attempts if a["cause"] == SOLVER_FAILURE
                  and matched.get((a["contender"], a["round"], a["case"])) != a["status"]]
    return {"runs": runs, "observed": observed, "attempts": attempts, "order": order, "retried": retried,
            "incomplete": [list(x) for x in incomplete], "superseded": superseded}


# ---------------------------------------------------------------------------------------------- scoring


def case_score(row: RunResult, reference: float | None, direction: str) -> float:
    """The official per-instance score with failures 0 (no reference: a feasible answer scores 1, screens only)."""
    if not (row.ok and row.objective is not None):
        return 0.0
    return 1.0 if reference is None else score(row.objective, reference, direction)


def combine(values: dict[str, float | None], weights: dict) -> tuple[float, dict]:
    """Q from the group means; a group without cases (allowed only when its minimum is 0) leaves the weights of
    the others, renormalised. Returns (Q, the weights applied)."""
    present = {g: float(weights.get(g, 0.0)) for g, v in values.items() if v is not None}
    total = sum(present.values())
    if not total:
        return 0.0, {}
    applied = {g: w / total for g, w in present.items()}
    return sum(applied[g] * values[g] for g in applied), applied


def _group_stats(per_case: dict) -> tuple[dict, dict, dict]:
    """(means, noise, repeated) per validation group of a profile's per-case entries: the mean score over the group's
    measured cases, the noise (half the largest within-case repeat range) and how many of its cases were measured more
    than once (plan task 8: without one, the noise is UNKNOWN, never zero)."""
    means, noise, repeated = {}, {}, {}
    for g in (ORDINARY, ADVERSARIAL):
        members = [e for e in per_case.values() if e["group"] == g and "score" in e]
        means[g] = sum(e["score"] for e in members) / len(members) if members else None
        twice = [e for e in members if int(e.get("runs") or 0) >= 2]
        noise[g] = 0.5 * max((e["range"] for e in twice), default=0.0)
        repeated[g] = len(twice)
    return means, noise, repeated


def unrepeated(profiles: dict[str, dict]) -> dict[str, list[str]]:
    """Plan task 8: the validation groups whose run-to-run noise is unknown, per contender: a group with measured
    scored cases none of which was measured twice (its preselected repeat missing or removed). Profiles without a
    "repeated" count (built before plan task 8) are not judged."""
    out: dict[str, list[str]] = {}
    for name, prof in profiles.items():
        counts = prof.get("repeated")
        if not isinstance(counts, dict):
            continue
        cases = {g: sum(1 for e in (prof.get("per_case") or {}).values() if e.get("group") == g and "score" in e)
                 for g in (ORDINARY, ADVERSARIAL)}
        missing = [g for g in (ORDINARY, ADVERSARIAL) if cases[g] and not counts.get(g)]
        if missing:
            out[name] = missing
    return out


def _unrepeated_why(missing: dict[str, list[str]]) -> str:
    groups = [g for g in (ORDINARY, ADVERSARIAL) if any(g in gs for gs in missing.values())]
    return ("insufficient evidence: no repeated " + " or ".join(groups) + " validation case"
            + f" measured ({', '.join(sorted(missing))}): the run-to-run noise is unknown and is never taken as zero")


def profile(runs: list[Report], cases: list[Case], plan_: dict, direction: str, policy: Policy,
            observed: list[Report] | None = None) -> dict:
    """One contender's evidence: per scored case the mean score over its measured runs (failures 0) and the
    range across them; per group the mean over its cases and the noise (half the largest range); Q; the worst
    scored case; the runtime margin over every timed run; failure, timeout and unmeasured counts. `runs` are the
    matched attempts (quality); `observed`, when given, every attempt (the failure and timeout counts and the
    runtime margin: a retry never hides an earlier measured failure)."""
    seen = rows_by_case(observed) if observed is not None else rows_by_case(runs)
    by_case = rows_by_case(runs)
    refs, groups = plan_["references"], plan_["groups"]
    per_case: dict[str, dict] = {}
    for name in plan_["scored"]:
        rows = by_case.get(name, [])
        taken = [r for r in rows if measured(r)]
        entry = {"group": groups[name], "runs": len(taken), "unmeasured": len(rows) - len(taken),
                 "statuses": sorted({r.status for r in rows}), "reference": refs[name]}
        if taken:
            values = [case_score(r, refs[name], direction) for r in taken]
            entry.update(score=sum(values) / len(values), scores=[round(v, 6) for v in values],
                         range=max(values) - min(values), ok=all(r.ok for r in taken),
                         objectives=[r.objective for r in taken])
            if policy.matched:
                entry["valid"] = [r.ok and r.objective is not None for r in taken]
        per_case[name] = entry
    means, noise, repeated = _group_stats(per_case)
    combined, applied = combine(means, policy.weights)
    shares = [min(r.seconds / r.limit, 1.0) for rows in seen.values() for r in rows if measured(r) and r.ok and r.limit]
    peaks = [r.peak_mb for rows in seen.values() for r in rows if r.peak_mb is not None]
    scored_values = [e["score"] for e in per_case.values() if "score" in e]
    return {
        "Q": round(combined, 6), "mean": round(combined, 6),
        "V": None if means[ORDINARY] is None else round(means[ORDINARY], 6),
        "A": None if means[ADVERSARIAL] is None else round(means[ADVERSARIAL], 6),
        "noise": {g: round(v, 6) for g, v in noise.items()}, "weights_applied": applied, "repeated": repeated,
        "worst": round(min(scored_values), 6) if scored_values else 0.0,
        "margin": round(1.0 - max(shares), 4) if shares else 0.0,
        "time_share": round(sum(shares) / len(shares), 4) if shares else 1.0,
        "spread": round(max(noise.values()) * 2, 6),
        "seconds": round(sum(r.seconds for rows in by_case.values() for r in rows if measured(r) and r.ok), 1),
        "peak_mb": max(peaks) if peaks else None,
        "failures": sum(1 for rows in seen.values() if any(measured(r) and not r.ok for r in rows)),
        "timeouts": sum(1 for rows in seen.values() for r in rows if r.status == TIMEOUT),
        "unmeasured": sum(1 for rows in by_case.values() for r in rows if not measured(r)),
        "infrastructure": sum(1 for rows in seen.values() for r in rows if not measured(r)),
        "per_case": per_case,
    }


def alias(names: list[str], sealed: set[str]) -> list[str]:
    """Case names fit for shared records: sealed names become a count."""
    shown = [n for n in names if n not in sealed]
    hidden = len(names) - len(shown)
    return shown + ([f"{hidden} sealed case(s)"] if hidden else [])


def feasibility_failures(runs: list[Report], cases: list[Case], *, known_feasible: set[str],
                         direction: str) -> list[str]:
    """Known-feasible cases on which a measured run has a feasibility failure (fora.feasibility.classify: empty
    or near-empty decisions far below the case's witness, a checker rejection, no usable output). One definition
    for the selection gate, the release gate, the coordinator's blocking regression cases and the suspension of
    an incumbent."""
    meta = {c.name: c for c in cases}
    out = set()
    for name, rows in rows_by_case(runs).items():
        if name not in known_feasible or feasibility.advisory(meta.get(name)):
            continue
        for r in rows:
            if measured(r) and feasibility.is_feasibility_failure(
                    feasibility.classify(r, meta.get(name), direction=direction)["class"]):
                out.add(name)
    return sorted(out)


def required_feasible(cases: list[Case], *, strict: bool = False) -> set[str]:
    """Cases known to be feasible independently of any contender: public instances and cases with an accepted
    witness; unless `strict`, also regression cases not known to be infeasible (a gate for challengers). The
    strict set is what can confirm a feasibility failure of an incumbent (and suspend it). An advisory case
    (fora.feasibility) is never required."""
    return {c.name for c in cases if not feasibility.advisory(c) and (
        c.kind == PUBLIC or (c.expected or {}).get("feasible") is True
        or (not strict and c.kind == REGRESSION and (c.expected or {}).get("feasible") is not False))}


def gates(runs: list[Report], cases: list[Case], *, known_feasible: set[str], sealed: set[str], policy: Policy,
          margin: bool = True, stage: str = "", direction: str | None = None) -> list[str]:
    """Hard gates, feasibility first. A case counts as failed when any measured run of it failed. With
    `direction`, an answer the checker accepts but whose decisions are empty or near-empty, far below a known
    feasible solution of the case (fora.feasibility), fails the gate too: it scores like no answer. Advisory cases
    are no gate."""
    advice = {c.name for c in cases if feasibility.advisory(c)}
    by_case = {n: rows for n, rows in rows_by_case(runs).items() if n not in advice}
    meta = {c.name: c for c in cases}
    known_feasible = set(known_feasible) | {c.name for c in cases if (c.expected or {}).get("feasible") is True}
    failed = {name for name, rows in by_case.items() if any(measured(r) and not r.ok for r in rows)}
    public = sorted(n for n in failed if (meta.get(n) and meta[n].kind == PUBLIC))
    unknown = {c.name for c in cases if c.kind in (TRAIN, VALIDATION, ADV_VALIDATION, STRESS)
               and (c.expected or {}).get("feasible") is not True and c.name not in known_feasible}
    known = sorted(n for n in failed if n in known_feasible and n not in public)
    missing = sorted(n for n in failed if n not in unknown and n not in public
                     and any(r.status in MISSING for r in by_case[n] if measured(r)))
    flaky = sorted(n for n, rows in by_case.items()
                   if len([r for r in rows if measured(r)]) > 1 and len({r.ok for r in rows if measured(r)}) > 1)
    suffix = f" {stage}" if stage else ""
    blockers = []
    if public:
        blockers.append(f"failed public cases {public}{suffix}")
    shown_known = [n for n in known if n not in sealed]
    if shown_known:
        blockers.append(f"failed known-feasible cases {shown_known}{suffix}")
    shown_missing = [n for n in missing if n not in sealed]
    if shown_missing:
        blockers.append(f"missing outputs {shown_missing}{suffix}")
    hidden = sorted({n for n in known + missing if n in sealed})
    if hidden:
        blockers.append(f"failed {len(hidden)} sealed known-feasible case(s){suffix}")
    if direction is not None:
        empty = [n for n in feasibility_failures(runs, cases, known_feasible=known_feasible, direction=direction)
                 if n not in failed]
        if empty:
            blockers.append(f"empty decisions on known-feasible cases {alias(empty, sealed)}{suffix}")
    if flaky:
        blockers.append(f"inconsistent across repeated runs (feasible in some, not in others): {alias(flaky, sealed)}")
    if margin:
        shares = [min(r.seconds / r.limit, 1.0) for rows in by_case.values() for r in rows
                  if measured(r) and r.ok and r.limit]
        if shares and 1.0 - max(shares) < policy.min_margin:
            blockers.append(f"runtime margin {100 * (1 - max(shares)):.1f}% of the limit, below "
                            f"{100 * policy.min_margin:.0f}%")
    return blockers


# -------------------------------------------------------------------------------------------- deciding


def screen_verdict(challenger: Report, anchor: Report, cases: list[Case], *, known_feasible: set[str],
                   direction: str, policy: Policy) -> dict:
    """Stage 1 at reduced limits on development cases. Scores are paired: the anchor's screen objective is each
    case's reference (anchor = 1). Out when a gate fails (a case the anchor solved counts as known feasible) or
    the paired mean is below 1 - screen_tolerance. A screen never promotes."""
    solved = {r.case for r in anchor.results if r.ok}
    blockers = gates([challenger], cases, known_feasible=set(known_feasible) | solved, sealed=set(), policy=policy,
                     margin=False, stage="(screen at reduced limits)")
    refs = anchor_objectives([anchor])

    def paired(report: Report) -> float:
        rows = [r for r in report.results if measured(r) and r.case in {c.name for c in cases}]
        return sum(case_score(r, refs.get(r.case), direction) for r in rows) / len(rows) if rows else 0.0

    mine, theirs = paired(challenger), paired(anchor)
    passed = not blockers and mine >= theirs - policy.screen_tolerance
    if blockers:
        why = "screened out: " + "; ".join(blockers)
    elif not passed:
        why = (f"screened out: paired score {mine:.4f} vs incumbent {theirs:.4f} at reduced limits "
               f"(more than {policy.screen_tolerance} below)")
    else:
        why = f"screen passed: paired score {mine:.4f} vs incumbent {theirs:.4f}"
    return {"passed": passed, "why": why, "blockers": blockers, "mean": round(mine, 6), "anchor_mean": round(theirs, 6),
            "cases": [{"name": c.name, "limit": c.time_limit} for c in cases]}


def judge(challenger: dict, incumbent: dict, policy: Policy, sealed: set[str] = frozenset()) -> dict:
    """Would `challenger` replace the eligible `incumbent`? Both are profile() results on the same evidence
    (plus "blockers" for the challenger). Returns {"accept", "why", "gain", "required", "noise", "worst_case"}
    where gain/required/noise hold the ordinary ("V") and combined ("Q") values."""
    applied = challenger.get("weights_applied") or incumbent.get("weights_applied") or {}
    noise_g = {g: max(challenger["noise"].get(g, 0.0), incumbent["noise"].get(g, 0.0)) for g in (ORDINARY, ADVERSARIAL)}
    noise = {"V": round(noise_g[ORDINARY], 6),
             "Q": round(sum(applied.get(g, 0.0) * noise_g[g] for g in noise_g), 6)}
    has_v = challenger.get("V") is not None and incumbent.get("V") is not None
    gain = {"V": round(challenger["V"] - incumbent["V"], 6) if has_v else None,
            "Q": round(challenger["Q"] - incumbent["Q"], 6)}
    required = {"V": round(max(policy.min_gain, noise["V"]), 6), "Q": round(max(policy.min_gain, noise["Q"]), 6)}
    out = {"gain": gain, "required": required, "noise": noise, "accept": False, "worst_case": None}
    if challenger.get("blockers"):
        return out | {"why": "blocked: " + "; ".join(challenger["blockers"])}
    if not has_v:  # plan task 8: a replacement needs the ordinary gain, never the combined gain alone
        return out | {"why": "no ordinary validation evidence on both sides: the ordinary gain a replacement requires "
                             "cannot be established"}
    missing = unrepeated({"challenger": challenger, "incumbent": incumbent})
    if missing:  # plan task 8: never zero uncertainty
        return out | {"why": _unrepeated_why(missing), "evidence": INSUFFICIENT}
    worst = None
    for name, mine in challenger["per_case"].items():
        theirs = incumbent["per_case"].get(name) or {}
        if "score" not in mine or "score" not in theirs or (policy.advisory and mine.get("group") == ADVERSARIAL):
            continue
        spread = max(float(e.get("range") or 0.0) for e in (mine, theirs)) if policy.advisory else 0.0
        allowed = max(policy.worst_drop, spread)  # what either solver varies by itself on this case is no regression
        drop = theirs["score"] - mine["score"]
        if policy.matched and mine.get("matched") is not None and theirs.get("matched") is not None:
            # A bad regression can be invisible when both solutions saturated the weak witness at 2.
            if theirs["matched"] - mine["matched"] > max(drop, allowed):
                mine, theirs = {"score": mine["matched"]}, {"score": theirs["matched"]}
                drop = theirs["score"] - mine["score"]
        if drop > allowed and (worst is None or drop > worst[1]):
            worst = (name, drop, mine["score"], theirs["score"], allowed)
    if worst is not None:
        out["worst_case"] = alias([worst[0]], set(sealed))[0]
        return out | {"why": f"worst-case regression on {out['worst_case']}: score {worst[2]:.4f} vs incumbent "
                             f"{worst[3]:.4f} (drop {worst[1]:.4f} > {worst[4]:g})"}
    short = []
    if gain["V"] <= required["V"]:
        short.append(f"ordinary gain {gain['V']:.6f} <= required {required['V']:.6f}"
                     + (f" (noise {noise['V']:.6f})" if noise["V"] > policy.min_gain else ""))
    if gain["Q"] <= required["Q"]:
        short.append(f"combined gain {gain['Q']:.6f} <= required {required['Q']:.6f}"
                     + (f" (noise {noise['Q']:.6f})" if noise["Q"] > policy.min_gain else ""))
    if short:
        detail = "; ".join(short)
        noisy = noise["V"] > policy.min_gain or noise["Q"] > policy.min_gain
        return out | {"why": f"no reproducible gain: Q {challenger['Q']:.6f} vs incumbent {incumbent['Q']:.6f}, "
                             f"V {challenger.get('V')} vs {incumbent.get('V')}: {detail}"
                             + (" (run-to-run noise)" if noisy else "")}
    return out | {"accept": True, "why": (
        f"Q {challenger['Q']:.6f} vs incumbent {incumbent['Q']:.6f} (gain {gain['Q']:.6f} > {required['Q']:.6f}); "
        f"V {challenger.get('V')} vs {incumbent.get('V')}"
        + (f" (gain {gain['V']:.6f} > {required['V']:.6f})" if has_v else "")
        + f"; worst case {challenger['worst']:.4f} vs {incumbent['worst']:.4f}; runtime margin "
          f"{100 * challenger['margin']:.0f}% vs {100 * incumbent['margin']:.0f}%")}


QUALITY_REGRESSION = "quality_regression"  # the flag (and its marker in registry notes) of against_reference


def reference_profile(name: str, cases: list[Case], run: Callable, *, plan_: dict, direction: str, policy: Policy,
                      seeded: bool = False, label: str = "reference") -> dict:
    """A NON-COMPETING reference measured on a decision's scored cases (plan_["scored"]: the ordinary and adversarial
    validation cases with their fixed references; never a gate case), under the decision's repeat schedule (the same
    repeat subset, rounds and seeds), limits and retries, in a measurement of its OWN: nothing of the contenders'
    measurement (their matched attempts, retries, gates, ranking) changes, and a row the reference could not measure
    never reruns or holds them. `run` is the decision's runner. Returns {"profile": profile() on `plan_`,
    "incomplete": [[round, case], ...], "retried": [...]}."""
    scored = set(plan_["scored"])
    batch = [c for c in cases if c.name in scored]
    repeat = [c for c in plan_["repeat"] if c.name in scored]
    found = measure([name], batch, repeat, run, rounds=policy.repeats if repeat else 0, retries=policy.retries,
                    seeded={name: seeded}, label=label)
    return {"profile": profile(found["runs"][name], batch, plan_, direction, policy, observed=found["observed"][name]),
            "incomplete": found["incomplete"], "retried": found["retried"]}


INSUFFICIENT = "insufficient evidence"  # a quality comparison on scored sets that differ or are incomplete


def scored_gaps(prof: dict) -> list[str]:
    """The scored cases of a profile without a complete measurement: no measured matched attempt, or a round of the
    repeat schedule left unmeasured after the retries."""
    return sorted(n for n, e in (prof.get("per_case") or {}).items() if "score" not in e or e.get("unmeasured"))


def matched_sets(mine: dict, theirs: dict) -> dict:
    """Whether two profiles can be compared on quality (plan task 5): the identical scored set (the same cases, hence
    the same references; the decision's plan already holds below its minimum counts) and each case measured
    completely by both under the same repeat schedule (the same number of measured runs). Returns {"complete": bool,
    "missing": {"contender": [...], "reference": [...]}, "why": str}."""
    a, b = mine.get("per_case") or {}, theirs.get("per_case") or {}
    missing = {"contender": sorted(set(scored_gaps(mine)) | (set(b) - set(a))),
               "reference": sorted(set(scored_gaps(theirs)) | (set(a) - set(b)))}
    schedule = sorted(n for n in set(a) & set(b) if n not in missing["contender"] and n not in missing["reference"]
                      and a[n].get("runs") != b[n].get("runs"))
    noise = unrepeated({"contender": mine, "reference": theirs})
    why = "; ".join([*(f"no complete measurement of {len(v)} scored case(s) by the {k}"
                       for k, v in missing.items() if v),
                     *([f"different repeat schedules on {len(schedule)} case(s)"] if schedule else []),
                     *([_unrepeated_why(noise)] if noise else [])])
    return {"complete": not why, "missing": missing, "why": why}


def against_reference(challenger: dict, reference: dict, policy: Policy, sealed: set[str] = frozenset()) -> dict:
    """A contender's scores against a NON-COMPETING reference measured on the same scored cases (fora.paired: the
    pinned incumbent suspended during the run, which can never win, be released or gate anyone). The gain, noise and
    required margins are judge()'s, computed exactly as for an eligible incumbent, but nothing here ranks, gates or
    accepts: the result is evidence only. Returns {"V", "Q", "A", "reference_V", "reference_Q", "reference_A", "gain",
    "required", "noise", QUALITY_REGRESSION, "evidence", "missing"}: the flag is True when the contender is worse on
    ORDINARY validation by more than the margin a promotion would have to clear (ordinary gain < -required, i.e. the
    reference's V exceeds the contender's by more than max(min_gain, ordinary noise)).

    Plan task 5: the reference needs the same completeness as a contender. When the two scored sets differ, or a case
    lacks a complete measurement on either side after the retries (or the repeat schedules differ), nothing is
    compared: "evidence" is INSUFFICIENT, "missing" names the cases each side lacks (sealed names as a count), the
    gains are None and no quality warning is raised (never one built on unequal denominators). Else "evidence" is
    "complete"."""
    check = matched_sets(challenger, reference)
    missing = {k: alias(v, set(sealed)) for k, v in check["missing"].items()}
    if not check["complete"]:
        return {"V": challenger.get("V"), "Q": challenger.get("Q"), "A": challenger.get("A"), "reference_V": None,
                "reference_Q": None, "reference_A": None, "gain": None, "required": None, "noise": None,
                QUALITY_REGRESSION: False, "evidence": INSUFFICIENT, "missing": missing, "why": check["why"]}
    verdict = judge(dict(challenger, blockers=[]), reference, policy, sealed)
    gain, required = verdict["gain"], verdict["required"]
    worse = gain["V"] is not None and -gain["V"] > required["V"]
    return {"V": challenger.get("V"), "Q": challenger.get("Q"), "A": challenger.get("A"),
            "reference_V": reference.get("V"), "reference_Q": reference.get("Q"), "reference_A": reference.get("A"),
            "gain": gain, "required": required, "noise": verdict["noise"], QUALITY_REGRESSION: bool(worse),
            "evidence": "complete", "missing": missing}


def order(rows: list[dict], policy: Policy) -> list[dict]:
    """Use one scale for the entire comparison. Preserve the gain tolerance and worst-case tie break."""
    matched = policy.matched and all(r.get("matched_mean") is not None for r in rows)

    def key(row):
        return row["matched_mean"] if matched else row.get("Q", row.get("mean", 0.0))

    pool, ordered = sorted(rows, key=lambda r: -key(r)), []
    while pool:
        band = [r for r in pool if key(pool[0]) - key(r) <= max(policy.min_gain, 1e-12)]
        band.sort(key=lambda r: (-r.get("worst", 0.0), -r.get("margin", 0.0), -key(r)))
        ordered += band
        pool = [r for r in pool if r not in band]
    return ordered


def decide(profiles: dict[str, dict], blockers: dict[str, list[str]], *, incumbent: str | None, plan_: dict,
           policy: Policy, incomplete: list | None = None, incumbent_failures: list[str] | None = None,
           sealed: set[str] = frozenset()) -> dict:
    """The decision from measured evidence. Outcomes: HOLD (insufficient or incomplete evidence), PROMOTE (a
    challenger beats the eligible incumbent), KEEP (inconclusive or tie: the incumbent stays), FIRST (no eligible
    incumbent: the best contender passing every gate goes to C5 without claiming an improvement), UNRESOLVED (no
    eligible incumbent and nothing qualifies). Returns {"outcome", "winner", "ranking", "rows", "why", "suspend"}."""
    out = {"outcome": HOLD, "winner": None, "ranking": [], "rows": {}, "why": "", "suspend": None,
           "settings": policy.record()}
    # A confirmed feasibility failure of the incumbent (a measured failure on a case feasible independently of it)
    # is processed whether or not the quality ranking can finish (issue 06): the caller suspends the hash, records
    # the witness and invalidates stale packages even when the decision below holds. Infrastructure failures
    # (host sleep, an unavailable runner, a missing row, a checker error) never reach `incumbent_failures`.
    failed = list(incumbent_failures or [])
    if incumbent and failed:
        out["suspend"] = incumbent
    prefix = (f"incumbent {incumbent} failed required feasible cases {alias(failed, set(sealed))}: suspended; "
              if incumbent and failed else "")
    if plan_.get("hold"):
        return out | {"why": prefix + "hold: " + plan_["hold"]}
    if incomplete:
        shown = sorted({c for _, c in incomplete})
        return out | {"why": prefix + f"hold: incomplete measurement after {policy.retries} retry(ies) under identical "
                             f"limits (host sleep, an unavailable runner or a defective test the checker cannot judge): "
                             f"{alias(shown, set(sealed))}"}
    missing = unrepeated(profiles)
    if missing:  # plan task 8: the preselected repeats are part of the protocol; without them the noise is unknown
        return out | {"why": prefix + "hold: " + _unrepeated_why(missing), "evidence": "insufficient"}
    anchor = incumbent if incumbent in profiles and not failed else None
    rows = {}
    for name, prof in profiles.items():
        if name == incumbent:
            continue
        mine = prof | {"blockers": list(blockers.get(name) or [])}
        if anchor is not None:
            verdict = judge(mine, profiles[anchor], policy, sealed)
        elif mine["blockers"]:
            verdict = {"accept": False, "why": "blocked: " + "; ".join(mine["blockers"])}
        else:
            verdict = {"accept": True, "why": (f"passes every gate; Q {prof['Q']:.6f} against the fixed references "
                                               f"(no eligible incumbent: no improvement claimed)")}
        rows[name] = verdict | {"Q": prof["Q"], "V": prof.get("V"), "A": prof.get("A"), "worst": prof["worst"],
                                "margin": prof["margin"], "name": name}
        if policy.matched:
            rows[name].update(matched_mean=prof.get("matched_mean"))
            if verdict["accept"] and prof.get("matched_mean") is not None:
                rows[name]["why"] += f"; local matched mean {prof['matched_mean']:.6f}"
    qualified = order([r for r in rows.values() if r["accept"]], policy)
    ranking = [r["name"] for r in qualified]
    if anchor is not None:
        if not qualified:
            why = "incumbent kept: " + ("; ".join(f"{n}: {r['why']}" for n, r in rows.items()) or "no challenger")
            return out | {"outcome": KEEP, "rows": rows, "why": why}
        return out | {"outcome": PROMOTE, "winner": ranking[0], "ranking": ranking, "rows": rows,
                      "why": f"{ranking[0]}: {rows[ranking[0]]['why']}"}
    if not qualified:
        return out | {"outcome": UNRESOLVED, "rows": rows,
                      "why": prefix + "no eligible incumbent and no contender passes every gate: "
                             + ("; ".join(f"{n}: {r['why']}" for n, r in rows.items()) or "no contender")}
    return out | {"outcome": FIRST, "winner": ranking[0], "ranking": ranking, "rows": rows,
                  "why": prefix + f"{ranking[0]}: {rows[ranking[0]]['why']}"}


# ------------------------------------------------------------------------------------- generalization report


def case_family(case: Case) -> str:
    """The family of a scored case for the generalization report (issue 16): related cases whose results could
    carry a gain together. An explicit expected["family"]; else the knob template of a generated case (the `k<i>`
    of its name: the same [data] knob setting, across suites and tracks); else its suite; else its group alone.
    Always prefixed by the validation group. Never a case name (sealed names stay out of shared records)."""
    expected = case.expected or {}
    prefix = group(case) or case.kind
    if isinstance(expected.get("family"), str) and expected["family"].strip():
        return f"{prefix}/{expected['family'].strip()}"
    found = re.search(r"(?:^|[-_/])k(\d+)(?=[-_]|$)", case.name)
    if found:
        return f"{prefix}/template k{found.group(1)}"
    if expected.get("suite_id"):
        return f"{prefix}/suite {expected['suite_id']}"
    return prefix


SCALE_BANDS = ((0.25, "small"), (0.75, "medium"), (1.0, "large"))  # size level (fora.instances: 1 = SIZE_MAX)


def case_scale(case: Case) -> str:
    """The scale of a scored case for the report (plan task 8), prefixed by its validation group: an explicit
    expected["scale"] or ["tier"] (e.g. medium, large, near-failure, extreme); else its generator's size level
    (expected["size_level"], or the "size" of expected["levels"] or ["knobs"]; fora.suites.freeze records it):
    below 0.25 small, below 0.75 medium, up to 1 (the statement's largest realistic instance) large, above extreme;
    else "unlabelled". Never a case name."""
    expected = case.expected or {}
    prefix = group(case) or case.kind
    for key in ("scale", "tier"):
        if isinstance(expected.get(key), str) and expected[key].strip():
            return f"{prefix}/{expected[key].strip()}"
    level = expected.get("size_level")
    for key in ("levels", "knobs"):
        if level is None and isinstance(expected.get(key), dict):
            level = expected[key].get("size")
    if isinstance(level, (int, float)) and not isinstance(level, bool) and math.isfinite(float(level)):
        label = next((name for top, name in SCALE_BANDS if float(level) < top or (top == 1.0 and float(level) <= top)),
                     "extreme")
        return f"{prefix}/{label}"
    return f"{prefix}/unlabelled"


def _breakdown(prof: dict, label: dict[str, str]) -> dict:
    """{label: {"cases", "mean"}} of a profile's measured scored cases grouped by `label` (case name -> label)."""
    out: dict[str, list[float]] = {}
    for n, e in (prof.get("per_case") or {}).items():
        if "score" in e and n in label:
            out.setdefault(label[n], []).append(float(e["score"]))
    return {k: {"cases": len(v), "mean": round(sum(v) / len(v), 6)} for k, v in sorted(out.items())}


def _reduced(prof: dict, keep: set[str], policy: Policy) -> dict:
    """A profile restricted to the scored cases in `keep`: group means, noise, Q and worst case recomputed."""
    per_case = {n: e for n, e in prof["per_case"].items() if n in keep}
    means, noise, repeated = _group_stats(per_case)
    combined, applied = combine(means, policy.weights)
    values = [e["score"] for e in per_case.values() if "score" in e]
    matched = [e["matched"] for e in per_case.values() if "matched" in e]
    if policy.matched:
        prof = prof | {"matched_mean": round(sum(matched) / len(matched), 8)
                       if matched and len(matched) == len(per_case) else None}
    return prof | {"per_case": per_case, "Q": round(combined, 6), "weights_applied": applied,
                   **({"repeated": repeated} if isinstance(prof.get("repeated"), dict) else {}),
                   "V": None if means[ORDINARY] is None else round(means[ORDINARY], 6),
                   "A": None if means[ADVERSARIAL] is None else round(means[ADVERSARIAL], 6),
                   "noise": {g: round(v, 6) for g, v in noise.items()},
                   "worst": round(min(values), 6) if values else 0.0}


def _reduced_plan(plan_: dict, keep: set[str], policy: Policy) -> dict:
    """The plan restricted to the scored cases in `keep`, its minimum counts and references rechecked exactly as
    plan() checks them (issue 16): below either minimum, or a kept case without a finite reference, it holds."""
    refs = plan_.get("references") or {}
    groups = plan_.get("groups") or {}
    scored = [n for n in plan_.get("scored") or [] if n in keep]
    unreferenced = sorted(n for n in scored if not (isinstance(refs.get(n), (int, float)) and not isinstance(
        refs.get(n), bool) and math.isfinite(float(refs[n]))))
    scored = [n for n in scored if n not in unreferenced]
    counts = {g: sum(1 for n in scored if groups.get(n) == g) for g in (ORDINARY, ADVERSARIAL)}
    hold = []
    for g, needed in ((ORDINARY, policy.min_ordinary), (ADVERSARIAL, policy.min_adversarial)):
        if counts[g] < needed:
            hold.append(f"insufficient independent cases: {counts[g]} {g} validation case(s) with a verified "
                        f"reference, {needed} required")
    if not scored and not hold:
        hold.append("no scored validation case")
    if unreferenced:
        hold.append(f"{len(unreferenced)} kept case(s) without a verified reference")
    return plan_ | {"scored": scored, "counts": counts, "hold": "; ".join(hold) or None,
                    "references": {n: refs[n] for n in scored}, "groups": {n: groups.get(n) for n in scored}}


def _evidence(plan_: dict, incomplete, decision: dict | None = None) -> str:
    """How complete a decision's evidence is: "insufficient" (below a minimum count or without references: the plan
    holds; or, plan task 8, a group without a repeated case: unknown noise), "incomplete" (a measurement still missing
    after the retries) or "complete"."""
    if plan_.get("hold") or (decision or {}).get("evidence") == "insufficient":
        return "insufficient"
    return "incomplete" if incomplete else "complete"


def _verdict(decision: dict, name: str) -> tuple[bool, str, str]:
    """(accepted, verdict, why) of one challenger under a FULL decision (issue 16): accepted only when the decision
    itself did not hold and its row qualifies (eligibility, every blocker and the acceptance rule)."""
    row = (decision.get("rows") or {}).get(name) or {}
    if decision.get("outcome") == HOLD:
        evidence = decision.get("evidence") or "insufficient"
        return False, ("hold: insufficient evidence" if evidence == "insufficient" else
                       "hold: incomplete measurement" if evidence == "incomplete" else "hold"), str(decision.get("why") or "")
    accepted = bool(row.get("accept"))
    return accepted, "accepted" if accepted else "not accepted", str(row.get("why") or decision.get("why") or "")


def generalization(profiles: dict[str, dict], cases: list[Case], plan_: dict, policy: Policy, *,
                   incumbent: str | None, blockers: dict[str, list[str]] | None = None,
                   sealed: set[str] = frozenset(), decision: dict | None = None, incomplete: list | None = None,
                   suspended: str | None = None, incumbent_failures: list[str] | None = None) -> dict:
    """The comparison report of issue 16, for every comparison: per-group scores of every contender; per
    challenger the contribution of each case family to its gain (against the eligible incumbent, else against the
    fixed references: score 1), the largest contributing family, and the result with that family removed; repeat
    variability (noise per group and the score range of each repeated case). Portal scores are never an input; they
    stay retrospective.

    The report agrees with the decision (issue 16). "decision" holds the full decision's outcome and how complete its
    evidence is ("complete", "insufficient": below a minimum count, "incomplete": a measurement missing after the
    retries). A challenger's "accepted" and "verdict" come from that full decision (evidence completeness,
    eligibility, every blocker), never from the bare quality rule: a held comparison reports a hold everywhere. The
    result without the largest family is a decision of its own on the remaining cases: the minimum counts (3
    ordinary, 2 adversarial by default) and references are rechecked, the blockers and incomplete measurements of the
    full comparison still apply, and a reduced suite below a minimum reports "insufficient" evidence, never a gain.
    Score differences ("gain_Q", "contributions", "gain") are descriptive only; promotion is decided by
    fora.selection.decide alone (the 70/30 weights, the minimum case counts and the zero weight of public,
    training, regression and disclosed cases stay the protections). `incumbent` is the eligible anchor (None
    without one); `suspended` names an incumbent removed by its confirmed failures `incumbent_failures` (it never
    ranks)."""
    blockers = dict(blockers or {})
    holder = incumbent or suspended  # the name decide() skips (an anchor, or a suspended incumbent)
    failed = (list(incumbent_failures or []) or ["a required feasible case"]) if suspended and not incumbent else None
    if decision is None:
        decision = decide(profiles, blockers, incumbent=holder, plan_=plan_, policy=policy, incomplete=incomplete,
                          incumbent_failures=failed, sealed=set(sealed))
    decision = decision | {"evidence": _evidence(plan_, incomplete, decision)}
    meta = {c.name: c for c in cases}
    family = {n: case_family(meta[n]) for n in plan_.get("scored") or [] if n in meta}
    scale = {n: case_scale(meta[n]) for n in plan_.get("scored") or [] if n in meta}
    counts: dict[str, int] = {}
    for f in family.values():
        counts[f] = counts.get(f, 0) + 1
    scales: dict[str, int] = {}
    for f in scale.values():
        scales[f] = scales.get(f, 0) + 1
    out: dict = {"families": counts, "scales": scales, "groups": {}, "repeat_variability": {}, "challengers": {},
                 "by_scale": {n: _breakdown(prof, scale) for n, prof in profiles.items()},
                 "by_family": {n: _breakdown(prof, family) for n, prof in profiles.items()},
                 "baseline": "incumbent" if incumbent in profiles else "fixed references (score 1)",
                 "portal": "not an input (retrospective reporting only)",
                 "decision": {"outcome": decision.get("outcome"), "evidence": decision["evidence"],
                              "why": str(decision.get("why") or "")[:600]},
                 "promotion": "decided by the full decision alone; gains and contributions are descriptive"}
    if policy.matched:
        out["local_signal"] = transfer.signal(profiles, policy.min_gain)
    labels: dict[str, str] = {}
    seen: dict[str, int] = {}
    for n in plan_.get("scored") or []:  # sealed names never leave: such a case is named by its family and a number
        f = family.get(n, "case")
        seen[f] = seen.get(f, 0) + 1
        labels[n] = n if n not in sealed else f"{f} #{seen[f]}"
    repeated = {c.name if isinstance(c, Case) else str(c) for c in plan_.get("repeat") or []}
    for name, prof in profiles.items():
        out["groups"][name] = {"V": prof.get("V"), "A": prof.get("A"), "Q": prof.get("Q"),
                               "cases": {g: sum(1 for e in prof["per_case"].values() if e["group"] == g and "score" in e)
                                         for g in (ORDINARY, ADVERSARIAL)}}
        out["repeat_variability"][name] = {
            "noise": prof.get("noise"), "spread": prof.get("spread"), "repeated": prof.get("repeated"),
            "cases": {labels.get(n, n): {"runs": e.get("runs"), "range": round(e.get("range", 0.0), 6),
                                         "scores": e.get("scores")}
                      for n, e in prof["per_case"].items() if n in repeated and "score" in e}}
    anchor = profiles.get(incumbent) if incumbent in profiles else None
    hidden = sorted(set(sealed), key=len, reverse=True)

    def shown(text: str) -> str:  # sealed names never leave, whatever text a rule wrote
        for n in hidden:
            text = text.replace(n, "a sealed case")
        return text[:600]

    out["decision"]["why"] = shown(out["decision"]["why"])
    for name, prof in profiles.items():
        if name in (incumbent, holder):
            continue
        accepted, verdict_, why = _verdict(decision, name)
        applied = prof.get("weights_applied") or {}
        sizes = {g: sum(1 for e in prof["per_case"].values() if e["group"] == g and "score" in e)
                 for g in (ORDINARY, ADVERSARIAL)}
        contribution: dict[str, float] = {}
        for n, e in prof["per_case"].items():
            if "score" not in e or not sizes.get(e["group"]):
                continue
            base = ((anchor or {}).get("per_case", {}).get(n) or {}).get("score") if anchor is not None else 1.0
            if base is None:
                continue
            f = family.get(n, e["group"])
            contribution[f] = contribution.get(f, 0.0) + applied.get(e["group"], 0.0) / sizes[e["group"]] * (e["score"] - base)
        gain = round(prof["Q"] - anchor["Q"], 6) if anchor is not None else round(prof["Q"] - 1.0, 6)
        entry = {"gain_Q": gain, "contributions": {f: round(v, 6) for f, v in sorted(contribution.items())},
                 "accepted": accepted, "verdict": verdict_, "why": shown(why)}
        positive = {f: v for f, v in contribution.items() if v > 0}
        if contribution:  # the family that carries most of the gain; without a positive one, the largest effect
            largest = (max(positive, key=lambda f: (positive[f], f)) if positive
                       else max(contribution, key=lambda f: (abs(contribution[f]), f)))
            entry["largest_family"] = {"family": largest, "contribution": round(contribution[largest], 6),
                                       "share_of_gain": round(contribution[largest] / gain, 4) if gain else None,
                                       "cases": counts.get(largest, 0)}
            keep = {n for n in prof["per_case"] if family.get(n) != largest}
            mine = _reduced(prof, keep, policy)
            without = {"V": mine.get("V"), "A": mine.get("A"), "Q": mine.get("Q"),
                       "cases": {g: sum(1 for e in mine["per_case"].values() if e["group"] == g and "score" in e)
                                 for g in (ORDINARY, ADVERSARIAL)}}
            # the reduced suite decided again (issue 16): minimum counts and references rechecked, the full
            # comparison's blockers and incomplete measurements still apply, the same incumbent rule
            reduced_plan = _reduced_plan(plan_, keep, policy)
            pair = {name: mine} | ({holder: _reduced(profiles[holder], keep, policy)} if holder in profiles else {})
            again = decide(pair, {name: list(blockers.get(name) or [])}, incumbent=holder, plan_=reduced_plan,
                           policy=policy, incomplete=incomplete, incumbent_failures=failed if holder != incumbent
                           else None, sealed=set(sealed))
            again = again | {"evidence": _evidence(reduced_plan, incomplete, again)}
            kept_accept, _, kept_why = _verdict(again, name)
            if anchor is not None:  # descriptive only: the score difference on the remaining cases
                theirs = _reduced(anchor, keep, policy)
                described = judge(mine | {"blockers": list(blockers.get(name) or [])}, theirs, policy, sealed)
                without |= {"gain": described["gain"], "required": described["required"]}
            else:
                without |= {"gain_Q": round(mine["Q"] - 1.0, 6)}
            without |= {"accept": kept_accept, "outcome": again.get("outcome"), "evidence": again["evidence"],
                        "why": shown(kept_why)}
            entry["depends_on_largest_family"] = bool(accepted and not kept_accept)
            entry["without_largest_family"] = without
        out["challengers"][name] = entry
    return out


def head_to_head(names: list[str], cases: list[Case], run: Callable, *, incumbent: str | None, direction: str,
                 policy: Policy, known_feasible: set[str] = frozenset(), sealed: set[str] = frozenset(),
                 seeded: dict[str, bool] | None = None, extra_blockers: dict[str, list[str]] | None = None,
                 rounds: int | None = None, label: str = "compare", shas: dict[str, str] | None = None,
                 protocol: str | None = None) -> dict:
    """The whole comparison rule (module docstring) for contenders `names` (the incumbent among them, or None).
    `run(name, cases, label, seed)` -> Report. Nothing runs when the plan holds. Returns decide()'s result plus
    "plan", "runs", "profiles", "blockers", "measurement" and "incumbent_failures"."""
    plan_ = plan(cases, policy)
    base = {"plan": plan_, "runs": {}, "observed": {}, "profiles": {}, "blockers": {}, "measurement": {},
            "incumbent_failures": [], "report": None}
    if plan_["hold"]:
        held = decide({}, {}, incumbent=incumbent, plan_=plan_, policy=policy)
        return held | base | {"report": generalization({}, cases, plan_, policy, incumbent=None, decision=held,
                                                       sealed=set(sealed))}  # issue 16: insufficient, said so
    from fora import fallback

    rounds = policy.repeats if rounds is None else rounds
    # Capture the actual contenders and inputs before any solver runs. The pool can change before designation.
    shas = dict(shas or {})
    settings = {"policy": policy.record(), "rounds": rounds if plan_["repeat"] else 0, "protocol": protocol,
                "seeded": sorted(n for n, s in (seeded or {}).items() if s), "label": label, "shas": shas}
    frozen = fallback.evidence_signature(cases, settings) if shas and protocol else None
    measurement = measure(list(names), cases, plan_["repeat"], run, rounds=rounds if plan_["repeat"] else 0,
                       retries=policy.retries, seeded=seeded, label=label)
    runs = measurement["runs"]  # matched attempts: quality
    observed = measurement["observed"]  # every attempt: failures (a retry never erases a measured failure)
    required = required_feasible(cases) | set(known_feasible)
    failures = []
    if incumbent in observed:  # the incumbent's own feasibility: only cases feasible independently of it
        own = {c.name for c in cases if c.kind == PUBLIC} if policy.advisory else required_feasible(cases, strict=True)
        failures = sorted(set(feasibility_failures(observed[incumbent], cases, known_feasible=own, direction=direction))
                          | {r.case for rep in observed[incumbent] for r in rep.results
                             if measured(r) and not r.ok and r.case in own})
    solved = set()
    if incumbent in observed and not failures:  # a case the incumbent solves is feasible: a challenger failing it is blocked
        solved = {r.case for rep in observed[incumbent] for r in rep.results if r.ok}
    blockers = {n: ([] if n == incumbent else gates(observed[n], cases, known_feasible=required | solved,
                                                     sealed=set(sealed), policy=policy, direction=direction))
                + list((extra_blockers or {}).get(n) or []) for n in names}
    profiles = {n: profile(runs[n], cases, plan_, direction, policy, observed=observed[n]) for n in names}
    if policy.matched:
        transfer.attach(profiles, direction)
    decision = decide(profiles, blockers, incumbent=incumbent, plan_=plan_, policy=policy,
                      incomplete=measurement["incomplete"], incumbent_failures=failures, sealed=set(sealed))
    if decision["outcome"] == UNRESOLVED and runs:  # decision 3: never unresolved while a contender ran
        signature = fallback.evidence_signature(cases, settings)
        gate_digest = fallback.gate_signature(cases, policy, protocol) if frozen == signature else None
        ranked = [r for r in fallback.from_decision({"runs": observed, "profiles": profiles}, cases,
                                                    direction=direction, known_feasible=required, sealed=set(sealed),
                                                    shas=shas, signature=signature, gates=gate_digest)]
        best = ranked[0]
        decision = decision | {"outcome": FALLBACK, "winner": best["name"], "fallback": ranked,
                               "why": f"{decision['why']}; FALLBACK: {best['name']} ({best['tier']}: "
                                      + ("; ".join(best["unresolved"]) or "no unresolved failure") + ")"}
    shown = set(sealed)
    attempts = [a | {"case": "a sealed case" if a["case"] in shown else a["case"]} for a in measurement["attempts"]]
    superseded = [a | {"case": "a sealed case" if a["case"] in shown else a["case"]} for a in measurement["superseded"]]
    infra: dict[str, int] = {}
    for a in measurement["attempts"]:
        if a["cause"] == INFRASTRUCTURE:
            infra[a["detail"]] = infra.get(a["detail"], 0) + 1
    report = generalization(profiles, cases, plan_, policy, incumbent=incumbent if incumbent in profiles and not failures
                            else None, blockers=blockers, sealed=set(sealed), decision=decision,
                            incomplete=measurement["incomplete"],  # issue 16: the report agrees with the decision
                            suspended=incumbent if incumbent in profiles and failures else None,
                            incumbent_failures=failures)
    return decision | {"plan": plan_, "runs": runs, "observed": observed, "profiles": profiles, "blockers": blockers,
                       "incumbent_failures": failures, "report": report,
                       "measurement": {k: measurement[k] for k in ("order", "retried", "incomplete")}
                       | {"attempts": attempts, "superseded": superseded, "infrastructure": infra}}


def record(decision: dict, *, kind: str, contenders: dict[str, str], incumbent: str | None, cases: list[Case],
           digests: dict[str, str], extra: dict | None = None) -> dict:
    """The decision record kept in state.json "decisions" (read by the suite store to retire used suites):
    {"id", "kind": "promotion"|"release"|"cross", "time", "contenders": [hashes], "cases": [{"name", "kind",
    "hash"}], "suite_ids", "outcome", "why", "settings", ...}. `contenders`: name -> solver sha256 (the incumbent
    among them under its name `incumbent`); `digests`: case name -> content sha256."""
    listed = sorted({str((c.expected or {}).get("suite_id")) for c in cases if (c.expected or {}).get("suite_id")})
    suites = listed if decision.get("runs") else []  # a suite nobody ran is not used up (fora.suites retires listed ones)
    stamp = round(time.time(), 3)
    return {"id": f"{kind}-{int(stamp * 1000)}", "kind": kind, "time": stamp,
            "contenders": [contenders[n] for n in contenders], "names": dict(contenders),
            "incumbent": contenders.get(incumbent) if incumbent else None,
            "cases": [{"name": c.name, "kind": c.kind, "group": group(c), **({"hash": digests[c.name]} if digests.get(c.name) else {})}
                      for c in cases],
            "suite_ids": suites, "suites_not_run": [] if suites else listed, "outcome": decision.get("outcome"),
            "winner": contenders.get(decision.get("winner") or ""),
            "why": str(decision.get("why") or "")[:2000],
            "excluded": (decision.get("plan") or {}).get("excluded") or {},
            "references": (decision.get("plan") or {}).get("references") or {},
            "repeat": [c.name for c in (decision.get("plan") or {}).get("repeat") or []],
            "scores": {contenders.get(n, n): {k: p.get(k) for k in (
                "Q", "V", "A", "worst", "margin", "noise", "unmeasured", "matched_mean") if k in p}
                       for n, p in (decision.get("profiles") or {}).items()},
            "suspend": contenders.get(decision.get("suspend") or ""),
            "report": _named_report(decision.get("report"), contenders),
            "settings": decision.get("settings") or {}} | (extra or {})


def _named_report(report: dict | None, contenders: dict[str, str]) -> dict | None:
    """The generalization report with each contender also named by its solver hash (decision records list hashes)."""
    if not report:
        return None
    return report | {"hashes": {n: contenders.get(n) for n in report.get("groups") or {}}}
