"""Feasibility-first failure classes (improvements 6 and 14). Standard library only. Owner: five-repair.

A run's FAILURE CLASS refines the engine status with what the answer contains:

  empty        the solver answered, but its decisions are empty (every decision field empty, null, zero or
               false) or near-empty (fewer than NEAR_EMPTY of the decision entries of a known feasible
               solution of the same instance), and either the published checker rejected the answer or the
               instance is known feasible and the answer scores below 1 - gap against that solution; or
               (plan task 4) the decisions are EMPTY on a known-feasible case whose witness decides at least
               one entry (positive demand): a silent empty sentinel (a minimization answer that merely claims
               objective 0 would otherwise score 2). The one exception: the PUBLISHED checker accepted the empty
               decisions and its own objective is at least as good as the witness's. Doing nothing is then a valid
               and good plan (StockSim), not a sentinel. This is
               the signature of a construction that failed and gave up; it is reported apart from
               "infeasible" because the fix is a feasibility-first construction, not a model correction.
  infeasible   the published checker rejects a non-empty answer
  crash, timeout, memory, no_output, invalid_json, too_large
               no usable answer (the engine statuses)
  checker_error the published checker failed (not counted as a solver failure)
  gap          feasible and non-empty, but more than `gap` worse than the known solution (quality only)

FEASIBILITY lists the classes that score 0 on a feasible instance; a defeat or failure of one of these
classes on a case with a planted witness is a blocking regression case by default (CONTRACTS.md).

ADVISORY cases (a combined run, [combined] extremes = "advisory"): an EXTREME case, one made to defeat a solver, is
measured, shown to the authors and scored where it is scored, but a failure on it alone never blocks, suspends or
removes a solver (docs/PROTECTION.md). advise() marks such a case in `expected`, so every gate reads one flag.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK, STRESS, TIMEOUT,
                        TOO_LARGE, score)

EMPTY = "empty"
GAP = "gap"
NO_ANSWER = (CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE)
FEASIBILITY = frozenset({EMPTY, INFEASIBLE, *NO_ANSWER})
NEAR_EMPTY = 0.05  # an answer with fewer decision entries than this share of a known solution's is near-empty
NEAR_EMPTY_MIN = 20  # ... judged only when the known solution has at least this many decision entries
DEFAULT_GAP = 0.10
META = ("objective_value",)  # solution fields that are not decisions


def _blank(value) -> bool:
    return value is None or value is False or value == "" or (isinstance(value, (int, float)) and value == 0)


def atoms(value) -> int:
    """Number of non-blank leaf entries of a decision structure (dict values, list elements, scalars)."""
    if isinstance(value, dict):
        return sum(atoms(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(atoms(v) for v in value)
    return 0 if _blank(value) else 1


def decision_atoms(solution) -> int | None:
    """Decision entries of a solution object (objective_value aside); None when it is not a JSON object."""
    if not isinstance(solution, dict):
        return None
    return atoms({k: v for k, v in solution.items() if k not in META})


def _load(path) -> object:
    if not path or not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def emptiness(solution_path, reference_path=None) -> dict:
    """{"atoms", "reference", "empty", "near_empty", "readable"} of a kept solution file. `reference_path` is
    a known feasible solution of the same instance (a planted witness): near-empty is judged against it."""
    data = _load(solution_path)
    found = decision_atoms(data)
    out = {"readable": found is not None, "atoms": found, "reference": None, "empty": False, "near_empty": False}
    if found is None:
        return out
    out["empty"] = found == 0
    reference = decision_atoms(_load(reference_path)) if reference_path else None
    out["reference"] = reference
    if reference and reference >= NEAR_EMPTY_MIN and found < NEAR_EMPTY * reference:
        out["near_empty"] = True
    return out


def witness_objective(expected: dict | None) -> float | None:
    expected = expected or {}
    value = expected.get("witness_objective")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    data = _load(expected.get("witness"))
    value = data.get("objective_value") if isinstance(data, dict) else None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def known_feasible(case) -> bool:
    return bool(case is not None and (case.expected or {}).get("feasible") is True)


def classify(result, case=None, *, direction: str = "minimize", gap: float = DEFAULT_GAP) -> dict:
    """{"class": None | EMPTY | INFEASIBLE | <no-answer status> | CHECKER_ERROR | GAP, "empty", "near_empty",
    "atoms", "reference", "score", "witness": bool}. None means a feasible, acceptable answer. Only a case
    with an accepted witness (expected feasible) can make a feasible answer a failure (empty or gap)."""
    expected = (case.expected or {}) if case is not None else {}
    witnessed = known_feasible(case)
    info = emptiness(result.solution, expected.get("witness")) if result.solution else \
        {"readable": False, "atoms": None, "reference": None, "empty": False, "near_empty": False}
    target = witness_objective(expected) if witnessed else None
    value = result.objective if result.objective is not None else None
    row = {"class": None, "empty": info["empty"], "near_empty": info["near_empty"], "atoms": info["atoms"],
           "reference": info["reference"], "witness": witnessed, "score": None}
    if result.status == OK and value is not None and target is not None:
        row["score"] = round(score(value, target, direction), 6)
    if result.status in NO_ANSWER:
        row["class"] = result.status
    elif result.status == INFEASIBLE:
        row["class"] = EMPTY if (info["empty"] or info["near_empty"]) else INFEASIBLE
    elif result.status == CHECKER_ERROR:
        row["class"] = CHECKER_ERROR
    elif result.status == OK:
        poor = row["score"] is not None and row["score"] < 1 - gap
        accepted = result.checked and row["score"] is not None and row["score"] >= 1  # by the published checker
        if info["empty"] and witnessed and (info["reference"] or 0) >= 1 and not accepted:
            row["class"] = EMPTY  # plan task 4: a silent empty sentinel where the witness decides something
        elif (info["empty"] or info["near_empty"]) and poor:
            row["class"] = EMPTY
        elif poor:
            row["class"] = GAP
    else:
        row["class"] = result.status
    return row


ADVISORY = "advisory"  # the flag in Case.expected


def extreme(case) -> bool:
    """A case made to defeat a solver rather than to resemble a hidden instance: a stress or adversarial validation
    case, an A6 defeat, or a regression case that came from an adversarial suite. Public, tiny and ordinary cases and a
    reviewer's reproduced counterexample never are."""
    expected = case.expected or {}
    return case.kind in (STRESS, ADV_VALIDATION) or bool(expected.get("defeat") or expected.get("a6_probe")) or \
        any(str(expected.get(k) or "").startswith("adv-") for k in ("disclosed_from", "suite_id"))


def advise(cases) -> list:
    """`cases` with every extreme one marked advisory."""
    return [replace(c, expected=dict(c.expected or {}) | {ADVISORY: True}) if extreme(c) and not advisory(c) else c
            for c in cases]


def advisory(case) -> bool:
    return bool(case is not None and (case.expected or {}).get(ADVISORY))


def blocks(case) -> bool:
    """May a feasibility failure on this case block a solver? A known-feasible case that is not advisory."""
    return known_feasible(case) and not advisory(case)


def is_feasibility_failure(klass: str | None) -> bool:
    return klass in FEASIBILITY


def describe(klass: str | None) -> str:
    return {EMPTY: "empty or near-empty decisions", INFEASIBLE: "rejected by the published checker",
            TIMEOUT: "no answer within the time limit", CRASH: "crashed", MEMORY: "exceeded the memory limit",
            NO_OUTPUT: "wrote no solution", INVALID_JSON: "wrote an invalid solution file",
            TOO_LARGE: "wrote a solution above the size limit", GAP: "feasible but far from the known solution",
            CHECKER_ERROR: "the checker failed", None: "feasible"}.get(klass, str(klass))
