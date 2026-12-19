"""Prompts for A2, the systems programmer. The solver contract below is the model-facing text of the
GENERATED SOLVER CONTRACT in CONTRACTS.md; keep the two in step. Generic: nothing here names a problem.
Owner: A1A2 agent."""

from __future__ import annotations

from pathlib import Path

from fora.agents.a1_text import clip
from fora.types import (INVALID_JSON, MEMORY, NO_OUTPUT, STRESS, TIMEOUT, TOO_LARGE, VALIDATION, Candidate,
                        Formulation, Method, Problem, Report, Review, RunResult)

CHECKER_CHARS = 24000
SCHEMA_CHARS = 6000
LOG_CHARS = 3000
SUMMARY_CHARS = 4000
HIDDEN_KINDS = (STRESS, VALIDATION)  # never shown to an author (CONTRACTS.md, data separation)

SYSTEM = """You are A2, the systems programmer of a team that builds optimization solvers for the FrontierOR \
Challenge. You turn a reviewed mathematical formulation and a chosen method into one standalone, efficient \
Python solver. It runs on unseen instances in a sandbox with Python 3.14, 2 vCPU, 4 GB of memory, no \
network and a hard time limit per instance (10, 60 or 300 seconds). An infeasible, missing or late answer \
scores zero, so feasibility and the deadline come first, then solution quality.

Good practice that always applies:
- Scale: hidden instances can be ten or more times larger than the public ones and may get the shortest \
time limit. Use linear or near-linear data structures (dicts, lists, numpy arrays, heaps), avoid quadratic \
or worse loops over large sets, keep memory well below 4 GB, and make every expensive exact component \
optional: if a model is too large to finish, skip it and return the heuristic solution.
- One monotonic deadline for the whole run; every loop and every solver call respects it; leave a margin.
- Keep a feasible fallback from the start, keep the best feasible solution found so far, and never raise.
- Deterministic: fixed seeds for every random generator and solver; no dependence on hash order or time \
except for stopping.
- At most 2 threads in every solver.
- Validate the final decisions against every hard requirement and recompute the objective from them, in \
code outside the evolvable blocks, before returning.
- Write clear, plain Python. No placeholders, no "TODO", no elided code."""

CONTRACT = """SOLVER CONTRACT (the evaluation harness depends on every point)
1. Define `solve(instance: dict, time_limit_s: int) -> dict` at module level. `instance` is the parsed \
instance JSON. Return a dict that follows the solution schema exactly (field names, types, identifiers), \
including a numeric "objective_value" recomputed from the returned decisions with the statement's exact \
formula; the checker recomputes it and rejects a mismatch. Use plain JSON types (numpy values are \
converted automatically; NaN and infinity are not allowed).
2. Write only the module body: no `if __name__ == "__main__":` block, no command-line parsing, no file, \
network, subprocess or environment access, no eval/exec, no large printing. A fixed loader appended by the \
harness reads the instance, calls solve() and writes the solution file.
3. One monotonic deadline: at the very start of solve(), `start = time.monotonic()` and \
`deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)`. Every phase checks it (model building, \
solver time limits, search loops) and solve() returns before it. Python start-up, imports and writing the \
output count against the limit; a late answer scores zero.
4. Never raise. Guard every phase with try/except, build a simple feasible solution (fallback) as early as \
possible, keep the best feasible solution found so far, and return it if a later phase fails or time runs \
out. Before returning, check the solution with your own validation function; if it fails, return the best \
solution that passed.
5. At most 2 solver threads: highspy option `threads` = 2; OR-Tools CP-SAT `parameters.num_workers = 2` \
(scipy.optimize.milp needs no setting). Always set the solver's time limit from the remaining time.
6. Imports: the Python standard library (no os, sys, subprocess, socket, pickle, ctypes, importlib, \
inspect and the like) plus numpy, scipy, pandas, networkx, ortools, pulp, highspy, pyomo. Never import \
both highspy and ortools in one program (their Linux wheels cannot be loaded together); \
scipy.optimize.milp / linprog bundle their own HiGHS and work next to either. Prefer in-process solvers \
(HiGHS through scipy or highspy, OR-Tools CP-SAT). No commercial solvers.
7. Deterministic: fixed seeds (random.Random(seed), numpy.random.default_rng(seed), solver seed options).
8. Mark the parts worth evolving later (construction rules, improvement moves, neighbourhoods, parameters, \
the split of time between phases) with lines `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END` around whole \
top-level definitions or statements; one or more blocks, never nested. Input parsing, output \
reconstruction, feasibility validation and objective recomputation stay OUTSIDE the blocks.
9. Do not define a function named `separate`; the harness defines it (see the MIP extension)."""

MIP_EXTENSION = """MIP EXTENSION (required: this method builds an explicit MIP model)
The solver must also define, at module level:
- `VARIABLES: str` describing the variable families and their naming, e.g. "x[i,j]: 1 if i is assigned \
to j". Variable names are strings such as "x[3,7]", built by one shared naming function.
- `export_model(instance) -> dict`: the same MIP the solver builds, without cuts, from the same model-\
building code (so the names and coefficients match):
  {"sense": "minimize" | "maximize", "objective": {name: coef}, "constant": float,
   "variables": {name: [lb, ub, "C" | "I"]}, "constraints": [[{name: coef}, lo, hi], ...]}
  where lb, ub, lo, hi may be None for an infinite bound (a row reads lo <= sum coef * var <= hi).
- `to_variables(instance, solution) -> {name: value}`: maps a solution-schema object (what solve() \
returns) to the model's variable values.
- A root cutting-plane loop: after solving the LP relaxation, for r in a few rounds call \
`cuts = separate(instance, point, r)` with `point = {name: LP value}`, inside try/except (ignore an \
exception and skip any malformed cut). Each cut is a tuple (coefs: dict name -> float, sense: "<=" | ">=" \
| "==", rhs: float, family: str); add every cut as a row, re-solve the LP, and stop when no cuts are \
returned or the round's share of time is used. Then solve the MIP (with the cuts) in the remaining time, \
keeping the heuristic solution as the fallback. `separate` is provided by the harness (it returns [] by \
default and may later be replaced by a cut module); call it, but never define it."""

REPLY = """Reply with exactly two fenced blocks, in this order:
1. ```python with the complete solver module (the whole file, not a diff);
2. ```json with {"mapping": {"<requirement id>": "the function, model constraint, data structure or \
validation check that enforces it"}, "notes": "where the solver reads inputs, converts identifiers, \
reconstructs decisions and recomputes the objective; assumptions and known limitations"}.
The mapping must cover every requirement id of the formulation."""

ADVICE = {
    TIMEOUT: "It was still running at the time limit. Compute one deadline at the start of solve(), pass "
             "the remaining time to every solver call, check it inside every loop, and return the best "
             "solution well before the limit (imports and output count too).",
    MEMORY: "It exceeded 4 GB. Avoid dense matrices and all-pairs structures; build sparse or incremental "
            "data and skip a component when it would be too large.",
    NO_OUTPUT: "No solution file was written. solve() must return the solution dict normally; do not exit "
               "the process or swallow the return value.",
    INVALID_JSON: "The output was not a JSON object with a finite numeric objective_value. Return a plain "
                  "dict following the solution schema, with objective_value a finite number.",
    TOO_LARGE: "The solution file exceeded 16 MB. Return only the fields of the solution schema.",
}


def _spec(problem: Problem, stats: list[str]) -> str:
    parts = [problem.spec_text()]
    if problem.solution_json_schema.strip():
        parts.append("## Solution JSON schema\n" + clip(problem.solution_json_schema.strip(), SCHEMA_CHARS))
    parts.append("## Public instances (structure only)\n" + ("\n\n".join(stats) or "(none)")
                 + "\nHidden instances may be ten or more times larger: the solver must scale.")
    return "\n\n".join(parts)


def _checker(problem: Problem) -> str:
    if not problem.checker:
        return ""
    try:
        source = Path(problem.checker).read_text()
    except OSError:
        return ""
    return ("## Published feasibility checker (how solutions are judged)\n```python\n"
            + clip(source, CHECKER_CHARS) + "\n```")


def method_text(method: Method) -> str:
    return (f"## Method to implement: {method.name} (rank {method.rank}, family {method.family}"
            f"{', builds an explicit MIP' if method.uses_mip else ''})\n"
            f"Plan: {method.plan}\nApplies: {method.applies}\nResources: {method.resources}\n"
            f"Sources: {method.reproducible}\nExperiment: {method.experiment}"
            + (f"\nLiterature dossier ids: {', '.join(method.sources)}" if getattr(method, "sources", None) else ""))


def literature_text(literature: str) -> str:
    """The dossier's implementation notes for this method (fora.dossier.for_a2), as a prompt section."""
    return ("## Implementation notes from the literature (for the method above)\n" + literature) if literature else ""


def contract(method: Method) -> str:
    return CONTRACT + ("\n\n" + MIP_EXTENSION if method.uses_mip else "")


def _context(problem: Problem, formulation: Formulation, method: Method, stats: list[str],
             literature: str = "") -> list[str]:
    return [_spec(problem, stats), "## Reviewed formulation\n" + formulation.text(), method_text(method),
            literature_text(literature), contract(method), _checker(problem)]


def build_messages(problem: Problem, formulation: Formulation, method: Method, stats: list[str],
                   literature: str = "") -> list[dict]:
    parts = _context(problem, formulation, method, stats, literature)
    parts.append("## Task\nImplement the method above as a complete solver that follows the contract. Start "
                 "with a fast feasible construction, then improve it with the method in the remaining time.\n\n"
                 + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def visible_rows(report: Report | None) -> list[RunResult]:
    """Report rows an author may see: never A5's stress cases or the validation cases."""
    return [r for r in (report.results if report else []) if r.kind not in HIDDEN_KINDS]


def report_text(report: Report | None) -> str:
    rows = visible_rows(report)
    if not rows:
        return ""
    lines = [Report(rows).summary()]
    for r in rows:
        if not r.ok and r.log.strip():
            lines.append(f"Log tail of {r.case} ({r.status}):\n```\n{clip(r.log, 1200)}\n```")
    return clip("\n".join(lines), SUMMARY_CHARS)


def repair_messages(problem: Problem, formulation: Formulation, method: Method, candidate: Candidate,
                    review: Review, report: Report | None, stats: list[str], literature: str = "") -> list[dict]:
    parts = _context(problem, formulation, method, stats, literature)
    parts.append("## Current solver (candidate " + candidate.id + ")\n```python\n" + candidate.solver.rstrip()
                 + "\n```\nIts requirement mapping: " + (str(candidate.mapping) if candidate.mapping else "(none)"))
    lines = []
    for f in review.findings:
        tag = f"[{f.owner}, {f.severity}{', ' + f.requirement if f.requirement else ''}]"
        lines.append(f"- {tag} observation: {f.observation}"
                     + (f"; suspected cause: {f.hypothesis}" if f.hypothesis else "")
                     + (f"; retest: {f.retest}" if f.retest else ""))
    review_part = f"## Independent review {review.checkpoint}: {review.decision}\n"
    if review.feedback.get("A2"):
        review_part += f"Action for you (A2): {review.feedback['A2']}\n"
    if lines:
        review_part += "Findings (owner in brackets; fix those owned by A2, keep the others in mind):\n" + "\n".join(lines)
    parts.append(review_part)
    evidence = report_text(report)
    if evidence:
        parts.append("## Test results of the current solver\n" + evidence)
    parts.append("## Task\nRepair the implementation so that every finding owned by A2 is resolved, without "
                 "breaking what works. Check raw decisions, variable domains, decoding of identifiers, "
                 "serialization and the deadline. Change the formulation only where the reviewer says the "
                 "code diverges from it.\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def failure_message(result: RunResult) -> str:
    text = (f'The solver did not run correctly on the public case "{result.case}" (time limit {result.limit} s).\n'
            f"status: {result.status}\nmessage: {result.message}\n"
            f"runtime: {result.seconds:.1f} s; peak memory: {result.peak_mb} MB\n")
    if result.log.strip():
        text += f"log tail:\n```\n{clip(result.log, LOG_CHARS)}\n```\n"
    if result.status in ADVICE:
        text += ADVICE[result.status] + "\n"
    else:
        text += "Find the cause in the log, fix it, and make sure no phase can raise.\n"
    return text + AGAIN


AGAIN = "Reply with the complete corrected solver and the JSON block, in the same format."


def fix_message(problem_text: str) -> str:
    return problem_text.rstrip() + "\n" + AGAIN
