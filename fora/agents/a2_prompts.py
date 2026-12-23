"""Prompts for A2, the systems programmer. The solver contract below is the model-facing text of the
GENERATED SOLVER CONTRACT in CONTRACTS.md; keep the two in step. Generic: nothing here names a problem.
Owner: A1A2 agent."""

from __future__ import annotations

import re
from pathlib import Path

from fora import failures, feasibility
from fora.failures import compact as _compact, detail as _detail
from fora import problem as problems
from fora.agents.a1_text import clip
from fora.feasibility import EMPTY
from fora.types import (ADV_VALIDATION, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, STRESS, TIMEOUT, TOO_LARGE,
                        VALIDATION, Candidate,
                        Case, Formulation, Method, Problem, Report, Review, RunResult)

CHECKER_CHARS = 24000
SCHEMA_CHARS = 6000
LOG_CHARS = 3000
SUMMARY_CHARS = 4000
HIDDEN_KINDS = (STRESS, VALIDATION, ADV_VALIDATION)  # never shown to an author (CONTRACTS.md, data separation)

SYSTEM = """You are A2, the systems programmer of a team that builds optimization solvers for the FrontierOR \
Challenge. You turn a reviewed mathematical formulation and a chosen method into one standalone, efficient \
Python solver. It runs on unseen instances in a sandbox with Python 3.14, 2 vCPU, 4 GB of memory, no \
network and a hard time limit per instance (10, 60 or 300 seconds, by the problem's time class, whatever the \
instance's size). The sandbox stops a program still running at its limit and the instance scores zero even if a \
solution was already written. An infeasible, empty, missing or late answer scores zero, and one failed public \
instance zeroes the whole problem, so feasibility and the deadline come first, then solution quality.

Good practice that always applies:
- Scale: there is no size cap. Hidden instances can be ten or more times larger than the public ones and get \
the same time limit. Use linear or near-linear data structures (dicts, lists, numpy arrays, heaps), avoid \
quadratic or worse loops over large sets, keep memory well below 4 GB (no swap: going over ends the run), and \
make every expensive exact component optional: if a model is too large to finish, skip it and return the \
heuristic solution. Never refuse or skip the answer because an instance is large.
- One monotonic deadline measured from PROCESS START (contract point 3); every loop and every solver call \
respects it.
- Feasibility first: obtain a feasible solution that honours EVERY hard constraint family of the statement, \
including optional ones the public examples leave out (flags, nullable blocks, side or base constraints), \
before any improvement. Hidden instances do activate them. Returning empty decisions because a heuristic \
failed scores zero exactly like an infeasible answer.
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
3. Time budget from PROCESS START. The sandbox stops the program at the time limit and the instance scores \
zero even if a solution was already written, so the module's first two lines are `import time` and \
`_START = time.monotonic()`, before every other import (the clock then covers start-up, imports and reading the \
instance), and solve() computes `deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)` \
(10 s -> 8 s, 60 s -> 53 s, 300 s -> 269 s). Every phase checks it (model building, solver time limits, search \
loops) and solve() returns by it; the rest of the limit is for writing the answer and exiting. Never sleep or \
wait for the limit.
3a. Anytime, at any size. No instance is too large: answer every instance before the deadline. Reach a feasible \
answer first with a construction whose cost grows (near) linearly with the instance, then improve while time \
remains, always keeping the best feasible solution. Scale the expensive parts to the time left (a time limit \
on every solver call, sampling, decomposition, skipping a model that would not finish); never skip the answer \
or return early empty-handed because the instance is large.
3b. Exit cleanly: solve() returns one solution dict; the loader writes it once and the process exits with code 0. \
Stay under 4 GB of memory, keep the solution file under 16 MB (only the schema's fields), at most 2 solver threads \
(256 processes and threads, 1024 open files in all), and write no files.
4. Never raise. Guard every phase with try/except, build a simple feasible solution (fallback) as early as \
possible, keep the best feasible solution found so far, and return it if a later phase fails or time runs \
out. Before returning, check the solution with your own validation function; if it fails, return the best \
solution that passed.
4a. Feasibility first. The first phase finds a feasible solution with a construction that honours every hard \
constraint family of the statement, optional families included, read from the instance (do not assume the \
public examples' shape: when an optional block or flag is present, its constraints apply). Reserve time for \
it before any improvement (for example up to half of the limit). If a fast greedy or heuristic construction \
does not reach feasibility, repair it (constraint-aware moves that remove violations) and, failing that, \
solve a dedicated feasibility model (CP-SAT, or a HiGHS MIP through scipy.optimize.milp / highspy, with a \
simple objective and a time limit from the remaining time), using every constraint family. Only then \
improve. Never return empty decisions unless the instance is proven infeasible (a feasibility model that \
finished with "infeasible"); with no proof, return the best attempt that satisfies the most constraints.
4b. Keep a validated answer (issues 04, 19, 20). Construct a COMPLETE answer first (every decision field filled, \
every entity the statement requires covered), then run your validation function over every hard requirement \
before you keep it. Keep the last validated answer through every improvement step: a step works on a copy and \
replaces the kept answer only after the copy validates; a step that fails, raises or runs out of time leaves the \
kept answer untouched. Never return an unchecked final construction attempt: when time runs short, return the \
last validated answer; if none validated, validate the last attempt and return the attempt with the fewest \
violations. Reserve time for recovery that grows with the input: every repair or feasibility model must accept \
the whole instance (no fixed cap on the number of items, requests or rows; split or decompose instead), and \
its share of the limit is set aside before improvement starts, larger for larger inputs. Optionally print one \
line `FORA_PROGRESS feasible <seconds since _START> <objective>` when the first validated answer is kept \
(diagnostics only; no other printing).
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
    TIMEOUT: "It was still running at the time limit, so it scores zero even if it had written a solution. "
             "Take `_START = time.monotonic()` on the module's second line (after `import time`, before every other "
             "import), compute deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0) in solve(), "
             "pass the remaining time to every solver call, check it inside every loop, and return the best "
             "feasible solution by the deadline, whatever the instance's size (contract points 3 and 3a).",
    MEMORY: "It exceeded 4 GB. Avoid dense matrices and all-pairs structures; build sparse or incremental "
            "data and skip a component when it would be too large.",
    NO_OUTPUT: "No solution file was written. solve() must return the solution dict normally; do not exit "
               "the process or swallow the return value.",
    INVALID_JSON: "The output was not a JSON object with a finite numeric objective_value. Return a plain "
                  "dict following the solution schema, with objective_value a finite number.",
    TOO_LARGE: "The solution file exceeded the 16 MiB limit (16,777,216 bytes). Return only the fields of the "
               "solution schema, without indentation or repeated data, and keep it under the limit at any size.",
    EMPTY: "It returned empty (or nearly empty) decisions on an instance that has a feasible solution: its "
           "construction failed and the solver gave up. Feasibility first (contract point 4a): build the first "
           "solution with a construction that honours every hard constraint family the instance activates, "
           "optional ones included; repair it when it fails; if it still fails, solve a feasibility model "
           "(CP-SAT or a HiGHS MIP) with every constraint family and a time limit from the remaining time. Reserve "
           "that time before improving. Never return empty decisions unless infeasibility is proven.",
    INFEASIBLE: "The published checker rejected the answer on an instance that has a feasible solution. Check that "
                "the construction and every improvement move enforce every hard constraint family the instance "
                "activates (optional blocks included), and validate the final decisions against all of them "
                "before returning (contract points 4 and 4a).",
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
            + (f"\nFeasibility first (A1's strategy): {method.feasibility}" if getattr(method, "feasibility", "") else "")
            + (f"\nLiterature dossier ids: {', '.join(method.sources)}" if getattr(method, "sources", None) else ""))


def literature_text(literature: str) -> str:
    """The dossier's implementation notes for this method (fora.dossier.for_a2), as a prompt section."""
    return ("## Implementation notes from the literature (for the method above)\n" + literature) if literature else ""


def contract(method: Method) -> str:
    return CONTRACT + ("\n\n" + MIP_EXTENSION if method.uses_mip else "")


GATE_CHARS = 2500


def _kb(path: str) -> str:
    try:
        size = Path(path).stat().st_size
    except OSError:
        return "size unknown"
    return f"{size // 1024} KB" if size < 10 * 2**20 else f"{size / 2**20:.1f} MB"


def gate_text(gate: list[Case] | tuple = ()) -> str:
    """Structure of the feature-rich generated training instances the build must answer feasibly (A6's TRAIN
    cases with every optional feature active; never validation or held-out cases). The scale ladder's case
    (scale-*, reviewer item P1-b) is shown too, with every gate case's size: the solver meets the real instance
    sizes in its own build loop, not first at review."""
    cases = list(gate)
    picked = cases[:2] + [c for c in cases[2:] if c.name.startswith("scale-")][:1]
    shown = []
    for case in picked:
        try:
            text = problems.instance_stats(case.path)
        except (OSError, ValueError):
            continue
        shown.append(f"Instance {case.name} (time limit {case.time_limit} s):\n{clip(text, GATE_CHARS)}")
    if not shown:
        return ""
    sizes = "Sizes of every gate instance: " + ", ".join(f"{c.name} ({_kb(c.path)})" for c in cases) + "."
    if any(c.name.startswith("scale-") for c in cases):
        sizes += (" The scale-* instance has a representative REAL size (the statement's realistic range and the "
                  "large instances earlier solvers failed): reach a complete feasible answer at that size within the "
                  "time limit, before any improvement.")
    return ("## Feature-rich training instances (structure only; your solver must answer them feasibly before review)\n"
            "Generated from the statement with every optional constraint family and field active; a feasible "
            "solution of each is known. Hidden instances can look like these.\n" + sizes + "\n\n" + "\n\n".join(shown))


def _constraint_ids(formulation: Formulation) -> str:
    ids = [r.id for r in formulation.requirements if r.kind == "constraint"]
    return ", ".join(ids) if ids else "every constraint requirement"


def _context(problem: Problem, formulation: Formulation, method: Method, stats: list[str],
             literature: str = "", gate=(), history: str = "", strategy=()) -> list[str]:
    """The shared prompt context. `history`: the failure history section (fora.lessons.section; reviewer item P1-c),
    placed last so that it sits right before the current solver and the task: what earlier attempts (other methods,
    fresh builds, earlier runs) tried and how they failed. `strategy` (plan task 10; fora.strategy.a2_section, only
    when [strategy] is on and the method has a plan): (the plan section, placed after the method; the strategy's
    rules, placed after the contract). Empty: the control's context, unchanged."""
    plan, rules = tuple(strategy) if strategy else ("", "")
    return [_spec(problem, stats), gate_text(gate), "## Reviewed formulation\n" + formulation.text(),
            method_text(method), plan, literature_text(literature), contract(method) + ("\n\n" + rules if rules else ""),
            _checker(problem), history]


def build_messages(problem: Problem, formulation: Formulation, method: Method, stats: list[str],
                   literature: str = "", gate=(), history: str = "", strategy=()) -> list[dict]:
    parts = _context(problem, formulation, method, stats, literature, gate, history, strategy)
    parts.append("## Task\nImplement the method above as a complete solver that follows the contract. Feasibility "
                 f"first (point 4a): the first phase must reach a solution that satisfies {_constraint_ids(formulation)} "
                 "on every instance that has one, optional constraint families included, with a repair or "
                 "feasibility-model fallback and reserved time; then improve it with the method in the remaining "
                 "time.\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


CONSTRUCTION_METHOD = Method(
    name="feasible construction (fallback)", family="constructive", rank=0,
    plan="The simplest program that always returns a feasible answer: read the instance, build one solution that "
         "honours every hard constraint family of the reviewed formulation with a constraint-aware greedy plus repair "
         "(a small feasibility model with a short time limit only when the greedy cannot finish), validate it, recompute "
         "the objective and return it well before the deadline. No improvement phase is required.",
    applies="every instance of the statement", resources="linear or near-linear in the instance size; any size",
    reproducible="the reviewed formulation and the statement", experiment="feasible on every public case",
    feasibility="every constraint family of the reviewed formulation, optional ones included, from the first step",
    anytime="the construction is the whole solver: it answers any instance size within a small share of the budget")


def construction_messages(problem: Problem, formulation: Formulation, stats: list[str], literature: str = "",
                          gate=(), report: Report | None = None, previous: str | None = None,
                          history: str = "") -> list[dict]:
    """The guaranteed chain's construction (decision 3): no solver passes the public cases yet, so A2 writes the
    simplest constraint-respecting feasible construction from the reviewed formulation (feasibility-first contract).
    `report`/`previous`: the last construction and its failing public results (a repair)."""
    method = CONSTRUCTION_METHOD
    parts = _context(problem, formulation, method, stats, literature, gate, history)
    if previous:
        parts.append("## Your previous construction\n```python\n" + previous.rstrip() + "\n```")
    evidence = report_text(report)
    if evidence:
        parts.append("## Its results on the public instances (each must be feasible)\n" + evidence)
    parts.append("## Task\nNo solver of this problem answers every public instance feasibly yet, and a missing or "
                 "infeasible answer scores zero. Write the SIMPLEST complete solver that follows the contract and returns "
                 f"a feasible answer on every instance: a construction that satisfies {_constraint_ids(formulation)} "
                 "(optional constraint families included, read from the instance), validated against every hard "
                 "requirement before it is returned, at any instance size, well before the deadline. Quality is "
                 "secondary: prefer a construction that cannot fail over a clever one.\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def visible_rows(report: Report | None) -> list[RunResult]:
    """Report rows an author may see: never A5's stress cases or the validation cases."""
    return [r for r in (report.results if report else []) if r.kind not in HIDDEN_KINDS]


def report_text(report: Report | None, findings=None) -> str:
    """The visible results: a summary line, then the failure details of every failing case (fora.failures:
    the solver's termination and the checker's outcome apart, sizes, the requirement ids the review ties to it),
    then the log tails. `findings`: the review's findings (requirement ids per case)."""
    rows = visible_rows(report)
    if not rows:
        return ""
    lines = [Report(rows).summary()]
    failing = [r for r in rows if failures.failed(r)]
    if failing:
        lines.append("Failure details (solver outcome and checker outcome apart):\n" + failures.compact_block(
            [failures.detail(r) for r in failing],
            requirements=failures.requirement_ids(findings, [r.case for r in failing])))
    empty = [r.case for r in rows if r.solution and feasibility.emptiness(r.solution)["empty"]]
    if empty:
        lines.append(f"EMPTY decisions (the construction gave up) on: {', '.join(empty[:8])}. " + ADVICE[EMPTY])
    for r in rows:
        if not r.ok and r.log.strip():
            lines.append(f"Log tail of {r.case} ({r.status}):\n```\n{clip(r.log, 1200)}\n```")
    return clip("\n".join(lines), SUMMARY_CHARS)


def repair_messages(problem: Problem, formulation: Formulation, method: Method, candidate: Candidate,
                    review: Review, report: Report | None, stats: list[str], literature: str = "",
                    gate=(), history: str = "", strategy=()) -> list[dict]:
    parts = _context(problem, formulation, method, stats, literature, gate, history, strategy)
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
    evidence = report_text(report, review.findings)
    if evidence:
        parts.append("## Test results of the current solver\n" + evidence)
    parts.append("## Task\nRepair the implementation so that every finding owned by A2 is resolved, without "
                 "breaking what works. Check raw decisions, variable domains, decoding of identifiers, "
                 "serialization and the deadline. Change the formulation only where the reviewer says the "
                 "code diverges from it.\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


FAILING_CASES = 4  # failing cases shown with their structure in a feasibility-repair prompt


ATTEMPTS_SHOWN = 6  # earlier repairs of the line shown in a feasibility-repair prompt


def _requirement_ids(formulation: Formulation, message: str) -> list[str]:
    """The constraint requirements a checker message names: its id, or two or more of its distinctive words."""
    words = {w for w in re.findall(r"[a-z]{4,}", (message or "").lower())}
    out = []
    for req in formulation.requirements:
        if req.kind != "constraint":
            continue
        own = {w for w in re.findall(r"[a-z]{4,}", (req.text or "").lower())}
        if re.search(rf"\b{re.escape(req.id)}\b", message or "") or len(words & own) >= 2:
            out.append(req.id)
    return out


def attempts_text(attempts: list[dict]) -> str:
    """The line's earlier repairs (plan task 4): per attempt, kept or not and why, what it fixed, broke and left
    unmeasured, and its failing runs (compact failure details). Visible cases only (the coordinator's records)."""
    lines = []
    for row in list(attempts)[-ATTEMPTS_SHOWN:]:
        head = (f"- attempt {row.get('attempt')} ({row.get('candidate') or 'no runnable candidate'}): "
                + ("KEPT" if row.get("kept") else "not kept") + f": {clip(str(row.get('why') or ''), 200)}")
        for key, label in (("fixed", "fixed"), ("broke", "broke"), ("unknown", "unmeasured")):
            if row.get(key):
                head += f"; {label} {', '.join(map(str, row[key][:6]))}"
        lines.append(head)
        lines += [f"    {clip(d, 300)}" for d in (row.get("details") or [])[:2]]
    return "\n".join(lines)


def feasibility_messages(problem: Problem, formulation: Formulation, method: Method, candidate: Candidate,
                         report: Report | None, failing: list[Case], stats: list[str], literature: str = "",
                         gate=(), history: str = "", seed: str = "", attempts=(), attribution: dict | None = None,
                         strategy=()) -> list[dict]:
    """The feasibility-repair line (reviewer item P1-a): the strongest available solver (`seed` says where it came
    from) and the known-feasible cases it fails (blocking regression cases first, then any public, tiny or gate case it
    fails), each with its size and structure, the run's outcome and the published checker's message; the visible test
    results with log tails; the failure history of earlier attempts. The ONLY goal: a feasible answer on those cases in
    time, without breaking what passes."""
    parts = _context(problem, formulation, method, stats, literature, gate, history, strategy)
    parts.append(f"## Current solver (candidate {candidate.id}{'; ' + seed if seed else ''})\n```python\n"
                 + candidate.solver.rstrip() + "\n```\nIts requirement mapping: "
                 + (str(candidate.mapping) if candidate.mapping else "(none)"))
    rows = {r.case: r for r in (report.results if report else [])}
    lines = []
    for case in failing[:FAILING_CASES]:
        r = rows.get(case.name)
        target = feasibility.witness_objective(case.expected)
        try:
            size = Path(case.path).stat().st_size
        except OSError:
            size = 0
        head = (f"### {case.name} ({case.kind}, {size // 1024} KB, time limit {case.time_limit} s"
                + (f"; a feasible solution with objective {target:.10g} is known" if target is not None else "") + ")")
        if r is not None:
            klass = feasibility.classify(r, case, direction=problem.direction).get("class")
            head += (f"\nOutcome: {feasibility.describe(klass)} (status {r.status}, ran {r.seconds:.1f} s"
                     + (f", peak {r.peak_mb:.0f} MB" if isinstance(r.peak_mb, (int, float)) else "") + ")"
                     + (f"\nChecker: {clip(r.message, 400)}" if r.message and r.status != "ok" else "")
                     + f"\nRun: {failures.compact(failures.detail(r, case))}")
            ids = _requirement_ids(formulation, r.message)
            if ids:
                head += f"\nConstraint requirements its checker message names: {', '.join(ids)}"
        try:
            head += "\nStructure:\n" + clip(problems.instance_stats(case.path), 1200)
        except (OSError, ValueError):
            pass
        lines.append(head)
    if len(failing) > FAILING_CASES:
        lines.append(f"(and {len(failing) - FAILING_CASES} more failing case(s): "
                     + ", ".join(c.name for c in failing[FAILING_CASES:FAILING_CASES + 8]) + ")")
    parts.append("## Known-feasible cases this solver fails\n" + "\n\n".join(lines))
    parts.append(f"## Constraint requirements to validate before an answer is kept\n{_constraint_ids(formulation)}")
    if attribution and attribution.get("component"):
        parts.append(f"## Where the failures come from (ablation)\nThe {attribution['component']}: "
                     f"{clip(str(attribution.get('evidence') or ''), 400)}")
    earlier = attempts_text(list(attempts))
    if earlier:
        parts.append("## Earlier repairs in this line (each was measured on every line case; a repair that breaks a "
                     "passing public or tiny case, or leaves a case unmeasured, is never kept)\n" + earlier)
    evidence = report_text(report)
    if evidence:
        parts.append("## Test results of the current solver\n" + evidence)
    parts.append("## Task: feasibility repair\nThis solver is the strongest available implementation of this problem, "
                 "but it fails the known-feasible cases above: each has a feasible solution (planted by the generator "
                 "and accepted by the published checker), so an empty, infeasible, late or missing answer there scores "
                 "0, and earlier methods and fresh builds failed them too (see the failure history). Your ONLY goal in "
                 "this reply: make the solver answer these cases feasibly within their time limits, without breaking "
                 "any public or tiny case it answers now. Keep the method, the input handling, the output format and "
                 "everything that works; change what these instances need at their size: a construction and repair "
                 "that reach a complete feasible answer first (contract point 4a), the time split that leaves it "
                 "enough of the limit, and a last line that never returns an incomplete or unvalidated answer. Set the "
                 "recovery time aside BEFORE any optimization and scale it with the input. Validate every original "
                 "constraint and recompute the objective from the decisions before an answer becomes the kept one. "
                 "Never return an empty answer (no decisions) as a silent sentinel on an instance with demand: the "
                 "framework counts it as a failure even when a checker accepts it; with no feasible answer found, "
                 "return the best attempt, which is recorded as a failed attempt (a fallback designation never turns "
                 "it into a passing case). Do not spend this reply on solution quality.\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def migration_messages(problem: Problem, formulation: Formulation, method: Method, legacy: str, sha256: str,
                       stats: list[str], literature: str = "", gate=(), history: str = "") -> list[dict]:
    """A2 migrates a legacy released solve.py (no editable source on record) into a solver body under the current
    contract: the same algorithm, without the fixed hooks and loader the harness appends itself."""
    parts = _context(problem, formulation, method, stats, literature, gate, history)
    parts.append(f"## Legacy released program (sha256 {sha256[:12]}; no editable source was kept)\n```python\n"
                 + legacy.rstrip() + "\n```")
    parts.append("## Task\nMigrate this program into a solver that follows the contract. Keep its algorithm and "
                 "parameters; remove the command-line wrapper (`if __name__ == \"__main__\":` block) and the default "
                 "`separate` hook, which the harness appends itself (never write a second loader); mark the parts "
                 "worth evolving with EVOLVE-BLOCKs; fix only what the contract requires (deadline, feasibility first, "
                 "threads, imports). The result is a NEW candidate: it is reviewed and compared like any other.\n\n"
                 + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def failure_message(result: RunResult) -> str:
    text = (f'The solver did not run correctly on the public case "{result.case}" (time limit {result.limit} s).\n'
            f"status: {result.status}\nmessage: {result.message}\n"
            f"runtime: {result.seconds:.1f} s; peak memory: {result.peak_mb} MB\n"
            f"details: {failures.compact(failures.detail(result))}\n")
    if result.log.strip():
        text += f"log tail:\n```\n{clip(result.log, LOG_CHARS)}\n```\n"
    if result.status in ADVICE:
        text += ADVICE[result.status] + "\n"
    else:
        text += "Find the cause in the log, fix it, and make sure no phase can raise.\n"
    return text + AGAIN


def gate_message(public: RunResult, failures: list[tuple[Case, RunResult, dict]], gaps: list[str]) -> str:
    """A2's integration check before C1: the build answered the first public case, but failed on feature-rich
    training instances whose feasibility is known (planted witness accepted by the published checker)."""
    lines = [f'The solver runs on the public case "{public.case}" (status {public.status}), but it fails on '
             f"{len(failures)} generated training instance(s) that exercise every optional constraint family and "
             "have a known feasible solution (planted by the generator, accepted by the published checker):"]
    classes = set()
    for case, result, info in failures:
        klass = info.get("class")
        classes.add(klass)
        target = feasibility.witness_objective(case.expected)
        lines.append(f"- {case.name} (time limit {case.time_limit} s, ran {result.seconds:.1f} s): "
                     f"{feasibility.describe(klass).upper()} (status {result.status})"
                     + (f"; checker: {clip(result.message, 400)}" if result.message and result.status != "ok" else "")
                     + (f"; a feasible solution with objective {target:.10g} exists" if target is not None else ""))
        lines.append(f"  details: {_compact(_detail(result, case))}")  # `failures` is the argument here
        if result.log.strip() and result.status != "ok":
            lines.append(f"  log tail:\n```\n{clip(result.log, 1200)}\n```")
        try:
            lines.append("  structure:\n" + clip(problems.instance_stats(case.path), 1500))
        except (OSError, ValueError):
            pass
    for klass in sorted(k for k in classes if k in ADVICE):
        lines.append(ADVICE[klass])
    if gaps:
        lines.append("It also misses part of the contract:\n- " + "\n- ".join(gaps))
    lines.append("Keep everything that works and fix the construction so that these instances get a feasible answer.")
    return "\n".join(lines) + "\n" + AGAIN


AGAIN = "Reply with the complete corrected solver and the JSON block, in the same format."


def fix_message(problem_text: str) -> str:
    return problem_text.rstrip() + "\n" + AGAIN


# ------------------------------------------------------------------- plan task 12: decomposition integration


def decomposition_messages(problem: Problem, formulation: Formulation, method: Method, candidate: Candidate,
                           proposal: str, rules: str, stats: list[str], literature: str = "", gate=(),
                           history: str = "") -> list[dict]:
    """A2's integration of an APPROVED A4 decomposition proposal into the parent's generated body (plan task 12;
    fora.relaxation.A2_RULES: a price is guidance, never a hard constraint or an unverified pruning rule; only proved
    claims may prune or stop early; the recovery returns to a fully validated answer). `proposal`: the approved version
    rendered (fora.relaxation.render), removed claims listed as removed. Its own function: the shared builders above
    are unchanged."""
    parts = _context(problem, formulation, method, stats, literature, gate, history)
    parts.append("## Current solver (candidate " + candidate.id + ", the parent)\n```python\n" + candidate.solver.rstrip()
                 + "\n```")
    parts.append("## Approved decomposition proposal (A4, reviewed by A5 at C4)\n" + proposal + "\n\n" + rules)
    parts.append("## Task\nIntegrate the approved decomposition into the current solver: implement the pricing of the "
                 "coupling constraints, the subproblems, the multiplier updates and the recovery as described, inside "
                 "the solver body, and keep everything the parent already does that works. The result must remain a "
                 "complete, standalone solver under the contract.\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


def hybrid_messages(problem: Problem, formulation: Formulation, method: Method, candidate: Candidate, proposal: str,
                    rules: str, task: str, stats: list[str], literature: str = "", gate=(),
                    history: str = "") -> list[dict]:
    """A2's combination of a tested unpriced ALNS (`candidate`) with the prices of an APPROVED A4 decomposition
    proposal (plan task 13, fora.hybrid: `rules` and `task` are its model-facing templates). Its own function: the
    shared builders above are unchanged."""
    parts = _context(problem, formulation, method, stats, literature, gate, history)
    parts.append("## Current solver (candidate " + candidate.id + ", the tested unpriced ALNS)\n```python\n"
                 + candidate.solver.rstrip() + "\n```")
    parts.append("## Approved decomposition proposal (A4, reviewed by A5 at C4): its prices guide the search\n" + proposal
                 + "\n\n" + rules)
    parts.append(task + "\n\n" + REPLY)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(p for p in parts if p)}]
