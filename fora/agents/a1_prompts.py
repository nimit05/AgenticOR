"""Prompts for A1, the literature reviewer and formulation author. Generic: nothing here names a problem.
Owner: A1A2 agent."""

from __future__ import annotations

import json

from fora.types import Formulation, Problem, Review

SYSTEM = """You are A1, the literature reviewer and formulation author of a team that builds optimization \
solvers for the FrontierOR Challenge. For each problem the team writes a standalone Python solver that runs \
on unseen instances in a sandbox with 2 vCPU, 4 GB of memory, no network and a hard time limit per instance \
(10, 60 or 300 seconds by the problem's time class, whatever the instance's size). The sandbox stops a program \
still running at its limit, and that instance scores zero even if a solution was already written. An infeasible, \
missing or late answer scores zero; a feasible answer is scored against a hidden reference objective. Only open-source packages are available (numpy, scipy with HiGHS, \
highspy, OR-Tools CP-SAT, networkx, pandas, pulp, pyomo).

Your formulation is checked by an independent reviewer before a programmer implements it, so be exact:
- The challenge statement and schemas are the definition. If a published paper describes a different \
variant (splitting, integrality, capacities, timing, optional decisions, objective terms), record the \
difference and follow the challenge.
- Give every hard requirement an identifier: each constraint, each domain or integrality rule, the exact \
objective (terms, signs, units, penalties, rounding) and every output rule (fields, identifiers, formats, \
objective_value equal to the objective recomputed from the returned decisions).
- Say whether your model is exact (same feasible set and objective as the challenge), a relaxation (admits \
some illegal solutions) or a restriction (excludes some legal solutions, usable only as a heuristic).
- Recommend methods the team can build and run with these resources. Hidden instances can be much larger \
than the public ones, and the shortest time limit applies to them too.
- Feasibility first: every method must first obtain a feasible solution by a construction that honours EVERY \
hard constraint family of the statement, including optional families that the public examples leave out \
(flags, nullable blocks, "may include" side constraints): a solver that returns empty decisions on a feasible \
instance scores zero. Say how each method reaches that first feasible solution, how much of the time limit it \
reserves for it, and what it does when the construction fails (repair, or an exact feasibility model such as \
CP-SAT or a HiGHS MIP with a simple objective); improvement comes only afterwards.
- Time budget and anytime behaviour: there is no size cap, and every instance must be answered in time. The \
generated solver keeps one internal deadline measured from process start, \
max(0.5 x limit, 0.9 x limit - 1 s) (8 s of 10, 53 s of 60, 269 s of 300), covering start-up, imports, reading \
the instance and writing the answer. Say for each method how it reaches its first feasible answer at ANY \
instance size well before that deadline (the cost of the construction as the instance grows), and how its \
improvement can stop at any moment with the best feasible solution kept.
- Never invent citations, sections or URLs. Leave a field empty or say what is uncertain instead."""

FORMAT = """Reply with one JSON object in a ```json block and nothing else. Keys (all required unless marked):
{
  "problem_class": "short name of the problem class",
  "requirements": [
    {"id": "R1", "kind": "constraint | domain | objective | output", "text": "one hard rule, in the challenge's terms"}
  ],
  "sets": "index sets and how they are read from the instance",
  "parameters": "input parameters with symbols and the instance fields they come from",
  "variables": [
    {"name": "x[i,j]", "domain": "binary | integer >= 0 | continuous in [0, u] | ...", "meaning": "what it decides"}
  ],
  "objective": "the objective function with its direction, exactly as the challenge scores it",
  "constraints": [
    {"id": "C1", "name": "short name", "expression": "the equation or logical rule with its index range",
     "enforces": ["R1"]}
  ],
  "output_reconstruction": "how to turn variable values into the solution schema, identifier conversions, and how objective_value is recomputed",
  "model_kind": "exact | relaxation | restriction",
  "methods": [
    {"rank": 1, "name": "unique short name", "family": "constructive | local-search | mip | cp-sat | matheuristic | dp | exact | ...",
     "uses_mip": false,
     "plan": "what the programmer should build: data structures, phases, time split, fallback",
     "feasibility": "feasibility-first strategy: the construction that gives the first feasible solution while honouring every hard constraint family (cite the requirement ids, including optional families such as side or base constraints), the share of the time limit reserved for it, and the repair or exact feasibility model used when it fails; empty decisions only when the instance is proven infeasible",
     "anytime": "time budget and anytime behaviour: how the method answers ANY instance size before the internal deadline (max(0.5 x limit, 0.9 x limit - 1 s) from process start): the time its first feasible answer takes as the instance grows, how every later phase is bounded by the time left, and how it stops at the deadline with the best feasible solution kept",
     "applies": "Q1: does it apply to this variant? compare its assumptions with the challenge",
     "resources": "Q2: why it fits this setting: pure Python with open-source solvers on 2 vCPU and 4 GB at the shortest time limit (often 60 s), including much larger hidden instances; sizes, memory and time to a first feasible solution; what changes from the paper's setting (hardware, commercial solver, hours of CPU)",
     "reproducible": "Q3: sources (paper, section or equation), missing details, proprietary or licensing concerns",
     "experiment": "Q4: cheapest useful experiment: hypothesis, baseline, success measure and the rule for abandoning it",
     "sources": ["ids of the literature dossier entries this method follows, e.g. L1, L3; [] for the team's own design"]}
  ],
  "cut_families": ["known valid inequality family: statement, when it is valid, source"],
  "variant_differences": ["paper versus challenge difference, and the challenge rule that is followed"],
  "literature": [{"title": "...", "year": 2000, "url": "", "relevance": "what the team uses from it"}],
  "notes": "assumptions and open questions (optional)"
}
Rules checked automatically:
- requirement ids are R1, R2, ... (unique); include at least one objective and one output requirement;
- every constraint has a unique id C1, C2, ... and lists in "enforces" the requirement ids it enforces;
- every requirement of kind "constraint" is enforced by at least one constraint;
- every method answers the four questions, states its "feasibility" strategy, naming the requirement ids \
of every constraint family it honours, and its "anytime" time budget; ranks are unique integers starting at 1; names are unique;
- "uses_mip" is true only when the solver builds an explicit LP/MIP model (a solver-built model can later \
take cutting planes);
- when a literature dossier has paper ids, "sources" may only name those ids (L1, L2, ...) and at least one method \
cites it; an UNVERIFIED entry is a hypothesis: never rely on it alone for a hard requirement.
Method portfolio: when the problem supports them, include (a) a fast constructive method that gives a \
feasible solution quickly, (b) a mathematical-programming baseline (MIP or CP-SAT) and (c) a specialized \
improvement method (local search, large-neighbourhood search, matheuristic). Rank 1 must give the \
programmer a feasible solution early on the largest instances at the shortest time limit, with every \
optional constraint family active; prefer a robust construction plus improvement over an exact model that \
may not finish. Use the dossier's construction and repair ideas for the feasibility strategies."""


def _stats(problem: Problem, stats: list[str]) -> str:
    return "\n\n".join(stats) if stats else "(no public instances)"


def plan_messages(problem: Problem, hint: str | None) -> list[dict]:
    hint_line = (f"The problem id suggests a source paper by {hint} (a guess from the id; it may be wrong).\n"
                 if hint else "")
    user = (
        f"{problem.spec_text()}\n{hint_line}\n"
        "Before writing the formulation, name the problem class and its likely source (used to look up "
        "research memory from earlier problems). Reply with one JSON object in a ```json block:\n"
        '{"problem_class": "short name of the problem class",\n'
        ' "paper": "your best guess of the source paper (authors, year, title) or an empty string",\n'
        ' "queries": ["up to 6 short keyword queries: the source paper, the problem class with its '
        'distinguishing features, and the most promising solution methods"]}'
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def formulation_messages(problem: Problem, stats: list[str], hint: str | None, plan: dict,
                         literature: str, memory: str, dossier: str = "", strategy: str = "",
                         history: str = "") -> list[dict]:
    """A1's formulation prompt. Plan task 10, only when [strategy] is on: `strategy` (fora.strategy.a1_section, the
    STRATEGY PLAN format) follows the reply format, and `history` (the failure history, the evidence the strategy is
    chosen from) precedes the task. Both empty: the prompt is exactly the control's."""
    parts = [problem.spec_text()]
    parts.append("## Public instances (structure only)\n" + _stats(problem, stats) +
                 "\nHidden instances may be much larger: plan for at least ten times these sizes.")
    if hint or plan.get("paper"):
        parts.append("## Likely source\n" + "\n".join(
            x for x in (f"From the problem id: {hint} (a guess; it may be wrong)." if hint else "",
                        f"Planner's guess: {plan['paper']}" if plan.get("paper") else "") if x))
    if dossier:
        parts.append("## Literature dossier (ids L1, L2, ...; cite them in each method's \"sources\")\n" + dossier
                     + "\nUse it to choose and rank methods: say in \"resources\" why each method fits this setting "
                     "and in \"reproducible\" what it takes from its sources; take cut_families from the verified "
                     "entries where they apply, and record the variant differences. For reviewed implementations "
                     "give an adopt or reject decision with reasons in reproducible. G ids belong only in prose. "
                     "If there are no L ids use empty sources. State an invariant and a falsifying test on a new "
                     "family of inputs for each selected mechanism.")
    if literature:
        parts.append("## Literature search results (titles and abstracts only; judge their relevance)\n" + literature)
    if memory:
        parts.append("## Research memory from earlier problems (check that the assumptions hold here before "
                     "reusing anything; unreviewed items are hypotheses)\n" + memory)
    if history:
        parts.append(history)
    parts.append("## Task\nWrite the mathematical formulation and the ranked method portfolio for this "
                 "challenge.\n\n" + FORMAT + ("\n\n" + strategy if strategy else ""))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def current_formulation(formulation: Formulation) -> str:
    data = formulation.to_dict()
    for key in ("version", "author"):
        data.pop(key, None)
    return json.dumps(data, indent=1)


HIDDEN_ROWS = ("stress", "validation", "adversarial_validation")  # never shown to an author (unless disclosed)


def failure_evidence(review: Review) -> str:
    """The failing runs behind a C1/C2/C5 review in compact form (fora.failures; issues 04, 19, 20): per case the
    solver's termination and the published checker's outcome apart, the checker's first line, sizes, and the
    requirement ids the findings tie to it. Built from the review's own visible rows (A5's evidence "cases");
    hidden suites never appear (a held-out case only once A5 disclosed it)."""
    from fora import failures

    evidence = review.evidence or {}
    rows = evidence.get("cases")
    if not isinstance(rows, list):
        return ""
    disclosed = set(evidence.get("disclosed") or [])
    shown = [r for r in rows if isinstance(r, dict) and failures.failed(r)
             and (r.get("kind") not in HIDDEN_ROWS or (r.get("kind") == "stress" and r.get("case") in disclosed))]
    if not shown:
        return ""
    details = [failures.detail(r) for r in shown]
    return failures.compact_block(details, requirements=failures.requirement_ids(
        review.findings, [r.get("case") for r in shown]))


def revision_messages(problem: Problem, formulation: Formulation, review: Review, findings: list,
                      feedback: str, history: str = "", strategy: str = "") -> list[dict]:
    """A1's revision prompt. `history`: the failure history section (fora.lessons.section(run, "a1"); reviewer item
    P1-c): which methods and builds failed which cases before, in this run and earlier runs. `strategy` (plan task 10,
    only when [strategy] is on): the STRATEGY PLAN format after the reply format; a method whose "strategy" is left
    out keeps its earlier plan."""
    lines = []
    for number, finding in enumerate(findings, 1):
        lines.append(
            f"F{number} [{finding.severity}{', ' + finding.requirement if finding.requirement else ''}"
            f"{', confirmed' if finding.confirmed else ', unconfirmed'}] observation: {finding.observation}"
            + (f"\n   suspected cause: {finding.hypothesis}" if finding.hypothesis else "")
            + (f"\n   retest: {finding.retest}" if finding.retest else ""))
    max_id = max((int(r.id[1:]) for r in formulation.requirements if r.id[1:].isdigit()), default=0)
    review_text = (
        f"Checkpoint {review.checkpoint}, decision {review.decision}.\n"
        + ("Findings for you:\n" + "\n".join(lines) + "\n" if lines else "No individual findings for you.\n")
        + (f"Reviewer's action for you: {feedback}\n" if feedback else "")
        + ("Untested assumptions: " + "; ".join(review.untested) + "\n" if review.untested else "")
    )
    failing = failure_evidence(review)
    if failing:  # formulation-implicated failures: what the solver did and what the published checker said
        review_text += ("Failing runs (solver outcome and published checker outcome apart; check that the model "
                        "states every requirement these answers violate):\n" + failing + "\n")
    user = (
        f"{problem.spec_text()}\n\n## Current formulation (version {formulation.version})\n"
        "Its constraints are shown as one text; reply with them as a list again.\n"
        f"```json\n{current_formulation(formulation)}\n```\n\n"
        f"## Independent review\n{review_text}\n"
        + (f"{history}\n\n" if history else "")
        + "## Task\nAnswer every finding: either correct the model, or show exactly which constraint enforces "
        "the requirement (cite the constraint id and the requirement id). Do not weaken a challenge rule to "
        "settle a finding; the challenge statement decides.\n"
        "Keep requirement ids stable: every existing id stays, with the same meaning (correct its text in "
        f"place if it was stated wrongly); new requirements get new ids after R{max_id}.\n"
        "Return the complete revised formulation in the format below, plus a key \"responses\": "
        '[{"finding": "F1", "action": "changed | explained", "detail": "what changed, or which constraint '
        'enforces it"}] with one entry per finding.\n\n' + FORMAT
        + ("\n\n" + strategy + "\nA method whose \"strategy\" you leave out keeps its current plan." if strategy else "")
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def retry_message(error: str) -> dict:
    return {"role": "user", "content": (
        f"Your reply could not be used: {error}\n"
        "Reply again with the complete corrected JSON object in one ```json block, following every rule.")}
