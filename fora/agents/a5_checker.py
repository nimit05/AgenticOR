"""A5 - independent checker and critic (architecture sections 1, 4, 5). Owner: A5 agent.

Starts from the problem specification only (Problem.spec_text(), schemas, limits) in a separate model
context and writes, BEFORE reading A1's model or A2's code: required invariants, its own verifier (an
independent objective/feasibility recomputation), tiny hand-checkable instances with expected outcomes
(by enumeration / hand proof / an independent exact model), and a private stress generator with held-out
stress cases. Reviews at checkpoints C0-C5, gives separate feedback to each owner, distinguishes
observations from hypotheses, never edits a solver and never relaxes a test to obtain a pass.
Decisions: PASS (stated checks passed; list untested assumptions), REVISE (reproducible defect; owner and
retest), HOLD (inconclusive, incomplete validity argument, or independent checks disagree).
"""

from fora.types import Candidate, Case, Context, Formulation, Kit, Problem, Report, Review


def prepare(problem: Problem, ctx: Context) -> Kit:
    """Build the independent kit (saved under <run>/a5_private/). Verifies its own verifier against the
    published checker on whatever solutions it can produce for its tiny cases (e.g. its brute-force
    optimum); a disagreement is recorded in kit.notes and handled as HOLD evidence later."""
    raise NotImplementedError


def verify(problem: Problem, kit: Kit, case: Case, solution_path: str, ctx: Context) -> dict:
    """Run A5's verifier in the algorithm environment: {"feasible": bool, "objective": float|None,
    "violations": [str], "error": str|None}."""
    raise NotImplementedError


def review_formulation(problem: Problem, kit: Kit, formulation: Formulation, ctx: Context) -> Review:
    """C0: missing or over-restrictive constraints, domains, objective, ability to reconstruct a valid
    output. Findings owned by the formulation's author."""
    raise NotImplementedError


def review_first_run(problem: Problem, kit: Kit, formulation: Formulation, candidate: Candidate,
                     report: Report, ctx: Context) -> Review:
    """C1, the first-instance protocol: reproduce (record version, input, limits, status, raw decisions,
    objective, runtime), check feasibility requirement by requirement and recompute the objective
    independently, challenge the model on tiny cases, isolate the cause (statement vs equations vs code vs
    serialized output) and minimize any failing example, then issue one report with separate actions for
    A1 and A2 (sent to both even on PASS). `report` covers the first public case and kit.tiny."""
    raise NotImplementedError


def review_baseline(problem: Problem, kit: Kit, formulation: Formulation, candidate: Candidate,
                    report: Report, ctx: Context) -> Review:
    """C2: all public cases, tiny and regression cases, stress cases (A5's private set), time and memory,
    earlier failures. A feasible solution worse than a known optimum is a performance gap, not a defect.
    Failed stress cases disclosed for repair are listed in review.evidence["disclosed"] (case names)."""
    raise NotImplementedError


def review_candidate(problem: Problem, kit: Kit, incumbent: Candidate, candidate: Candidate,
                     comparison: dict, ctx: Context, *, checkpoint: str = "C3") -> Review:
    """C3 (a candidate could replace the incumbent, or a surprising result) / C4 (integration or a new cut
    family): regressions, unexplained gains, changed assumptions, resource use, validity, variable mapping,
    compatibility with the fallback. `comparison` holds the four-way table and per-case results."""
    raise NotImplementedError


def review_validity(problem: Problem, kit: Kit, formulation: Formulation, family: str, argument: str,
                    evidence: dict, ctx: Context) -> Review:
    """C4 for one A4 inequality family: is the validity argument a proof covering its stated assumptions?
    `evidence` has the validator's refutations / certificates. PASS only for a sound proof; HOLD when the
    argument is incomplete (the family stays a research hypothesis, outside the verified solver)."""
    raise NotImplementedError


def review_release(problem: Problem, kit: Kit, candidate: Candidate, native: Report, docker: Report | None,
                   ctx: Context) -> Review:
    """C5: clean rerun of the exact package: public tests (Docker), held-out tests (native), dependency
    check. Mostly deterministic; PASS or REVISE (revert to the last verified version)."""
    raise NotImplementedError


def disclose(problem: Problem, kit: Kit, names: list[str], ctx: Context) -> Kit:
    """Turn disclosed stress cases into REGRESSION cases and replace each with a fresh unseen stress case
    from A5's private generator. Returns the updated kit (saved)."""
    raise NotImplementedError
