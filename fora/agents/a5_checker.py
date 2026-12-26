"""A5 - independent checker and critic (architecture sections 1, 4, 5). Owner: A5 agent.

Starts from the problem specification only (Problem.spec_text(), schemas, limits) in a separate model
context and writes, BEFORE reading A1's model or A2's code: required invariants, its own verifier (an
independent objective/feasibility recomputation), tiny hand-checkable instances with expected outcomes
(by enumeration / hand proof / an independent exact model), and a private stress generator with held-out
stress cases. Reviews at checkpoints C0-C5, gives separate feedback to each owner, distinguishes
observations from hypotheses, never edits a solver and never relaxes a test to obtain a pass.
Decisions: PASS (stated checks passed; list untested assumptions), REVISE (reproducible defect; owner and
retest), HOLD (inconclusive, incomplete validity argument, or independent checks disagree).

How a review is made: deterministic evidence first (published-checker status per case, A5's verifier
verdict and objective per kept solution, tiny expected vs observed), then ONE model critique that receives
the evidence and attributes causes. The critique may add findings and raise the decision; it can never
turn a reproducible defect or a checker/verifier disagreement into a PASS.

Files: <run>/a5_private/ (kit.json, verifier.py, tiny.py, generator.py, tiny/, cases/, checks.json,
state.json, reviews/ with the per-case details of held-out cases), <run>/reviews/<checkpoint>-<n>.json
(the shareable review record; held-out case names never appear in it unless disclosed).
All A5 code runs in the algorithm environment through fora/agents/a5_runner.py (engine.run_helper).
"""

from __future__ import annotations

import ast
import difflib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from fora import combined, coverage, engine, feasibility, generator_quality, instances, llm, recompute, safety
from fora import strategy as strategies
from fora.problem import instance_stats
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, HOLD, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK,
                        PASS, PUBLIC, REGRESSION, REVISE, STRESS, TIMEOUT, TINY, TOO_LARGE, TRAIN, VALIDATION, BudgetExceeded,
                        Candidate, Case, Context, Finding, Formulation, Kit, Problem, Report, Review, RunResult,
                        better, digest)

RUNNER = Path(__file__).resolve().with_name("a5_runner.py")
TOL = 1e-6  # relative tolerance for objective comparisons
EXAMPLE_BYTES = 20_000  # raw instances smaller than this may appear in A5's own prompts
CODE_CHARS = 60_000  # candidate code shown to the critique
REASKS = 2  # bounded re-asks for a malformed reply
VERIFY_SECONDS = 120  # per verified solution
BRUTE_SECONDS = 30  # per tiny instance
TINY_TIME_LIMIT = 10  # solver time limit on tiny cases (capped by the public limits)
FAIL_TO_RUN = {CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE}
AUTHORS = ("A1", "A2", "A3", "A4")
RANK = {PASS: 0, HOLD: 1, REVISE: 2}
SEVERITIES = ("critical", "major", "minor")

SYSTEM = (
    "You are A5, the independent checker and critic in a team that builds solvers for optimization problems "
    "(OR). You never write or edit solvers and never relax a test to obtain a pass. You derive expectations "
    "from the problem statement alone, test every claim against evidence, and keep direct observations "
    "separate from hypotheses about their causes. Follow the challenge's statement and schemas exactly. "
    "Reply in exactly the requested format."
)

VERIFIER_TASK = """# Task: invariants and an independent verifier
Using ONLY the specification above, write:

1. The required invariants: every hard requirement a valid solution must satisfy, the variable domains,
   how the objective is computed (direction, signs, units, penalties, constants, rounding) and what the
   output must contain. Give each an id I1, I2, ... and a kind: constraint | domain | objective | output.

2. A verifier module (Python standard library and numpy only) defining
       verify(instance: dict, solution: dict) -> {"feasible": bool, "objective": float | None, "violations": [str]}
   It independently recomputes feasibility and the objective from the solution's DECISIONS alone: check
   every invariant, including the solution's structure against the solution schema (missing, unknown or
   duplicated ids, wrong types, missing required fields). Where the schema maps ids to quantities, an entry
   left out means zero unless the statement says every entry must be listed. Compare numbers with a
   tolerance: a constraint is violated only when it is off by more than 1e-6 * max(1, |right-hand side|)
   (floating-point rounding is not a violation). "objective" is the value recomputed from the decisions
   (None only if the decisions cannot be read). Do NOT compare with the reported objective_value: the
   framework does that. "violations" lists each violated invariant with its id and concrete numbers
   (at most 20). It must never raise (catch errors and report them as violations), must not print, read
   or write files, or use the network or processes, and must run in near-linear time: instances can be
   large.

Reply with exactly two fenced blocks, in this order:
```json
{"invariants": [{"id": "I1", "kind": "constraint", "text": "..."}]}
```
```python
# the verifier module
```"""

TINY_TASK = """# Task: tiny hand-checkable cases with proven outcomes
Using ONLY the specification above, write a Python module (standard library and numpy only) defining:

    tiny_instances() -> list of {{"name": str, "instance": dict, "why": str}}
        Exactly {n} tiny instances with exactly the structure of the public instances (same keys, types and
        nesting; only sizes and values differ), small enough that every possible solution can be enumerated
        in under 5 seconds of pure Python. Make them hand-checkable and diverse: e.g. one where the obvious
        greedy choice is wrong, one where a constraint is exactly tight at the optimum, one with ties or a
        forced decision, one that exercises optional or rarely used fields of the schema. All must be valid
        inputs; prefer feasible instances. "name" is a short identifier [a-z0-9_]; "why" says what it tests.

    brute_force(instance: dict) -> {{"feasible": bool, "objective": float | None, "solution": dict | None, "why": str}}
        Exhaustive enumeration of every candidate solution (no heuristics, no solver libraries), checking
        every hard requirement of the statement and computing the objective independently. Returns an
        optimal solution in the solution-schema format (including objective_value) and its objective, or
        feasible false with the reason when enumeration proves no feasible solution exists.

No printing, files, network or processes. Reply with one fenced python block containing the module."""

STRESS_PURPOSE = (
    "hard but feasible held-out stress instances for the final checks: far larger than the public ones (up to "
    "the largest realistic size and beyond when asked: no size is too large), tighter (resources and capacities close to binding, many competing choices, "
    "few feasible alternatives), every optional constraint family of the statement present and active, and "
    "edge cases (extreme value ranges, ties); always return a planted feasible witness"
)
# Sealed held-out sets (architecture section 7), as knob levels for the contract-2 generator of fora.instances.
# C2 uses STRESS; every C5 release check draws a FRESH final set (new seeds, never seen before) from FINAL.
STRESS_KNOBS = [
    {"size": 0.7, "density": 0.8, "tightness": 0.9, "hardness": 0.8, "features": "all"},
    {"size": 1.0, "density": 0.6, "tightness": 0.7, "hardness": 0.6, "features": "all"},
]
FINAL_KNOBS = [
    {"size": 0.85, "density": 0.7, "tightness": 0.95, "hardness": 0.8, "features": "all"},
    {"size": 1.0, "density": 0.9, "tightness": 0.8, "hardness": 0.7, "features": "all"},
]
SEED_BLOCKS = {"stress": 50_000_000, "final": 60_000_000,  # disjoint from A6's blocks (fora/agents/a6_adversary.py)
               "cross": 70_000_000,  # the cross-track check's shared sealed cases (fora/tracks.py)
               VALIDATION: 80_000_000, ADV_VALIDATION: 90_000_000,  # A5's validation suites (fora/suites.py)
               "final_typical": 100_000_000,  # the typical case of each C5 final suite
               # a first release's qualification suites (fora.coordinator._Run.qualify): drawn apart from the
               # comparison's suites, so the suites frozen before search stay for the comparison they were made for
               f"qualification_{VALIDATION}": 110_000_000, f"qualification_{ADV_VALIDATION}": 120_000_000}

# Validation suites (amendment P0·3). Two generators of A5's own, each written in a fresh context from the
# specification alone, with a construction method of its own: independent of A6's training generator (another
# role and context, another prompt and construction method) and of each other. Every case needs a witness the
# published checker accepts (and judges within its time and memory allowance, fora.instances).
VALIDATION_PURPOSE = (
    "ordinary validation instances TYPICAL of how the private test instances of this problem are drawn: realistic "
    "sizes from the public instances' size up to a few times it, realistic value distributions and structure, and "
    "the optional fields and constraint families of the statement used the way real instances would use them "
    "(present and active in some instances, absent in others); a mix of loose and tight resources, no deliberate traps"
)
ADVERSARIAL_PURPOSE = (
    "adversarial validation instances: DIFFICULT but feasible: difficult choices (several competing feasible "
    "solutions of near-equal cost, cheap-looking decoy options that cannot be completed feasibly, near-ties, "
    "symmetry), tight constraints (binding limits at or just beyond what the best planted solution uses) and every "
    "optional constraint family and optional field of the statement present and ACTIVE"
)
CONSTRUCTIONS = {
    VALIDATION: (
        "Construction method (sample, then construct): sample the instance FIRST from realistic distributions that "
        "resemble the public instances, without planting a solution; THEN construct a feasible solution for the "
        "sampled instance with your own constructive procedure (for example a greedy that honours every hard "
        "constraint family, followed by a repair step). Where the construction cannot complete, relax only the "
        "binding limits it violates (just enough slack; more at low tightness) and construct again, until the "
        "solution is feasible."),
    ADV_VALIDATION: (
        "Construction method (several planted solutions and decoys): build the instance around AT LEAST TWO complete "
        "feasible solutions of different structure and near-equal cost that you plant; the cheapest one is the "
        "witness. Add decoy options that look cheaper locally but cannot be completed feasibly or break a side "
        "constraint, then tighten every binding limit to the witness's own usage (as tightness says). Renumber and "
        "shuffle ids consistently so that list positions and ids reveal nothing about the witness."),
}
SUITES = {
    VALIDATION: {"role": "a5:validation", "folder": "validation", "prefix": "val", "purpose": VALIDATION_PURPOSE,
                 "family": "A5 ordinary (sample, then construct)"},
    ADV_VALIDATION: {"role": "a5:adversarial", "folder": "adversarial", "prefix": "hard", "purpose": ADVERSARIAL_PURPOSE,
                     "family": "A5 adversarial (several planted solutions, decoys, tight limits)"},
}
# Knob levels (fora.instances contract 2); fora.toml [data] validation / adversarial_validation override them.
# One more case than each suite's minimum (3 and 2), so that a case without a verified witness can be dropped.
SUITE_KNOBS = {
    VALIDATION: [
        {"size": 0.0, "density": 0.5, "tightness": 0.5, "hardness": 0.3, "features": "none"},
        {"size": 0.15, "density": 0.6, "tightness": 0.6, "hardness": 0.4, "features": "all"},
        {"size": 0.45, "density": 0.5, "tightness": 0.6, "hardness": 0.5, "features": "none"},
        # plan task 3: one case at the relevant scale (level 1 = this generator's SIZE_MAX, the statement's largest
        # realistic instance), drawn by A5's own generator: the scored suites see scale, not only small cases (the
        # number of cases, which the paired planner's comparison estimate counts, is unchanged)
        {"size": 1.0, "density": 0.4, "tightness": 0.7, "hardness": 0.5, "features": "all"},
    ],
    ADV_VALIDATION: [
        {"size": 0.5, "density": 0.8, "tightness": 0.95, "hardness": 0.9, "features": "all"},
        {"size": 0.3, "density": 1.0, "tightness": 1.0, "hardness": 1.0, "features": "all"},
        {"size": 1.0, "density": 0.6, "tightness": 0.85, "hardness": 0.8, "features": "all"},
    ],
}
FINAL_TYPICAL_KNOBS = [{"size": 0.25, "density": 0.5, "tightness": 0.65, "hardness": 0.5, "features": "all"}]
_SUITE_SEED_LOCK = threading.Lock()

FORMAT = """Reply with one ```json block and nothing else:
{{
  "decision": "PASS" | "REVISE" | "HOLD",
  "attributions": {{"D1": {{"owner": "<owner>", "hypothesis": "<suspected cause>", "requirement": "<R id or null>", "retest": "<how to retest>"}}}},
  "findings": [{{"owner": "<owner>", "observation": "<what you directly see>", "hypothesis": "<suspected cause or null>",
                "requirement": "<R id or null>", "severity": "critical" | "major" | "minor", "confirmed": true | false,
                "witness": "<case name or null>", "retest": "<how to retest>",
                "instance": <null, or a small complete input instance object (only where the task asks for one)>}}],
  "feedback": {{"<owner>": "<the separate, concrete action for that owner>"}},
  "untested": ["<an assumption the evidence did not test>"],
  "summary": "<two sentences>"
}}
Owners allowed: {owners}. Attribution owners may join two authors with "+", e.g. "A1+A2".
Rules: "attributions" covers the deterministic findings D<k> listed above (omit the object when there are
none); "findings" holds only NEW issues you see by reading (never repeat a D<k>); "confirmed" is true only
when the issue is directly visible in the text or code or demonstrated by the evidence, otherwise it is a
hypothesis; "feedback" must have a non-empty entry for {required}; a PASS must list at least one
"untested" assumption; a REVISE needs at least one finding or attribution with a concrete retest."""

REPRODUCE_RULE = """Reproduction rule (design: REVISE needs a reproducible defect). A new finding about the candidate's
behaviour that the run evidence above does not already show must carry "instance": one small, complete
input with exactly the structure of the public instances (same keys, types and nesting), with values in
the ranges the statement and the public instances suggest, on which you expect the candidate to fail
(crash, timeout, no or invalid output, a solution the checks reject, or an objective better than the proven
optimum). The framework runs the candidate, the published checker, A5's verifier and A5's exhaustive
enumeration on it. Only a reproduced failure confirms the finding (it then becomes a permanent regression
case); a finding without an instance, or whose instance does not fail, is recorded as an unreproduced
hypothesis and cannot make the decision REVISE. Inputs the statement or the public instances never suggest
(extreme magnitudes, signs or sizes) belong in "untested", not in findings."""

TASKS = {
    "C0": """# Task: checkpoint C0, formulation review
Examine the formulation against the statement and A5's invariants, requirement by requirement:
(1) missing constraints: illegal decisions the model accepts; (2) over-restrictive constraints: legal
decisions it excludes; (3) variable domains (integrality, bounds, units); (4) the objective (direction,
signs, units, penalties, constants, rounding); (5) whether a valid output in the solution schema can be
reconstructed from the variables; (6) whether model_kind (exact, relaxation, restriction) is honest.
Challenge the model on A5's tiny cases: would its optimum equal the proven optimum, and does it admit
the proven optimal solution? Do not judge method choice or speed. Model defects belong to {author}.
Judge the model on the inputs the statement and the public instances suggest: a concern that needs inputs
they never suggest (extreme magnitudes, signs or sizes, floating-point limits) belongs in "untested", not in
findings, and is no reason to REVISE.""",
    "C1": """# Task: checkpoint C1, first runnable solver (first-instance protocol)
(1) Reproduce: the run evidence records the version, inputs, limits, statuses, raw decisions, objectives
and runtimes. (2) Check feasibility: trace each hard requirement against the returned decisions and A5's
independent recomputation. (3) Challenge the model on the tiny cases: proven optimum versus observed.
(4) Isolate the cause of every deterministic finding: statement vs A1's equations (owner A1), equations
vs A2's code, decoding or serialization (owner A2), or both ("A1+A2"); a disagreement between A5's
verifier and the published checker may be A5's own error (owner A5). (5) Issue the critique with a
separate, concrete action for A1 AND for A2, even on PASS. (6) Define the retest: the smallest failing
example, a nearby case that should pass, all regression cases and the public suite.
A feasible solution worse than a proven optimum is a performance gap, not a defect. An objective better
than a proven optimum, or an infeasible solution accepted by any check, is a correctness defect.
EMPTY decisions on an instance with a known feasible solution (a planted witness or a proven optimum) are
a feasibility-first defect, distinct from an infeasible answer: the construction gave up. Attribute it to
A2 when the method's feasibility strategy covers the instance's constraint families and the code does not
follow it, to A1 when the method or its feasibility strategy ignores a constraint family the statement
defines (optional families included), or to both.""",
    "C2": """# Task: checkpoint C2, baseline
Decide whether this candidate can be frozen as the verified baseline. Consider all public, tiny,
regression and held-out results (held-out cases appear only as S<k> unless disclosed), time used against
the limits, memory, earlier failures, and whether the tests are strong enough (forced choices, trivially
easy cases). Attribute every deterministic finding (A1 model, A2 code, A1+A2, or A5 when A5's own test
is suspect). A feasible solution worse than a proven optimum is a performance gap, not a defect. EMPTY
decisions on a case with a known feasible solution are a feasibility-first defect (owner as at C1).""",
    "C3": """# Task: checkpoint C3, a proposed change to the incumbent
Check for regressions against the incumbent, unexplained gains (could a gain come from an infeasible or
misreported solution, a changed assumption or a relaxed requirement?), resource use and preservation of
feasibility and the fallback. Owners: A3 (algorithm change), A4 (mathematical change), A2 (integration).""",
    "C4": """# Task: checkpoint C4, integration
Check the integrated candidate: validity of every added inequality family and its assumptions, the
variable mapping between the solver's model and the strengthening module, interactions with the solving
method, compatibility with the feasible fallback, regressions and resource use. Owners: A2
(integration), A4 (mathematical change), A3 (algorithm change).""",
}

VALIDITY_TASK = """# Task: checkpoint C4, validity of one inequality family
Judge whether the written argument PROVES that every inequality of the family is valid for every
integer-feasible solution of the formulation above, under the family's stated assumptions, and whether
those assumptions hold for this problem. A time-limited search that found no violation proves nothing.

Reply with one ```json block and nothing else:
{"verdict": "sound" | "flawed" | "incomplete",
 "assumptions": ["<assumption the argument relies on>"],
 "covered": true | false,
 "gaps": ["<missing step or unjustified claim>"],
 "counterexample": "<a feasible integer point the inequality would cut off, or null>",
 "feedback": "<the action for A4>"}
"sound" requires a complete proof, covered=true (the assumptions hold here) and no gaps; "flawed" means a
step is wrong (give the counterexample if you have one); otherwise "incomplete"."""

RELEASE_TASK = """# Task: checkpoint C5, independent release approval
The deterministic release checks above PASSED for exactly one frozen package (its full SHA-256 is given). You are
the independent release reviewer: you did not write this solver. Approve or withhold THESE BYTES only, from the
evidence shown: the replay of every public case natively and in the official Docker image, the required
regression cases, the fresh sealed final suite (counts only), the dependency check and the package source.
Approve (PASS) only when nothing in the evidence or the code contradicts a release: no unexplained failure,
no sign that the answer is not recomputed from the returned decisions, no forbidden dependency, no missing
time budget. HOLD when the evidence is incomplete for a release decision; REVISE when you see a concrete
defect (name the case or the code line). A test pass alone is not your approval: you must state it.

Reply with one ```json block and nothing else:
{"decision": "PASS" | "HOLD" | "REVISE",
 "sha256": "<the full 64-character SHA-256 of the package you approve, copied from above>",
 "parent": "<the package's parent, copied exactly from above>" | null (only when it is null above: say so explicitly),
 "findings": [{"observation": "<what you see>", "severity": "critical" | "major" | "minor"}],
 "untested": ["<an assumption the evidence did not test>"],
 "summary": "<two sentences>"}"""

MINIMIZE_TASK = """# Task: minimize a failing example
The candidate fails on the instance above. Propose up to 2 SMALLER instances with exactly the same
structure (same keys, types and nesting) that should still trigger the same failure, each small enough
for exhaustive enumeration. Reply with one ```json block and nothing else:
{"instances": [{"name": "<short id>", "instance": {...}, "why": "<what was removed and why the failure should persist>"}]}"""

AUDIT_TASK = """# Task: audit a disagreement in A5's own kit
A5's verifier (below) and the published competition checker disagree on solutions produced by <SOURCE>
(evidence below). Decide, from the statement alone, which reading is right. The published checker defines
feasibility for scoring in this track, so "checker_lax" needs a requirement the statement states explicitly
and the solution clearly violates. A violation within 1e-6 * max(1, |right-hand side|) is floating-point
rounding, and an entry left out of an id -> quantity map reads as zero unless the statement requires every
entry: in those cases the verifier is wrong.
Reply with a ```json block:
{"verdict": "verifier_wrong" | "checker_lax" | "unclear", "requirement": "<invariant id or statement quote>",
 "explanation": "<why, quoting the statement>"}
and, ONLY when the verdict is "verifier_wrong", a second ```python block with the corrected complete
verifier module (same verify(instance, solution) contract)."""


class _Unavailable(RuntimeError):
    """No valid model reply (budget spent, model failure or malformed replies after the re-asks)."""


# ---------------------------------------------------------------------------------------- utilities


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def _worst(a: str, b: str) -> str:
    return a if RANK[a] >= RANK[b] else b


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [{len(text) - limit} characters omitted] ...\n" + text[-half:]


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=lambda o: o.to_dict() if hasattr(o, "to_dict") else str(o)))
    return path


def _json_of(text: str) -> dict:
    return llm.extract_json(text)


def _code_of(text: str) -> str:
    return llm.extract_code(text)


def _checked_code(code: str, entry: str, arity: int, also: tuple = ()) -> str:
    """The module parses, defines the required functions and passes the safety filter (ValueError if not)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise ValueError(f"the module does not parse: {error}") from error
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, count in ((entry, arity), *also):
        node = functions.get(name)
        if node is None:
            raise ValueError(f"the module must define a top-level function {name}()")
        positional = len(node.args.posonlyargs) + len(node.args.args)
        if not positional - len(node.args.defaults) <= count <= positional:
            raise ValueError(f"{name}() must take {count} positional parameter(s)")
    try:
        safety.check(code, entry=entry, arity=arity)
    except safety.Unsafe as error:
        raise ValueError(f"the safety filter rejected the module: {error}") from error
    return code


def _ask(ctx: Context, role: str, messages: list[dict], parse, reasks: int = REASKS):
    """One model call with bounded re-asks on a malformed reply. Returns (parsed, conversation)."""
    messages = list(messages)
    error = ""
    for _ in range(reasks + 1):
        try:
            reply = ctx.ask(role, messages)
        except BudgetExceeded as failure:
            if ctx.budget.remaining_s() <= 0:
                raise  # the problem's deadline: the coordinator stops; a spent call allowance is only "unavailable"
            raise _Unavailable(f"{type(failure).__name__}: {str(failure)[:300]}") from failure
        except llm.LLMError as failure:
            raise _Unavailable(f"{type(failure).__name__}: {str(failure)[:300]}") from failure
        try:
            return parse(reply), messages + [{"role": "assistant", "content": reply}]
        except (ValueError, TypeError, KeyError, AttributeError) as failure:
            error = str(failure)[:1500]
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"Your reply was rejected: {error}\nReply again, complete, "
                                                     "in exactly the requested format."}]
    raise _Unavailable(f"no valid reply after {reasks + 1} attempts: {error}")


def _opt(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text and text.lower() not in ("null", "none") else None


# ------------------------------------------------------------------------------------------- files


def _private(ctx: Context) -> Path:
    return getattr(ctx, "private_root", ctx.run_dir) / "a5_private"  # fora.recompute passes a bare run_dir


def _module_file(ctx: Context, source: str, stem: str) -> Path:
    folder = _private(ctx) / "modules"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}-{digest(source)}.py"
    if not path.is_file():
        scratch = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        scratch.write_text(source)
        os.replace(scratch, path)
    return path


def _state(ctx: Context) -> dict:
    return _read_json(_private(ctx) / "state.json") or {}


def _save_state(ctx: Context, state: dict) -> None:
    _write_json(_private(ctx) / "state.json", state)


def _save_kit(ctx: Context, kit: Kit, *, tiny_source: str | None = None) -> None:
    folder = _private(ctx)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "verifier.py").write_text(kit.verifier)
    if kit.generator:
        (folder / "generator.py").write_text(kit.generator)
    if tiny_source is not None:
        (folder / "tiny.py").write_text(tiny_source)
    _write_json(folder / "invariants.json", kit.invariants)
    _write_json(folder / "kit.json", kit.to_dict())


def load_kit(run_dir: Path) -> Kit | None:
    """The saved kit of a run (<run>/a5_private/kit.json), or None if missing or malformed."""
    data = _read_json(Path(run_dir) / "a5_private" / "kit.json")
    if not isinstance(data, dict) or not isinstance(data.get("verifier"), str):
        return None
    try:
        kit = Kit.from_dict(data)
    except (TypeError, ValueError):
        return None
    if any(not isinstance(c.path, str) or (c.expected is not None and not isinstance(c.expected, dict))
           for c in kit.tiny):
        return None
    return kit


def _remember(ctx: Context, problem: Problem, kind: str, record: dict) -> None:
    if ctx.memory is None:
        return
    try:
        ctx.memory.add(kind, record, problem=problem.slug, private=True)
    except Exception as error:  # noqa: BLE001 - memory is an aid, never a reason to fail
        ctx.log(f"A5: private memory note failed: {error}")


def _reserve(ctx: Context, checkpoint: str) -> tuple[int, Path]:
    """The next free <run>/reviews/<checkpoint>-<n>.json (created exclusively)."""
    folder = ctx.run_dir / "reviews"
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        path = folder / f"{checkpoint}-{n}.json"
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            n += 1
            continue
        with os.fdopen(handle, "w") as file:
            json.dump({"checkpoint": checkpoint, "decision": None, "status": "in progress"}, file)
        return n, path


# ------------------------------------------------------------------ helpers in the algorithm env


def _run(ctx: Context, args: list, timeout: float) -> dict:
    return engine.run_helper(ctx.python, RUNNER, [str(a) for a in args], timeout=timeout)


def _no_verdict(reason: str) -> dict:
    return {"feasible": None, "objective": None, "violations": [], "error": reason}


def _verify_many(ctx: Context, source: str, jobs: list[tuple[str, str, str]], *,
                 seconds: float = VERIFY_SECONDS) -> dict[str, dict]:
    """A5's verifier on (key, instance path, solution path) jobs, in one helper process, `seconds` per job."""
    if not jobs:
        return {}
    if not (source or "").strip():
        return {key: _no_verdict("A5 has no verifier") for key, _, _ in jobs}
    module = _module_file(ctx, source, "verifier")
    with tempfile.TemporaryDirectory(prefix="fora-a5-") as scratch:
        jobs_file, out = Path(scratch) / "jobs.json", Path(scratch) / "out.json"
        jobs_file.write_text(json.dumps([{"key": k, "instance": str(Path(i).resolve()), "solution": str(Path(s).resolve())}
                                         for k, i, s in jobs]))
        run = _run(ctx, ["verify", module, jobs_file, out, seconds], timeout=seconds * len(jobs) + 30)
        data = _read_json(out) or {}
    reason = "the verifier timed out" if run["timed_out"] else "no verdict: " + run["output"][-600:]
    return {key: data[key] if isinstance(data.get(key), dict) else _no_verdict(reason) for key, _, _ in jobs}


def _brute(ctx: Context, module: Path, instance: str, solution_out: Path) -> dict:
    out = solution_out.with_name(solution_out.name.replace(".solution.json", "") + ".brute.json")
    run = _run(ctx, ["brute", module, instance, out, solution_out], timeout=BRUTE_SECONDS)
    data = _read_json(out)
    if not isinstance(data, dict):
        return {"error": f"brute_force did not finish within {BRUTE_SECONDS} s" if run["timed_out"]
                else "brute_force wrote no result: " + run["output"][-800:]}
    return data


_SIGNATURES: dict[str, list | None] = {}
_SIGNATURES_LOCK = threading.Lock()


def _signatures(problem: Problem) -> list | None:
    """Structural signatures of the public instances (None when unavailable). Cached per problem folder."""
    with _SIGNATURES_LOCK:
        if problem.root not in _SIGNATURES:
            _SIGNATURES[problem.root] = _compute_signatures(problem)
        return _SIGNATURES[problem.root]


def _compute_signatures(problem: Problem) -> list | None:
    out = []
    try:
        for case in problem.public:
            if Path(case.path).stat().st_size > 64 * 1024 * 1024:
                continue
            signature = instances.signature(json.loads(Path(case.path).read_text()))
            if signature not in out:
                out.append(signature)
    except Exception:  # noqa: BLE001 - no usable signature: structure is reported as unchecked
        return None
    return out or None


def _fits(sig, ref) -> bool:
    """Does signature `sig` (a generated instance) fit `ref` (a public instance)? Lenient where JSON is:
    int and float are both numbers, an empty list fits any list, a map's values may sit in a small dict."""
    if sig == ref or ref == "null" or sig == "null":
        return True  # null in a public instance marks an optional field that may be filled (schema coverage)
    numbers = ("int", "float")
    if sig in numbers and ref in numbers:
        return True
    if isinstance(ref, tuple) and len(ref) == 2 and ref[0] == "union":
        return any(_fits(sig, r) for r in ref[1])
    if not (isinstance(sig, tuple) and isinstance(ref, tuple) and len(sig) == 2 and len(ref) == 2):
        return False
    (a, x), (b, y) = sig, ref
    if a == b == "list" or a == b == "map":
        return x is None or y is None or _fits(x, y)
    if a == b == "dict":
        left, right = dict(x), dict(y)
        return set(left) == set(right) and all(_fits(left[k], right[k]) for k in left)
    if a == "dict" and b == "map":
        return all(_fits(v, y) for _, v in x)
    if a == "map" and b == "dict":
        return all(_fits(x, v) for _, v in y)
    return False


def _same_structure(value, signatures: list | None) -> bool:
    if signatures is None:
        return True
    try:
        sig = instances.signature(value)
        return any(_fits(sig, ref) for ref in signatures)
    except Exception:  # noqa: BLE001 - an unusable signature never blocks A5's own cases
        return True


def _tiny_limit(problem: Problem, ctx: Context) -> int:
    limit = int(ctx.settings.data.get("tiny_time_limit", TINY_TIME_LIMIT))
    return max(1, min([limit, *problem.time_limits]))


# ------------------------------------------------------------------------------------------ prepare


def _spec_context(problem: Problem) -> str:
    """A5's whole initial context: the specification, structural statistics of the public instances
    and, if small, the raw smallest public instance as a format example."""
    publics = list(problem.public)  # smallest first
    if len(publics) > 6:
        step = (len(publics) - 1) / 5
        publics = [publics[round(i * step)] for i in range(6)]
    parts = [problem.spec_text()]
    if publics:
        parts.append("## Structure of the public instances (summaries)\n" + "\n\n".join(instance_stats(c.path) for c in publics))
        smallest = Path(problem.public[0].path)
        if smallest.stat().st_size < EXAMPLE_BYTES:
            parts.append("## Format example: the smallest public instance (raw)\n```json\n" + smallest.read_text().strip() + "\n```")
    return "\n\n".join(parts)


def _invariants(data: dict) -> list[str]:
    rows = data.get("invariants")
    if not isinstance(rows, list) or not rows:
        raise ValueError('"invariants" must be a non-empty list')
    out = []
    for index, row in enumerate(rows, 1):
        if isinstance(row, str):
            row = {"text": row}
        if not isinstance(row, dict) or not str(row.get("text") or "").strip():
            raise ValueError(f"invariant {index} needs a non-empty text")
        ident = str(row.get("id") or "").strip()
        ident = ident if re.fullmatch(r"I\d+", ident) else f"I{index}"
        kind = str(row.get("kind") or "constraint").strip()
        out.append(f"{ident} [{kind}] {str(row['text']).strip()}")
    return out


def _make_verifier(problem: Problem, spec: str, ctx: Context):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": spec + "\n\n" + VERIFIER_TASK}]

    def parse(reply: str):
        return _invariants(_json_of(reply)), _checked_code(_code_of(reply), "verify", 2)

    try:
        (invariants, code), conversation = _ask(ctx, "a5:verifier", messages, parse)
        return invariants, code, conversation, []
    except _Unavailable as error:
        return [], "", None, [f"NO-VERIFIER: {error}"]


def _run_tiny(problem: Problem, ctx: Context, code: str, folder: Path, signatures, count: int) -> tuple[list[dict], list[str]]:
    module = _module_file(ctx, code, "tiny")
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "cases.json"
    run = _run(ctx, ["tiny", module, folder, out], timeout=150)
    data = _read_json(out)
    if not isinstance(data, dict):
        return [], [("tiny_instances() timed out" if run["timed_out"] else "tiny_instances() wrote nothing: ")
                    + run["output"][-800:]]
    if data.get("error"):
        return [], [f"tiny_instances() failed: {data['error']}"]
    problems, valid = [], []
    for row in data["cases"][:max(1, count)]:
        if not _same_structure(_read_json(Path(row["file"])), signatures):
            problems.append(f"instance {row['name']!r} does not have the structure of the public instances "
                            "(same keys, types and nesting required)")
        else:
            valid.append(row)
    with ThreadPoolExecutor(max_workers=max(1, ctx.workers)) as pool:
        results = list(pool.map(lambda r: _brute(ctx, module, r["file"], folder / f"{r['name']}.solution.json"), valid))
    rows = []
    for row, result in zip(valid, results):
        if result.get("error"):
            problems.append(f"brute_force on {row['name']!r} failed: {result['error']}")
        else:
            rows.append(row | {"brute": result})
    return rows, problems


def _make_tiny(problem: Problem, spec: str, ctx: Context, count: int):
    signatures = _signatures(problem)
    notes = [] if signatures is not None else ["STRUCTURE: no public signature available; tiny structure unchecked"]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": spec + "\n\n" + TINY_TASK.format(n=count)}]
    parse = lambda reply: _checked_code(_code_of(reply), "brute_force", 1, also=(("tiny_instances", 0),))  # noqa: E731
    repairs = int(ctx.settings.budget.get("repairs", 2))
    best_rows, best_code = [], ""
    for attempt in range(1 + max(0, min(2, repairs))):
        try:
            code, messages = _ask(ctx, "a5:tiny", messages, parse)
        except _Unavailable as error:
            notes.append(f"NO-TINY: {error}")
            break
        rows, problems = _run_tiny(problem, ctx, code, _private(ctx) / "tiny" / f"v{attempt + 1}", signatures, count)
        if len(rows) > len(best_rows) or not best_code:
            best_rows, best_code = rows, code
        if not problems:
            break
        if len(rows) >= max(1, (count + 1) // 2):  # usable: drop the failing cases, keep the rest
            notes += [f"TINY dropped: {p[:300]}" for p in problems]
            break
        messages.append({"role": "user", "content": "Running your module failed:\n" + "\n".join(problems)[-4000:]
                                                    + "\nReturn the corrected complete module in one ```python block."})
    return best_rows, best_code, notes


def _expect_one(problem: Problem, ctx: Context, verifier: str, name: str, instance: str, brute: dict):
    """Expected outcome of one tiny instance from its enumeration, cross-checked by the published checker
    and A5's verifier. Returns (expected, checker-vs-verifier dispute | None, internal note | None)."""
    why = brute.get("why") or ""
    if brute.get("feasible") is False:
        return ({"feasible": False, "objective": None, "source": "enumeration",
                 "why": why or "exhaustive enumeration found no feasible solution"}, None, None)
    solution, objective = brute.get("solution"), brute.get("objective")
    verdict = _verify_many(ctx, verifier, [(name, instance, solution)])[name] if verifier else None
    usable = verdict is not None and not verdict.get("error")
    if usable and isinstance(verdict.get("objective"), (int, float)) and solution and Path(solution).is_file():
        # The checker judges the enumerated decisions and the verifier's recomputed objective, not brute_force's
        # own arithmetic (a misread objective there would otherwise look like an infeasible solution).
        data = _read_json(Path(solution))
        if isinstance(data, dict) and data.get("objective_value") != verdict["objective"]:
            _write_json(Path(solution), data | {"objective_value": verdict["objective"]})
    check = engine.check(ctx.python, problem.checker, instance, Path(solution)) if problem.checker else None
    expected = {"feasible": None, "objective": None, "why": why, "source": "enumeration", "solution": solution,
                "checks": {"checker": None if check is None else {"status": check[0], "objective": check[2],
                                                                  "message": check[1][:200]},
                           "verifier": verdict}}
    dispute = internal = None
    if check is not None:
        status, message, value = check
        if usable and (status == OK) != (verdict["feasible"] is True):
            dispute = (f"{name}: published checker says {status} ({message[:160]}) but A5's verifier says feasible="
                       f"{verdict['feasible']} ({'; '.join(verdict['violations'][:3])}) on A5's enumerated solution")
        elif usable and status == OK and verdict["objective"] is not None and not _close(value, verdict["objective"]):
            dispute = f"{name}: objective of A5's enumerated solution: checker {value} vs A5's verifier {verdict['objective']}"
        if status == OK:
            expected["feasible"] = True
            if objective is not None and _close(objective, value):
                expected["objective"] = value
            else:
                internal = f"{name}: brute_force reports {objective} but the checker computes {value} for its solution; optimum unknown"
        elif not (usable and verdict["feasible"] is True):
            internal = f"{name}: the published checker rejects A5's enumerated solution ({message[:160]}); outcome unknown"
    elif usable:
        if verdict["feasible"] is True:
            expected["feasible"] = True
            if objective is not None and verdict["objective"] is not None and _close(objective, verdict["objective"]):
                expected["objective"] = verdict["objective"]
            else:
                internal = f"{name}: brute_force objective {objective} vs A5's verifier {verdict['objective']}; optimum unknown"
        else:
            internal = (f"{name}: A5's verifier rejects A5's own enumerated solution "
                        f"({'; '.join(verdict['violations'][:3])}); outcome unknown")
    else:
        expected["feasible"], expected["objective"] = True, objective
        internal = f"{name}: no independent check of the enumerated solution (no checker, no verifier verdict)"
    expected["disputed"] = dispute is not None
    return expected, dispute, internal


def _settle(problem: Problem, ctx: Context, rows: list[dict], verifier: str) -> dict:
    with ThreadPoolExecutor(max_workers=max(1, ctx.workers)) as pool:
        results = list(pool.map(lambda r: _expect_one(problem, ctx, verifier, r["name"], r["file"], r["brute"]), rows))
    return {row["name"]: result for row, result in zip(rows, results)}


def _fix_verifier(ctx: Context, conversation: list[dict] | None, message: str) -> str | None:
    if not conversation:
        return None
    messages = conversation + [{"role": "user", "content": message}]
    try:
        code, _ = _ask(ctx, "a5:verifier", messages, lambda r: _checked_code(_code_of(r), "verify", 2), reasks=1)
        return code
    except _Unavailable:
        return None


def _audit(problem: Problem, spec: str, ctx: Context, invariants: list[str], verifier: str, disputes: list[str],
           rows: list[dict], *, source: str = "A5's own exhaustive enumeration") -> dict | None:
    evidence = []
    label = "A5's enumerated solution" if source.startswith("A5's own") else "The solution"
    for row in rows:
        if not any(d.startswith(row["name"] + ":") for d in disputes):
            continue
        instance = Path(row["file"]).read_text()
        solution = Path(row["brute"]["solution"]).read_text() if row["brute"].get("solution") else "null"
        evidence.append(f"## {row['name']}\nInstance:\n```json\n{_clip(instance, 4000)}\n```\n"
                        f"{label}:\n```json\n{_clip(solution, 3000)}\n```")
    prompt = (spec + "\n\n# A5's invariants\n" + "\n".join(invariants) + "\n\n# A5's verifier\n```python\n"
              + _clip(verifier, CODE_CHARS) + "\n```\n\n# Disagreements\n" + "\n".join(disputes) + "\n\n"
              + "\n\n".join(evidence) + "\n\n" + AUDIT_TASK.replace("<SOURCE>", source))

    def parse(reply: str) -> dict:
        data = _json_of(reply)
        verdict = str(data.get("verdict") or "").strip()
        if verdict not in ("verifier_wrong", "checker_lax", "unclear"):
            raise ValueError('"verdict" must be verifier_wrong, checker_lax or unclear')
        code = _checked_code(_code_of(reply), "verify", 2) if verdict == "verifier_wrong" else None
        return {"verdict": verdict, "requirement": _opt(data.get("requirement")),
                "explanation": str(data.get("explanation") or "")[:1000], "code": code}

    try:
        return _ask(ctx, "a5:audit", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    parse, reasks=1)[0]
    except _Unavailable as error:
        return {"verdict": "unavailable", "explanation": str(error), "code": None, "requirement": None}


def _fix_tiny(problem: Problem, spec: str, ctx: Context, source: str, mismatched: list[str], audit: dict | None,
              count: int) -> tuple[list[dict], str] | None:
    """One repair of the tiny module when brute_force's objective disagrees with the published checker and A5's
    verifier on its own enumerated solutions (its optimum is then not proven). Returns (rows, source) or None."""
    reason = ("\n\nThe objective was audited against the statement: " + str(audit.get("explanation"))[:1200]
              if audit and audit.get("verdict") == "verifier_wrong" else "")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": (
        spec + "\n\n" + TINY_TASK.format(n=count) + "\n\n# Your previous module\n```python\n" + _clip(source, CODE_CHARS)
        + "\n```\n\n# Problem\nOn the solutions brute_force enumerated, its objective disagrees with the objective the "
        "published checker and A5's verifier recompute from the same decisions:\n" + "\n".join(mismatched)[:3000]
        + reason + "\nCorrect brute_force so that it optimizes and reports the objective exactly as the statement "
        "defines it, and return the complete module in one ```python block.")}]
    parse = lambda reply: _checked_code(_code_of(reply), "brute_force", 1, also=(("tiny_instances", 0),))  # noqa: E731
    try:
        code, _ = _ask(ctx, "a5:tiny", messages, parse, reasks=1)
    except _Unavailable:
        return None
    rows, _problems = _run_tiny(problem, ctx, code, _private(ctx) / "tiny" / "fixed", _signatures(problem), count)
    if not rows or len(rows) < max(1, (count + 1) // 2):
        return None
    return rows, code


def _find_witness(case: Case) -> Path | None:
    hinted = (case.expected or {}).get("witness")
    if hinted and Path(hinted).is_file():
        return Path(hinted)
    path = Path(case.path)
    folder, stem = path.parent, path.stem
    found = []
    for candidate in sorted(folder.rglob("*.json")):
        if candidate == path:
            continue
        rest = candidate.name[len(stem):].lower() if candidate.name.startswith(stem) else ""
        nested = candidate.stem == stem and "witness" in str(candidate.parent.relative_to(folder)).lower()
        if "witness" in rest or nested:
            found.append(candidate)
    return found[0] if found else None


def _stress_expectations(problem: Problem, ctx: Context, cases: list[Case], verifier: str) -> list[Case]:
    """Attach {"feasible": True, "witness": ...} to stress cases whose generator witness passes the
    published checker (or A5's verifier when there is no checker)."""
    out = []
    for case in cases:
        expected = dict(case.expected or {})
        witness = _find_witness(case)
        if witness is not None and expected.get("feasible") is not True:
            if problem.checker:
                status, message, value = engine.check(ctx.python, problem.checker, case.path, witness)
                accepted, how = status == OK, "the published checker"
            else:
                verdict = _verify_many(ctx, verifier, [("w", case.path, str(witness))])["w"]
                value, how = verdict.get("objective"), "A5's verifier"
                accepted = verdict.get("feasible") is True and value is not None
            if accepted:
                expected |= {"feasible": True, "witness": str(witness), "witness_objective": value,
                             "why": f"generator witness accepted by {how}"}
        out.append(replace(case, expected=expected or None))
    return out


def _witness_verifier(ctx: Context, source):
    """A callable(instance_path, solution_path) -> verdict for instances.generate/make, backed by A5's
    verifier (`source` is the code or a zero-argument function returning it, e.g. a pending future).
    Raises when A5 has no verdict, so that a witness stays unverified rather than rejected. A context that names the
    kits that judge (Context.kit_runs) has its witnesses judged by all of them (fora.recompute)."""
    both = recompute.witness_verifier(ctx) if ctx.kit_runs else None
    if both is not None:
        return both

    def check(instance: str, solution: str) -> dict:
        code = source() if callable(source) else source
        verdict = _verify_many(ctx, code, [("witness", instance, solution)])["witness"]
        if verdict.get("error"):
            raise RuntimeError(f"A5's verifier gave no verdict: {verdict['error'][-300:]}")
        if verdict.get("feasible") is True and verdict.get("objective") is None:
            raise RuntimeError("A5's verifier recomputed no objective")  # else the witness's own claim would stand
        return verdict
    return check


def stress_knobs(ctx: Context, key: str) -> list[dict]:
    """Knob levels of a sealed set from fora.toml [data] (`stress` for C2, `final_stress` for C5)."""
    default = STRESS_KNOBS if key == "stress" else FINAL_KNOBS
    value = (ctx.settings.data or {}).get(key)
    return [dict(k) for k in value] if isinstance(value, list) and value and isinstance(value[0], dict) else \
        [dict(k) for k in default]


def _generate_stress(problem: Problem, ctx: Context, seed: int, verifier) -> tuple[list[Case], str, list[str]]:
    """A5's private generator (role a5:stress, through instances.make with its repairs; knob contract) and its
    sealed C2 set. make() leaves the chosen generator source in out_dir/generator.py. Schema features no public
    instance exercises are listed for the generator, and a set that leaves one unexercised is repaired."""
    out = _private(ctx) / "cases"
    repairs = max(0, min(2, int(ctx.settings.budget.get("repairs", 2))))
    schema = coverage.schema_features(problem)

    def assess(cases: list[Case]) -> list[str]:
        return coverage.gaps_for(problem, ctx, cases, [], None)

    try:
        cases = instances.make(problem, ctx, role="a5:stress", purpose=STRESS_PURPOSE, kind=STRESS,
                               knobs=stress_knobs(ctx, "stress"), out_dir=out, seed=SEED_BLOCKS["stress"] + seed,
                               repairs=repairs, features=coverage.schema_text(schema), assess=assess if schema else None,
                               prefix="stress",
                               verifier=None if problem.checker else _witness_verifier(ctx, verifier))
    except Exception as error:  # noqa: BLE001 - GeneratorFailed, budget, model failure: no stress cases
        return [], _read_text(out / "generator.py"), [f"NO-STRESS: {type(error).__name__}: {str(error)[:500]}"]
    code = _read_text(out / "generator.py")
    notes = [] if code else ["STRESS generator source not found in the generator's output folder"]
    record = _read_json(out / "generator.json") or {}
    if record.get("problems"):
        notes.append("STRESS generator problems: " + "; ".join(map(str, record["problems"]))[:800])
    return list(cases), code, notes


def _read_text(path: Path) -> str:
    try:
        return Path(path).read_text()
    except OSError:
        return ""


def final_stress(problem: Problem, kit: Kit, ctx: Context, *, attempt: int) -> list[Case]:
    """A FRESH sealed stress set for one C5 release check: A5's private generator run on new seeds (no model
    call), named final<attempt>-k<i>-<seed>, witnesses checked by the published checker (else A5's verifier).
    Never the C2 set. Empty when A5 has no generator."""
    if not kit.generator:
        return []
    state = _state(ctx)
    seed = SEED_BLOCKS["final"] + int(state.get("seed", 0)) + 1000 * int(attempt)
    folder = _private(ctx) / "final" / str(attempt)
    try:
        cases, problems = instances.generate(problem, kit.generator, ctx, kind=STRESS, knobs=stress_knobs(ctx, "final_stress"),
                                             out_dir=folder, seed=seed, prefix=f"final{attempt}",
                                             verifier=None if problem.checker else _witness_verifier(ctx, kit.verifier))
    except Exception as error:  # noqa: BLE001 - no final set: C5 records the gap
        cases, problems = [], [f"{type(error).__name__}: {error}"]
    if problems:
        _write_json(folder / "problems.json", problems)
    taken = {c.name for c in [*kit.tiny, *kit.regression, *kit.stress]}
    cases = [c for c in cases if c.name not in taken]
    cases = _stress_expectations(problem, ctx, cases, kit.verifier)
    ctx.log(f"A5: fresh final stress set {attempt}: {len(cases)} case(s), "
            f"{sum(1 for c in cases if (c.expected or {}).get('feasible'))} with a witness")
    return cases


def draw_sealed(problem: Problem, kit: Kit, ctx: Context, *, out_dir: Path, seed: int, prefix: str,
                knobs: list[dict] | None = None) -> list[Case]:
    """Fresh sealed cases from A5's private generator for evidence outside the kit's own run (the cross-track
    check, fora/tracks.py): seeds in the "cross" block (never C2's or a C5's), the `final_stress` knobs by
    default, witnesses checked by the published checker (else A5's verifier). No model call. Empty when the
    kit has no generator."""
    if not kit.generator:
        return []
    try:
        cases, problems = instances.generate(problem, kit.generator, ctx, kind=STRESS,
                                             knobs=knobs or stress_knobs(ctx, "final_stress"), out_dir=Path(out_dir),
                                             seed=SEED_BLOCKS["cross"] + int(seed), prefix=prefix,
                                             verifier=None if problem.checker else _witness_verifier(ctx, kit.verifier))
    except Exception as error:  # noqa: BLE001 - no cases from this generator: the caller records the gap
        cases, problems = [], [f"{type(error).__name__}: {error}"]
    if problems:
        _write_json(Path(out_dir) / "problems.json", problems)
    return _stress_expectations(problem, ctx, list(cases), kit.verifier)

def suite_knobs(ctx: Context, kind: str) -> list[dict]:
    """Knob levels of a validation suite ([data] validation / adversarial_validation, else SUITE_KNOBS)."""
    value = (ctx.settings.data or {}).get(kind)
    return [dict(k) for k in value] if isinstance(value, list) and value and isinstance(value[0], dict) else \
        [dict(k) for k in SUITE_KNOBS[kind]]


def _suite_seed(ctx: Context) -> int:
    """A5's own seed for its suites (a5_private/suites/seed.json), drawn once per run folder."""
    path = _private(ctx) / "suites" / "seed.json"
    with _SUITE_SEED_LOCK:
        found = _read_json(path)
        if isinstance(found, dict) and isinstance(found.get("seed"), int):
            return found["seed"]
        seed = int(digest(f"{ctx.run_dir}:suites:{time.time()}"), 16) % 1_000_000
        _write_json(path, {"seed": seed})
        return seed


def suite_construction(ctx: Context, kind: str) -> str:
    """Independent validation designs fixed before seeing any contender. Keep the same draw and witness budgets."""
    original = CONSTRUCTIONS[kind]
    folders = tuple(combined.VERIFIERS.values())
    if ctx.run_dir.name not in folders or not combined.author_policy(ctx.settings):
        return original
    if ctx.run_dir.name == folders[0]:
        distribution = (
            "Preserve the problem's natural joint distribution. Infer units, correlations, sparsity, variability "
            "and relative constraint scales from the statement and public structure. Scale counts without "
            "changing those relationships. Sample fresh values and never copy a public input.")
    else:
        distribution = (
            "Test plausible changes in the joint distribution. Across seeds vary concentration and correlations, "
            "clustered versus diffuse demand or costs, and which resources compete. Choose analogues appropriate "
            "to this problem. Respect the specified scale, feature and difficulty levels and all domain limits.")
    return original + "\n" + distribution + (
        " Ensure there are genuine tradeoffs at each scale. Avoid constructions where the witness is the only "
        "feasible choice or every choice has the same objective when the specification permits alternatives. "
        "Construct a strong feasible reference with an independent improvement pass inside the generator budget.")


def suite_generator(ctx: Context, kind: str) -> str:
    """The source of A5's generator for a suite kind ("" when it was not written yet)."""
    return _read_text(_private(ctx) / "suites" / SUITES[kind]["folder"] / "generator.py")


def draw_suite(problem: Problem, kit: Kit | None, ctx: Context, kind: str, *, draw: int, write: bool = True,
               verifier=None, knobs: list[dict] | None = None, as_kind: str | None = None, label: str | None = None,
               prefix: str | None = None, block: int | None = None, neutral_pilot: bool = False) -> tuple[list[Case], dict]:
    """Cases from A5's own generator for a validation suite (kind VALIDATION or ADV_VALIDATION), as (cases, info).
    The first draw of a run writes the generator (role a5:validation or a5:adversarial; fresh context, the
    specification and the public instances' structure only; its own construction method; repaired when it leaves
    a schema feature unexercised) unless `write` is false; later draws run it on fresh seeds (no model call).
    Witnesses are checked by the published checker (A5's verifier without one; `verifier` may be its source or a
    function returning it) and judged within the checker's allowance (fora.instances). `as_kind`, `knobs`,
    `prefix`, `block` and `label` reuse a generator for another purpose (the typical case of a C5 final suite:
    as_kind STRESS). Both combined runs and the neutral pilot assess scored batches before measurement.
    info = {"role", "family", "construction", "version", "path", "seed", "draw", "knobs", "quality"?,
    "problems", "cases": {name: generation record}, "error"?}. Never raises (an empty list on failure)."""
    spec = SUITES[kind]
    folder = _private(ctx) / "suites" / spec["folder"]
    code_path = folder / "generator.py"
    knobs = [dict(k) for k in (knobs or suite_knobs(ctx, kind))]
    seed = int(block if block is not None else SEED_BLOCKS[kind]) + _suite_seed(ctx) + 1000 * int(draw)
    out = folder / (label or f"draw-{draw}")
    source = verifier if verifier is not None else (kit.verifier if kit else "")
    check = None if problem.checker else _witness_verifier(ctx, source)
    construction = suite_construction(ctx, kind)
    quality = (neutral_pilot or combined.enabled(ctx.settings)) and as_kind in (None, VALIDATION, ADV_VALIDATION)
    info = {"role": spec["role"], "family": spec["family"], "construction": construction,
            "independent_of": "A6's training generator (other role, context, prompt and construction method)",
            "path": str(code_path), "seed": seed, "draw": int(draw), "knobs": knobs, "problems": []}
    code = _read_text(code_path)
    try:
        if not code:
            if not write:
                return [], info | {"error": "no generator written for this suite kind"}
            schema = coverage.schema_features(problem)

            def assess(found):
                issues = generator_quality.assess(problem.slug, found)["problems"] if quality else []
                if schema:
                    issues += coverage.gaps_for(problem, ctx, found, [], None)
                return issues

            repairs = max(0, min(2, int(ctx.settings.budget.get("repairs", 2))))
            cases = instances.make(problem, ctx, role=spec["role"], purpose=spec["purpose"], kind=as_kind or kind,
                                   knobs=knobs, out_dir=out, seed=seed, repairs=repairs,
                                   features=coverage.schema_text(schema), construction=construction,
                                   assess=assess if schema or quality else None,
                                   prefix=prefix or spec["prefix"], verifier=check)
            code = _read_text(out / "generator.py")
            if code:
                folder.mkdir(parents=True, exist_ok=True)
                code_path.write_text(code)
            info["problems"] = list((_read_json(out / "generator.json") or {}).get("problems") or [])[:5]
        else:
            cases, problems = instances.generate(problem, code, ctx, kind=as_kind or kind, knobs=knobs, out_dir=out,
                                                 seed=seed, prefix=prefix or spec["prefix"], verifier=check)
            info["problems"] = problems[:5]
    except BudgetExceeded:
        raise
    except Exception as error:  # noqa: BLE001 - GeneratorFailed, model failure: no cases from this generator
        return [], info | {"error": f"{type(error).__name__}: {str(error)[:400]}"}
    records = instances.records(out)
    info |= {"version": digest(code) if code else None,
             "cases": {c.name: {k: (records.get(c.name) or {}).get(k) for k in ("seed", "knobs", "levels", "measures",
                                                                              "checker_seconds", "checker_mb")}
                       for c in cases}}
    ctx.log(f"A5: {kind} draw {draw}: {len(cases)} case(s), "
            f"{sum(1 for c in cases if (c.expected or {}).get('feasible') is True)} with a verified witness")
    if quality:
        check = generator_quality.assess(problem.slug, cases)
        info["quality"] = check
        if check["problems"]:
            info["problems"] += check["problems"]
            ctx.log(f"A5: {kind} draw {draw} withheld by generator quality check")
            return [], info | {"error": "generator quality: " + " ".join(check["problems"])}
    return list(cases), info


def disclose_cases(kit: Kit, cases: list[Case], ctx: Context, *, why: str) -> Kit:
    """Failures of a closed validation suite become REGRESSION cases (copied out of a5_private, witness kept; the
    suite id is dropped: the case no longer counts as validation). Returns the updated kit (saved)."""
    shared = ctx.run_dir / "cases" / "regression"
    shared.mkdir(parents=True, exist_ok=True)
    taken = {c.name for c in (*kit.tiny, *kit.regression, *kit.stress)}
    moved = []
    for case in cases:
        if case.name in taken:
            continue
        row = _as_regression(case, shared)
        moved.append(replace(row, expected=dict(row.expected or {}) | {"why": f"{why}; " + str((row.expected or {}).get("why", ""))}))
        taken.add(case.name)
    if not moved:
        return kit
    updated = replace(kit, regression=[*kit.regression, *moved],
                      notes="\n".join(filter(None, [kit.notes, f"DISCLOSED validation {', '.join(c.name for c in moved)} -> regression"])))
    _save_kit(ctx, updated)
    return updated


def _tiny_cases(problem: Problem, ctx: Context, rows: list[dict], settled: dict) -> list[Case]:
    limit = _tiny_limit(problem, ctx)
    shared = ctx.run_dir / "cases" / "tiny"  # tiny cases are shareable regression evidence (not a5_private)
    shared.mkdir(parents=True, exist_ok=True)
    tiny = []
    for row in rows:
        expected, _, _ = settled[row["name"]]
        expected["why"] = (row.get("why") or "") + (f" | {expected['why']}" if expected.get("why") else "")
        path = shared / f"a5_{row['name']}.json"
        shutil.copyfile(row["file"], path)
        tiny.append(Case(name=f"a5_{row['name']}", path=str(path.resolve()), time_limit=limit, kind=TINY,
                         expected=expected))
    return tiny


def redraw_tiny(problem: Problem, kit: Kit, ctx: Context) -> Kit:
    """The kit with newly drawn tiny cases, settled by its unchanged verifier; the same kit when none was drawn."""
    rows, source, notes = _make_tiny(problem, _spec_context(problem), ctx, int(ctx.settings.data.get("tiny_cases", 4)))
    if rows:
        kit = replace(kit, tiny=_tiny_cases(problem, ctx, rows, _settle(problem, ctx, rows, kit.verifier)))
        _save_kit(ctx, kit, tiny_source=source)
    return replace(kit, notes="\n".join([kit.notes, "REDRAWN tiny cases", *notes]))


def prepare(problem: Problem, ctx: Context) -> Kit:
    """Build the independent kit (saved under <run>/a5_private/). Verifies its own verifier against the
    published checker on whatever solutions it can produce for its tiny cases (e.g. its brute-force
    optimum); a disagreement is recorded in kit.notes and handled as HOLD evidence later."""
    folder = _private(ctx)
    folder.mkdir(parents=True, exist_ok=True)
    spec = _spec_context(problem)
    count = int(ctx.settings.data.get("tiny_cases", 4))
    state = _state(ctx)
    if "seed" not in state:
        state["seed"] = int(digest(f"{problem.slug}:{ctx.run_dir}:{time.time()}"), 16) % 1_000_000
        state["next_seed"] = state["seed"] + 1000
        _save_state(ctx, state)
    ctx.log(f"A5: preparing the independent kit for {problem.slug}")
    with ThreadPoolExecutor(max_workers=3) as pool:  # three fresh, independent contexts
        verifier_job = pool.submit(_make_verifier, problem, spec, ctx)
        tiny_job = pool.submit(_make_tiny, problem, spec, ctx, count)
        stress_job = pool.submit(_generate_stress, problem, ctx, state["seed"], lambda: verifier_job.result()[1])
        invariants, verifier, conversation, notes = verifier_job.result()
        rows, tiny_source, tiny_notes = tiny_job.result()
        stress, generator, stress_notes = stress_job.result()
    notes = notes + tiny_notes + stress_notes

    settled = _settle(problem, ctx, rows, verifier) if rows else {}
    first = settled
    crashed = [f"{name}: {exp['checks']['verifier']['error']}" for name, (exp, _, _) in settled.items()
               if (exp.get("checks") or {}).get("verifier") and exp["checks"]["verifier"].get("error")]
    if verifier and crashed:
        fixed = _fix_verifier(ctx, conversation, "Your verifier crashed on valid solutions:\n" + "\n".join(crashed)[-4000:]
                              + "\nReturn the corrected complete verifier module in one ```python block.")
        if fixed:
            notes.append("REPAIRED verifier after a crash: " + crashed[0][:300])
            verifier = fixed
            settled = _settle(problem, ctx, rows, verifier)
    disputes = [d for _, d, _ in settled.values() if d]
    audit = None
    if disputes and verifier and ctx.settings.data.get("a5_audit", True):
        audit = _audit(problem, spec, ctx, invariants, verifier, disputes, rows)
        if audit.get("verdict") == "verifier_wrong" and audit.get("code"):
            before = disputes
            verifier = audit["code"]
            settled = _settle(problem, ctx, rows, verifier)
            disputes = [d for _, d, _ in settled.values() if d]
            notes.append(f"AUDIT verifier corrected ({audit.get('requirement')}): {audit['explanation'][:400]}; "
                         f"earlier disagreements: {' | '.join(before)[:600]}")
            amendment = (f"I-AUDIT [correction] {audit.get('requirement') or 'objective/feasibility'} corrected after "
                         f"auditing the published checker: {audit['explanation'][:300]}")
            invariants = [*invariants, amendment]
        else:
            notes.append(f"AUDIT {audit.get('verdict')} ({audit.get('requirement')}): {audit.get('explanation', '')[:400]}")
    mismatched = [i for _, _, i in settled.values() if i and "brute_force reports" in i]
    if mismatched and tiny_source and ctx.settings.data.get("a5_audit", True):
        fixed = _fix_tiny(problem, spec, ctx, tiny_source, mismatched, audit, count)
        if fixed is not None:
            rows, tiny_source = fixed
            settled = _settle(problem, ctx, rows, verifier) if rows else {}
            disputes = [d for _, d, _ in settled.values() if d]
            notes.append("REPAIRED brute_force objective after it disagreed with the checker and the verifier: "
                         + " | ".join(mismatched)[:400])
    notes += [f"DISAGREE {d}" for d in disputes]
    notes += [f"BRUTE {i}" for _, _, i in settled.values() if i]

    tiny = _tiny_cases(problem, ctx, rows, settled)
    stress = _stress_expectations(problem, ctx, stress, verifier)
    kit = Kit(invariants=invariants, verifier=verifier, tiny=tiny, stress=stress, generator=generator,
              notes="\n".join(notes))
    _save_kit(ctx, kit, tiny_source=tiny_source)
    _write_json(folder / "checks.json", {"first": {k: v[0].get("checks") for k, v in first.items()},
                                         "final": {k: v[0].get("checks") for k, v in settled.items()},
                                         "disputes": disputes, "audit": audit})
    _remember(ctx, problem, "experiments", {
        "type": "a5_kit", "invariants": len(invariants), "verifier": bool(verifier), "tiny": len(tiny),
        "stress": len(stress), "disputes": disputes, "notes": kit.notes[:2000]})
    ctx.log(f"A5: kit ready: {len(invariants)} invariants, verifier {'yes' if verifier else 'NO'}, "
            f"{len(tiny)} tiny, {len(stress)} stress, {len(disputes)} disagreement(s)")
    return kit


def verify(problem: Problem, kit: Kit, case: Case, solution_path: str, ctx: Context) -> dict:
    """Run A5's verifier in the algorithm environment: {"feasible": bool, "objective": float|None,
    "violations": [str], "error": str|None} ("feasible" is None when the verifier gave no verdict)."""
    return _verify_many(ctx, kit.verifier, [("case", case.path, solution_path)])["case"]


# ------------------------------------------------------------------------------- deterministic part


@dataclass
class _Issue:
    kind: str  # defect | dispute | unverified (block a PASS) | gap | resource | note | advisory (informative)
    finding: Finding
    case: str | None = None
    locked: bool = False  # hard evidence (official checker rejection, run failure): only authors may own it
    blocking: bool = True  # for "unverified": blocks a PASS
    stress: bool = False
    accepted: bool = False  # the published checker accepted the solution; only A5's own checks object


def _index(problem: Problem, kit: Kit, extra=()) -> dict[str, Case]:
    index = {}
    for case in [*problem.public, *kit.tiny, *kit.regression, *kit.stress, *extra]:
        index.setdefault(case.name, case)
    return index


def _vtext(verdict: dict | None) -> str:
    if not verdict:
        return "no verdict"
    if verdict.get("error"):
        return "error: " + verdict["error"].strip().splitlines()[-1][:200]
    return f"feasible={verdict['feasible']}, objective={verdict.get('objective')}" + (
        f", violations: {'; '.join(verdict.get('violations', [])[:3])[:300]}" if verdict.get("violations") else "")


def _retest(case: str, kind: str, expected: dict) -> str:
    if kind == STRESS:
        return ("Rerun the disclosed case (it becomes a regression case named in review.evidence['disclosed']), all "
                "regression cases and the public suite.")
    target = f"{case} (expected: feasible, optimum {expected['objective']:.10g})" if expected.get("objective") is not None \
        else case
    return f"Rerun {target}, a nearby case that should pass, all regression cases and the public suite."


def _classify(r: RunResult, case: Case | None, verdict: dict | None, direction: str, owner: str,
              known: bool, label: str = "") -> tuple[dict, list[_Issue]]:
    kind = case.kind if case else r.kind
    expected = (case.expected or {}) if case else {}
    known_feasible = expected.get("feasible") is True or known
    known_infeasible = expected.get("feasible") is False
    must = kind == PUBLIC or known_feasible
    where = f"{label}{r.case} [{kind}]"
    stress = kind == STRESS
    issues: list[_Issue] = []
    advice = feasibility.advisory(case)  # an extreme case of a combined run: reported, never by itself a REVISE or HOLD

    def add(what: str, observation: str, *, severity="major", who=owner, locked=False, confirmed=True,
            hypothesis=None, blocking=True, accepted=False):
        if advice and what in ("defect", "dispute", "unverified"):
            what, severity, locked, blocking = "advisory", "minor", False, False
            observation += " [extreme case: advisory, no reason by itself to ask for changes]"
        issues.append(_Issue(what, Finding(
            observation=observation, owner=who, severity=severity, hypothesis=hypothesis,
            witness=None if stress or not case else case.path, retest=_retest(r.case, kind, expected),
            confirmed=confirmed), r.case, locked, blocking, stress, accepted))

    verdict_ok = verdict is not None and not verdict.get("error")
    value, outcome = None, r.status
    unknown = kind in (STRESS, TRAIN, VALIDATION, ADV_VALIDATION) and not known_feasible and not known_infeasible
    # Failure class (fora.feasibility): empty or near-empty decisions are reported apart from "infeasible".
    shape = feasibility.classify(r, case, direction=direction) if r.solution else {"class": None}
    emptied = shape.get("class") == feasibility.EMPTY
    if r.status in FAIL_TO_RUN:
        if known_infeasible:
            outcome = "no output (instance infeasible by enumeration)"
            add("resource", f"{where}: {r.status} ({r.message[:160]}) on an instance A5 proved infeasible; the solver "
                            "contract still requires a clean exit with output.", severity="minor")
        elif unknown:  # a generated case without an accepted witness: never counted as a solver defect
            outcome = "no output (feasibility of the generated instance unknown)"
            add("unverified", f"{where}: {r.status} ({r.message[:160]}) on a generated instance without a verified "
                              "feasible solution.", who="A5", confirmed=False, severity="minor",
                hypothesis="the generated instance may itself be infeasible", blocking=False)
        else:
            outcome = "defect"
            add("defect", f"{where}: {r.status}: {r.message[:220]} (limit {r.limit} s, ran {r.seconds:.1f} s, peak "
                          f"{r.peak_mb} MB).", severity="critical" if kind == PUBLIC else "major", locked=True)
    elif r.status == INFEASIBLE:
        independent = recompute.rejected(r)  # no published checker: A5's verifiers judged this row
        rejects = "A5's verifier rejects" if independent else "the published checker rejects"
        if known_infeasible:
            outcome = "rejected as expected (instance infeasible by enumeration)"
        elif must and emptied:
            outcome = "defect"
            add("defect", f"{where}: EMPTY decisions: the solver returned empty or near-empty decisions "
                          f"({shape.get('atoms')} decision entries"
                          + (f" vs {shape['reference']} in the known feasible solution" if shape.get("reference") else "")
                          + f") and {rejects} them: {r.message[:200].rstrip('. ')}."
                          + (" The instance is known to be feasible." if known_feasible else ""),
                severity="critical" if kind == PUBLIC else "major", locked=True,
                hypothesis="the construction does not reach feasibility on this instance (e.g. it ignores a "
                           "constraint family the instance activates) and the solver gives up instead of "
                           "repairing or solving a feasibility model")
        elif must:
            outcome = "defect"
            add("defect", f"{where}: {rejects} the solution: {r.message[:260].rstrip('. ')}."
                          + (" The instance is known to be feasible." if known_feasible else ""),
                severity="critical" if kind == PUBLIC else "major", locked=True)
        else:
            outcome = "rejected (feasibility of the instance not established)"
            add("unverified", f"{where}: {rejects} the solution ({r.message[:200]}), but no verified "
                              "feasible solution of this instance is known.", who="A5", confirmed=False,
                severity="minor", hypothesis="the generated instance may itself be infeasible", blocking=False)
        if verdict_ok and verdict["feasible"] is True and not independent:
            add("dispute", f"{where}: the published checker rejects the solution but A5's verifier accepts it "
                           f"(objective {verdict.get('objective')}): the independent checks disagree.", who="A5",
                hypothesis="A5's verifier misses a requirement the checker enforces, or the checker over-constrains")
    elif r.status == CHECKER_ERROR:
        outcome = "checker error"
        if verdict_ok and verdict["feasible"] is False and not r.message.startswith(recompute.UNSETTLED):
            add("defect", f"{where}: the checker failed ({r.message[:160]}) and A5's verifier rejects the solution: "
                          f"{_vtext(verdict)}")
        else:
            add("unverified", f"{where}: the published checker failed: {r.message[:200]}", who="engine")
    elif r.status == OK:
        value = r.objective
        if not r.checked and verdict_ok and verdict["feasible"] is True and verdict.get("objective") is not None:
            value = verdict["objective"]  # no published checker: A5's recomputation is the reference
        optimum = expected.get("objective") if known_feasible else None
        beats = optimum is not None and value is not None and better(value, optimum, direction) and not _close(value, optimum)
        beat_text = f" Its objective {value} is also better than A5's proven optimum {optimum}." if beats else ""
        if r.checked:
            if not verdict_ok:
                add("unverified", f"{where}: A5's verifier gave no verdict ({_vtext(verdict)}); only the published "
                                  "checker checked this solution.", who="A5", severity="minor", blocking=False)
            elif verdict["feasible"] is False:
                if known_infeasible:
                    add("dispute", f"{where}: A5's enumeration found no feasible solution and its verifier rejects this "
                                   f"one ({_vtext(verdict)}), yet the published checker accepts it (objective {r.objective}).",
                        who="A5", hypothesis="the published checker is lax, or A5 misread the statement", accepted=True)
                else:
                    # An infeasible solution accepted by a check is a correctness defect; uncorroborated by a third
                    # signal it stays with A5 (HOLD: the checks disagree) until the critique attributes it.
                    outcome = "defect"
                    add("defect", f"{where}: the published checker accepts the solution (objective {r.objective}) but A5's "
                                  f"independent verifier rejects it: {_vtext(verdict)}. The independent checks disagree."
                                  + beat_text, who=owner if beats else "A5",
                        hypothesis="the solution violates a requirement the published checker does not test, or A5's "
                                   "verifier misreads the statement", accepted=True)
            else:
                if verdict.get("objective") is not None and r.objective is not None and not _close(verdict["objective"], r.objective):
                    add("dispute", f"{where}: objective disagreement on a feasible solution: published checker {r.objective} "
                                   f"vs A5's verifier {verdict['objective']}.", who="A5", accepted=True)
                if known_infeasible:
                    outcome = "defect"
                    add("defect", f"{where}: A5's enumeration found no feasible solution, yet the published checker and A5's "
                                  f"verifier both accept this one (objective {r.objective}).", who="A5",
                        hypothesis="A5's enumeration is wrong")
        else:  # no published checker: A5's verifier is the only independent check
            if not verdict_ok:
                add("unverified", f"{where}: no published checker and A5's verifier gave no verdict ({_vtext(verdict)}): "
                                  "the solution is unchecked.", who="A5")
            elif verdict["feasible"] is False:
                if known_infeasible:
                    outcome = "rejected as expected (instance infeasible by enumeration)"
                else:
                    outcome = "defect"
                    add("defect", f"{where}: A5's verifier rejects the solution: {_vtext(verdict)}." + beat_text,
                        severity="critical" if kind == PUBLIC else "major")
            else:
                if r.claimed is not None and verdict.get("objective") is not None and not _close(r.claimed, verdict["objective"]):
                    outcome = "defect"
                    add("defect", f"{where}: objective_value {r.claimed} differs from the value A5 recomputes from the "
                                  f"decisions ({verdict['objective']}).",
                        hypothesis="the reported objective is not recomputed from the returned decisions")
                if known_infeasible:
                    outcome = "defect"
                    add("defect", f"{where}: A5's enumeration found no feasible solution, yet A5's verifier accepts this one.",
                        who="A5", hypothesis="A5's enumeration or verifier is wrong")
        if emptied and known_feasible and outcome != "defect":
            outcome = "defect"
            add("defect", f"{where}: EMPTY decisions on an instance known to be feasible: the answer has "
                          f"{shape.get('atoms')} decision entries"
                          + (f" vs {shape['reference']} in the known feasible solution" if shape.get("reference") else "")
                          + f" and scores {shape.get('score')} against it (objective {value}).",
                locked=True, hypothesis="the construction gave up and returned a trivial answer")
        if optimum is not None and value is not None and outcome != "defect":
            if _close(value, optimum):
                outcome = "optimal"
            elif beats:
                outcome = "defect"
                add("defect", f"{where}: objective {value} is better than A5's proven optimum {optimum} and the independent "
                              "checks accept the solution: a correctness defect in the solution or in A5's expected answer.",
                    who="A5", hypothesis="A5's enumeration misses legal decisions, or every check shares a misreading")
            else:
                outcome = "gap"
                add("gap", f"{where}: feasible, objective {value} vs proven optimum {optimum} (performance gap, not a defect).",
                    severity="minor", blocking=False)
        if outcome == OK:
            outcome = "feasible"
        if r.seconds > 0.9 * r.limit:
            add("resource", f"{where}: finished in {r.seconds:.1f} s of a {r.limit} s limit: little margin for output "
                            "and process exit.", severity="minor", blocking=False)
        if r.peak_mb and r.peak_mb > 0.85 * engine.MEMORY_MB:
            add("resource", f"{where}: peak memory {r.peak_mb:.0f} MB of {engine.MEMORY_MB} MB.", severity="minor",
                blocking=False)
    else:
        add("unverified", f"{where}: unknown status {r.status}: {r.message[:200]}", who="engine")
    if emptied and outcome == "defect":
        outcome = "empty"
    row = {"case": r.case, "kind": kind, "status": r.status, "message": r.message[:300], "objective": r.objective,
           "claimed": r.claimed, "checked": r.checked, "verifier": verdict, "outcome": outcome,
           "class": shape.get("class") if r.solution else (r.status if r.status != OK else None),
           "expected": {k: expected.get(k) for k in ("feasible", "objective", "why")} if expected else None,
           "seconds": r.seconds, "limit": r.limit, "peak_mb": r.peak_mb, "solution": r.solution}
    return row, issues


def _assess(problem: Problem, kit: Kit, report: Report, ctx: Context, *, owner: str, cases=(), known=frozenset(),
            label: str = "") -> tuple[list[dict], list[_Issue]]:
    """Deterministic evidence for every row of a report: checker status, A5's verifier verdict, expected
    vs observed. Performance gaps are folded into one finding."""
    index = _index(problem, kit, cases)
    jobs = [(r.case, index[r.case].path, r.solution) for r in report.results
            if r.solution and r.case in index and Path(r.solution).is_file()]
    verdicts = _verify_many(ctx, kit.verifier, jobs) if kit.verifier else {}
    rows, issues, gaps = [], [], []
    for r in report.results:
        row, found = _classify(r, index.get(r.case), verdicts.get(r.case), problem.direction, owner,
                               r.case in known, label)
        rows.append(row)
        for issue in found:
            (gaps if issue.kind == "gap" else issues).append(issue)
    public_gaps = [g for g in gaps if not g.stress]
    if public_gaps:
        text = "; ".join(g.finding.observation.split(": ", 1)[1] if ": " in g.finding.observation else g.finding.observation
                         for g in public_gaps[:6])
        names = ", ".join(g.case for g in public_gaps[:6])
        issues.append(_Issue("gap", Finding(
            observation=f"{label}Performance gaps on {len(public_gaps)} case(s) with a proven optimum ({names}): {text}",
            owner=owner, severity="minor", retest="Compare objectives under equal time limits.", confirmed=True),
            None, False, False))
    return rows, issues


def _decide(issues: list[_Issue]) -> str:
    decision = PASS
    for issue in issues:
        if issue.kind == "defect" and issue.finding.confirmed:
            decision = _worst(decision, REVISE if issue.finding.owner in AUTHORS else HOLD)
        elif issue.kind == "dispute" or (issue.kind == "unverified" and issue.blocking):
            decision = _worst(decision, HOLD)
    return decision


def _kit_disputes(kit: Kit) -> list[str]:
    return [line for line in kit.notes.splitlines() if line.startswith("DISAGREE")]


# ------------------------------------------------------------------------------------- critique


def _parse_critique(reply: str, *, count: int, owners: tuple, required: tuple) -> dict:
    data = _json_of(reply)
    decision = str(data.get("decision") or "").strip().upper()
    if decision not in RANK:
        raise ValueError('"decision" must be "PASS", "REVISE" or "HOLD"')
    findings, instances_given = [], []
    raw = data.get("findings") or []
    if not isinstance(raw, list):
        raise ValueError('"findings" must be a list')
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("every finding must be an object")
        owner = str(item.get("owner") or "").strip()
        if owner not in owners:
            raise ValueError(f"finding owner {owner!r} is not allowed here; use one of {list(owners)}")
        observation = str(item.get("observation") or "").strip()
        if not observation:
            raise ValueError("every finding needs a non-empty observation")
        severity = str(item.get("severity") or "major").strip().lower()
        findings.append(Finding(observation=observation, owner=owner,
                                severity=severity if severity in SEVERITIES else "major",
                                requirement=_opt(item.get("requirement")), hypothesis=_opt(item.get("hypothesis")),
                                witness=_opt(item.get("witness")), retest=_opt(item.get("retest")),
                                confirmed=item.get("confirmed") is True))
        instances_given.append(item.get("instance") if isinstance(item.get("instance"), dict) else None)
    attributions = {}
    raw = data.get("attributions") or {}
    if not isinstance(raw, dict):
        raise ValueError('"attributions" must be an object keyed by D<k>')
    for key, item in raw.items():
        match = re.fullmatch(r"D(\d+)", str(key).strip())
        if not match or not 1 <= int(match.group(1)) <= count:
            raise ValueError(f"unknown attribution key {key!r}: use D1..D{count}" if count else
                             "there are no deterministic findings: leave \"attributions\" empty")
        if not isinstance(item, dict):
            raise ValueError(f"attribution {key} must be an object")
        owner = str(item.get("owner") or "").replace(" ", "")
        if not owner or not all(part in owners for part in owner.split("+")):
            raise ValueError(f"attribution {key}: owner {owner!r} is not allowed; use one of {list(owners)} or a '+' join")
        attributions[int(match.group(1))] = {"owners": owner.split("+"), "hypothesis": _opt(item.get("hypothesis")),
                                             "requirement": _opt(item.get("requirement")), "retest": _opt(item.get("retest"))}
    feedback = data.get("feedback") or {}
    if not isinstance(feedback, dict):
        raise ValueError('"feedback" must be an object keyed by owner')
    feedback = {str(k).strip(): str(v).strip() for k, v in feedback.items() if str(v or "").strip()}
    unknown = [k for k in feedback if k not in owners]
    if unknown:
        raise ValueError(f"feedback for unknown owner(s) {unknown}; use {list(owners)}")
    missing = [o for o in required if not feedback.get(o)]
    if missing:
        raise ValueError(f'"feedback" needs a non-empty entry for each of {list(required)} (missing {missing})')
    untested = data.get("untested") or []
    if not isinstance(untested, list):
        raise ValueError('"untested" must be a list of strings')
    untested = [str(u).strip() for u in untested if str(u or "").strip()]
    if decision == PASS and not untested:
        raise ValueError('a PASS must list at least one untested assumption in "untested"')
    if decision == REVISE and not findings and not attributions and not count:
        raise ValueError("a REVISE needs at least one finding with a concrete retest")
    return {"decision": decision, "findings": findings, "attributions": attributions, "feedback": feedback,
            "untested": untested, "summary": str(data.get("summary") or "")[:1000], "instances": instances_given}


def _critique(ctx: Context, checkpoint: str, context: str, issues: list[_Issue], *, owners: tuple, required: tuple,
              task: str) -> dict:
    listed = "\n".join(f"D{k}: [{i.kind}; default owner {i.finding.owner}{'; owner must be an author' if i.locked else ''}] "
                       f"{i.finding.observation}" for k, i in enumerate(issues, 1)) or "(none)"
    prompt = (context + "\n\n# Deterministic findings (from the published checker, A5's verifier and A5's tiny cases)\n"
              + listed + "\n\n" + task + "\n\n" + FORMAT.format(owners=", ".join(owners), required=", ".join(required) or "every owner you address"))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    parse = lambda reply: _parse_critique(reply, count=len(issues), owners=owners, required=required)  # noqa: E731
    return _ask(ctx, f"a5:{checkpoint.lower()}", messages, parse)[0]


def _merge(issues: list[_Issue], critique: dict | None) -> list[_Issue]:
    """Apply the critique's attributions: observations stay as observed; owners, hypotheses, requirements and
    retests come from the attribution. Hard evidence can only move between authors; disputes stay with A5."""
    merged = []
    for k, issue in enumerate(issues, 1):
        attribution = (critique or {}).get("attributions", {}).get(k)
        if not attribution or issue.kind == "dispute":
            if attribution:
                issue = replace(issue, finding=replace(issue.finding, hypothesis=attribution["hypothesis"] or issue.finding.hypothesis))
            merged.append(issue)
            continue
        owners = attribution["owners"]
        if issue.locked:
            owners = [o for o in owners if o in AUTHORS] or [issue.finding.owner]
        for owner in dict.fromkeys(owners):
            merged.append(replace(issue, finding=replace(
                issue.finding, owner=owner, hypothesis=attribution["hypothesis"] or issue.finding.hypothesis,
                requirement=attribution["requirement"] or issue.finding.requirement,
                retest=attribution["retest"] or issue.finding.retest)))
    return merged


def _feedback(merged: list[_Issue], critique: dict | None, required: tuple, decision: str, untested: list[str]) -> dict:
    feedback = {k: v for k, v in ((critique or {}).get("feedback") or {}).items() if k in AUTHORS}
    by_owner = defaultdict(list)
    for issue in merged:
        if issue.finding.owner in AUTHORS and issue.kind in ("defect", "resource", "gap", "note"):
            by_owner[issue.finding.owner].append(issue.finding)
    for owner, findings in by_owner.items():
        lines = "\n".join(f"- {f.observation[:400]}" + (f" Retest: {f.retest}" if f.retest else "") for f in findings[:8])
        feedback[owner] = ((feedback.get(owner, "") + "\n\n") if feedback.get(owner) else "") + "Evidence:\n" + lines
    for owner in required:
        if not feedback.get(owner):
            feedback[owner] = (f"No defect is attributed to you by this review (decision {decision}). "
                               + ("Untested: " + "; ".join(untested[:4]) if untested else ""))
    return feedback


def _scrub(value, aliases: dict[str, str]):
    """Replace held-out case names and paths in every string of a JSON-like value."""
    if not aliases:
        return value
    if isinstance(value, str):
        for secret in sorted(aliases, key=len, reverse=True):
            if secret in value:
                value = re.sub(rf"(?<![A-Za-z0-9_.]){re.escape(secret)}(?![A-Za-z0-9_])", aliases[secret], value)
        return value
    if isinstance(value, list):
        return [_scrub(v, aliases) for v in value]
    if isinstance(value, dict):
        return {(_scrub(k, aliases) if isinstance(k, str) else k): _scrub(v, aliases) for k, v in value.items()}
    return value


def _aliases(kit: Kit, disclosed: set[str], extra=()) -> dict[str, str]:
    """Held-out (stress) names and paths -> neutral labels. Sealed cases become S1, S2, ...; a disclosed case
    becomes "disclosed held-out case #k", its name appearing only as evidence["disclosed"][k-1]."""
    aliases, seen = {}, set()
    stress = [c for c in [*kit.stress, *extra] if c.kind == STRESS and not (c.name in seen or seen.add(c.name))]
    ranks = {name: k for k, name in enumerate(sorted(disclosed), 1)}
    for k, case in enumerate(stress, 1):
        label = f"disclosed held-out case #{ranks[case.name]}" if case.name in ranks else f"S{k}"
        aliases[case.path] = f"<{label} instance>"
        aliases[str(Path(case.path).parent)] = "<held-out folder>"
        aliases[case.name] = label
        if case.expected and case.expected.get("witness"):
            aliases[str(case.expected["witness"])] = f"<{label} witness>"
    return {k: v for k, v in aliases.items() if k}


def _rows_text(rows: list[dict], limit: int = 60) -> str:
    lines = []
    for row in rows[:limit]:
        v = row.get("verifier")
        e = row.get("expected") or {}
        lines.append(f"- {row['case']} [{row['kind']}] status={row['status']} checker_objective={row['objective']} "
                     f"claimed={row['claimed']} A5_verifier=({_vtext(v)}) expected=(feasible={e.get('feasible')}, "
                     f"optimum={e.get('objective')}) outcome={row['outcome']} time={row['seconds']}/{row['limit']}s "
                     f"peak={row['peak_mb']}MB" + (f" message={row['message'][:160]}" if row["status"] != OK else ""))
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more rows omitted")
    return "\n".join(lines) or "(no runs)"


def _tiny_text(kit: Kit) -> str:
    parts = []
    for case in kit.tiny:
        e = case.expected or {}
        text = f"## {case.name}: feasible={e.get('feasible')}, proven optimum={e.get('objective')}" + (
            " (DISPUTED by A5's own checks)" if e.get("disputed") else "") + f"\nWhy: {e.get('why', '')[:300]}"
        if Path(case.path).is_file() and Path(case.path).stat().st_size < 4000:
            text += "\nInstance:\n```json\n" + Path(case.path).read_text().strip() + "\n```"
        if e.get("solution") and Path(e["solution"]).is_file():
            text += "\nAn optimal solution:\n```json\n" + _clip(Path(e["solution"]).read_text().strip(), 1500) + "\n```"
        parts.append(text)
    return "\n\n".join(parts) or "(none)"


def _context(problem: Problem, kit: Kit, *, formulation: Formulation | None = None, candidate: Candidate | None = None,
             rows: list[dict] | None = None, extra: str = "", verifier: bool = False) -> str:
    parts = [problem.spec_text(),
             "# A5's independent invariants (written from the specification alone)\n" + ("\n".join(kit.invariants) or "(none)"),
             "# A5's tiny cases (outcomes from exhaustive enumeration)\n" + _tiny_text(kit)]
    disputes = _kit_disputes(kit)
    if disputes:
        parts.append("# Open disagreements in A5's own kit (A5's verifier vs the published checker)\n" + "\n".join(disputes))
    if verifier and kit.verifier:
        parts.append("# A5's verifier\n```python\n" + _clip(kit.verifier, 20_000) + "\n```")
    if formulation is not None:
        parts.append(f"# Formulation (author {formulation.author}, version {formulation.version})\n" + formulation.text())
    if candidate is not None:
        text = (f"# Candidate {candidate.id} (origin {candidate.origin}, method {candidate.method or '-'}, formulation "
                f"v{candidate.formulation_version}, MIP {candidate.uses_mip})\nRequirement mapping: "
                + json.dumps(candidate.mapping)[:3000] + "\n```python\n" + _clip(candidate.solver, CODE_CHARS) + "\n```")
        if candidate.strengthening:
            text += "\nStrengthening module:\n```python\n" + _clip(candidate.strengthening, 20_000) + "\n```"
        parts.append(text)
    if rows is not None:
        parts.append("# Run evidence per case\n" + _rows_text(rows))
    if extra:
        parts.append(extra)
    return "\n\n".join(parts)


def _raw_decisions(rows: list[dict], issues: list[_Issue], limit: int = 3) -> str:
    """Raw solutions of the first public case and of failing non-held-out cases (first-instance protocol)."""
    failing = {i.case for i in issues if i.kind in ("defect", "dispute") and not i.stress}
    chosen = [r for r in rows if r["case"] in failing] + [r for r in rows if r["kind"] == PUBLIC][:1]
    parts, seen = [], set()
    for row in chosen:
        if row["case"] in seen or not row.get("solution") or not Path(row["solution"]).is_file() or row["kind"] == STRESS:
            continue
        seen.add(row["case"])
        parts.append(f"## Raw solution of {row['case']}\n```json\n{_clip(Path(row['solution']).read_text(), 3000)}\n```")
        if len(parts) >= limit:
            break
    return "\n\n".join(parts)


# ------------------------------------------------------------------------------------ minimization


def _still_fails(r: RunResult, case: Case, verdict: dict | None, direction: str) -> bool:
    expected = case.expected or {}
    if r.status != OK:
        return expected.get("feasible") is True
    if verdict and not verdict.get("error") and verdict.get("feasible") is False:
        return True
    optimum = expected.get("objective")
    value = r.objective if r.objective is not None else r.claimed
    return (expected.get("feasible") is True and optimum is not None and value is not None
            and better(value, optimum, direction) and not _close(value, optimum))


def _minimize(problem: Problem, kit: Kit, candidate: Candidate, issues: list[_Issue], ctx: Context,
              folder: Path, index: dict[str, Case]) -> dict | None:
    """Ask for up to 2 reduced instances of the first failing (non-held-out) case; run the candidate, the
    checker and A5's verifier on them; the smallest that still fails becomes the witness."""
    target = next((i for i in issues if i.kind == "defect" and i.finding.confirmed and i.finding.owner in AUTHORS
                   and not i.stress and i.case in index
                   and Path(index[i.case].path).stat().st_size < EXAMPLE_BYTES), None)
    if target is None or ctx.budget.left("a5") < 2:
        return None
    original = Path(index[target.case].path)
    prompt = (problem.spec_text() + "\n\n# Failing instance\n```json\n" + original.read_text().strip() + "\n```\n\n# Failure\n"
              + target.finding.observation + "\n\n" + MINIMIZE_TASK)

    def parse(reply: str) -> list[dict]:
        rows = _json_of(reply).get("instances")
        if not isinstance(rows, list) or not rows:
            raise ValueError('"instances" must be a non-empty list')
        rows = rows[:2]
        if not all(isinstance(r, dict) and isinstance(r.get("instance"), dict) for r in rows):
            raise ValueError('every entry needs an "instance" object')
        return rows

    try:
        rows = _ask(ctx, "a5:minimize", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    parse, reasks=1)[0]
    except _Unavailable as error:
        return {"error": str(error)}
    folder.mkdir(parents=True, exist_ok=True)
    signatures = _signatures(problem)
    module = _private(ctx) / "tiny.py"
    tiny_module = _module_file(ctx, module.read_text(), "tiny") if module.is_file() and module.read_text().strip() else None
    cases, skipped = [], []
    for k, row in enumerate(rows, 1):
        path = folder / f"reduced_{k}.json"
        _write_json(path, row["instance"])
        if not _same_structure(row["instance"], signatures):
            skipped.append(f"reduced_{k}: structure differs")
            continue
        expected = None
        if tiny_module is not None:
            brute = _brute(ctx, tiny_module, str(path), folder / f"reduced_{k}.solution.json")
            if not brute.get("error"):
                expected, _, _ = _expect_one(problem, ctx, kit.verifier, f"reduced_{k}", str(path), brute)
        cases.append(Case(name=f"{target.case}_reduced_{k}", path=str(path), time_limit=_tiny_limit(problem, ctx),
                          kind=TINY, expected=expected))
    if not cases:
        return {"tried": len(rows), "skipped": skipped, "witness": None}
    report = engine.evaluate(engine.compose(candidate.solver, candidate.strengthening), cases, slug=problem.slug,
                             python=ctx.python, checker=recompute.checker_for(problem, ctx), workers=ctx.workers,
                             keep=folder / "keep")
    verdicts = _verify_many(ctx, kit.verifier, [(r.case, c.path, r.solution) for c, r in zip(cases, report.results)
                                                if r.solution]) if kit.verifier else {}
    failing = [c for c, r in zip(cases, report.results) if _still_fails(r, c, verdicts.get(c.name), problem.direction)]
    best = min(failing, key=lambda c: Path(c.path).stat().st_size) if failing else None
    if best is not None and Path(best.path).stat().st_size <= original.stat().st_size:
        target.finding.witness = best.path
        target.finding.observation = target.finding.observation.rstrip(". ") + f". Minimized witness: {best.path}."
    return {"case": target.case, "tried": len(rows), "skipped": skipped, "witness": best.path if best else None,
            "results": [{"case": r.case, "status": r.status, "objective": r.objective,
                         "expected": (c.expected or {}).get("objective"), "still_fails": c in failing}
                        for c, r in zip(cases, report.results)]}


def _agrees(verdict: dict | None, status: str, objective: float | None) -> bool:
    """A5's verifier verdict agrees with the published checker's (status, objective)."""
    if not verdict or verdict.get("error"):
        return False
    if (status == OK) != (verdict.get("feasible") is True):
        return False
    return status != OK or objective is None or verdict.get("objective") is None or _close(verdict["objective"], objective)


AUDIT_MAX = 4  # verifier-vs-checker audits per run (role a5:audit)
AUDIT_ROUNDS = 2  # audits within one review: a corrected verifier can expose another kind of disagreement


def _is_dispute(issue: _Issue) -> bool:
    return bool(issue.case) and (issue.kind == "dispute" or (
        issue.kind == "defect" and issue.finding.owner == "A5" and "independent checks disagree" in issue.finding.observation))


def _dispute_kind(issue: _Issue) -> str:
    """What a disagreement is about: its form plus the invariant ids A5's verifier cites. Each kind is audited
    once per verifier version, so a disagreement of a new kind is never covered by an earlier audit."""
    text = issue.finding.observation
    form = ("objective" if "objective disagreement" in text else "checker-rejects" if "checker rejects" in text
            else "enumeration" if "enumeration found no feasible" in text else "verifier-rejects")
    ids = sorted(set(re.findall(r"\bI(?:\d+|-AUDIT)\b", text.split(": ", 1)[-1])))
    return form + (":" + ",".join(ids) if ids else "")


def _settle_accepted(issues: list[_Issue], verdicts: dict[str, str]) -> list[_Issue]:
    """A solution the published checker accepted, to which only A5's own checks object, is feasible for scoring in
    this track. Unless an audit of that kind of disagreement found the checker lax (a requirement the statement
    states and the checker does not test), the objection is A5's unestablished reading: it is recorded as a
    non-blocking hypothesis and is never routed to an author. Corroborated objections (an objective better than
    A5's proven optimum) already belong to the author and are kept."""
    settled = []
    for issue in issues:
        if issue.accepted and issue.finding.owner == "A5" and issue.kind in ("defect", "dispute"):
            verdict = verdicts.get(_dispute_kind(issue))
            if verdict != "checker_lax":
                issue = replace(issue, kind="unverified", blocking=False, finding=replace(
                    issue.finding, confirmed=False, severity="minor",
                    hypothesis="A5's own reading, not established: the published checker, which defines feasibility "
                               f"for scoring, accepts this solution (audit of this disagreement: {verdict or 'none'})"))
        settled.append(issue)
    return settled


def _audit_kind(problem: Problem, kit: Kit, rows: list[dict], group: list[_Issue], ctx: Context, cases) -> tuple[dict, bool]:
    """Audit one kind of disagreement (role a5:audit) on up to 3 of its cases. A corrected verifier is adopted only
    if it agrees with the checker on the disputed solutions AND on every enumerated tiny solution; it then
    replaces the kit's verifier (the kit object is updated in place and saved). Returns (record, adopted)."""
    by_case, index = {r["case"]: r for r in rows}, _index(problem, kit, cases)
    evidence, texts = [], []
    for issue in group:
        row, case = by_case.get(issue.case), index.get(issue.case)
        if len(evidence) >= 3 or not row or not case or not row.get("solution") or not Path(row["solution"]).is_file():
            continue
        evidence.append({"name": issue.case, "file": case.path, "brute": {"solution": row["solution"]},
                         "status": row["status"], "objective": row["objective"]})
        texts.append(f"{issue.case}: {issue.finding.observation}")
    if not evidence:
        return {"verdict": "no evidence", "corrected": False}, False
    audit = _audit(problem, _spec_context(problem), ctx, kit.invariants, kit.verifier, texts, evidence,
                   source="a candidate solver under review (the checker's verdict is in the disagreement)")
    record = {"verdict": audit.get("verdict"), "requirement": audit.get("requirement"),
              "explanation": (audit.get("explanation") or "")[:600], "cases": [e["name"] for e in evidence],
              "corrected": False}
    code = audit.get("code")
    if audit.get("verdict") != "verifier_wrong" or not code:
        return record, False
    jobs = [(f"d:{e['name']}", e["file"], e["brute"]["solution"]) for e in evidence]
    expect = {f"d:{e['name']}": (e["status"], e["objective"]) for e in evidence}
    for case in kit.tiny:
        exp = case.expected or {}
        check = (exp.get("checks") or {}).get("checker")
        if exp.get("solution") and check and Path(exp["solution"]).is_file():
            jobs.append((f"t:{case.name}", case.path, exp["solution"]))
            expect[f"t:{case.name}"] = (check.get("status"), check.get("objective"))
    verdicts = _verify_many(ctx, code, jobs)
    still = [key for key, (status, objective) in expect.items() if not _agrees(verdicts.get(key), status, objective)]
    if still:
        record["why"] = f"the corrected verifier still disagrees with the checker on {still[:5]}"
        return record, False
    note = f"{record['requirement'] or 'objective/feasibility'} corrected after a review-time audit: {record['explanation'][:300]}"
    kit.verifier = code
    kit.invariants = [*kit.invariants, f"I-AUDIT [correction] {note}"]
    correction = f"AUDIT verifier corrected during review ({record['requirement']}): {record['explanation'][:400]}"
    kit.notes = "\n".join(filter(None, [kit.notes, correction]))
    _save_kit(ctx, kit)
    record["corrected"] = True
    record["checked"] = len(jobs)
    ctx.log(f"A5: verifier corrected after auditing {len(evidence)} disagreement(s) with the published checker")
    return record, True


def _resolve_disputes(problem: Problem, kit: Kit, report: Report, rows: list[dict], issues: list[_Issue], ctx: Context,
                      *, owner: str, cases=(), known=frozenset(), label: str = "") -> tuple[list[dict], list[_Issue], dict | None]:
    """A disagreement between A5's verifier and the published checker found during a review (design section 4:
    investigate it before accepting; a wrong test is corrected against its requirement and every affected
    candidate is rerun). Each kind of disagreement (_dispute_kind) is audited once per verifier version, at most
    AUDIT_MAX times per run; after an adopted correction the report is assessed again. Disagreements on
    solutions the checker accepted are then settled (_settle_accepted). Returns (rows, issues, audit record or
    None): the adopted correction if any, else the last audit, with every audit of this review under "audits"."""
    if not kit.verifier or not problem.checker or not ctx.settings.data.get("a5_audit", True):
        return rows, issues, None
    state = _state(ctx)
    done = state.setdefault("audits", {})  # "<verifier digest>|<kind>" -> verdict
    records, adopted = [], None
    for _ in range(AUDIT_ROUNDS):
        tag = digest(kit.verifier)
        fresh: dict[str, list[_Issue]] = {}
        for issue in issues:
            if _is_dispute(issue) and f"{tag}|{_dispute_kind(issue)}" not in done:
                fresh.setdefault(_dispute_kind(issue), []).append(issue)
        if not fresh or len(done) >= AUDIT_MAX:
            break
        kind, group = next(iter(fresh.items()))
        record, corrected = _audit_kind(problem, kit, rows, group, ctx, cases)
        record["kind"] = kind
        done[f"{tag}|{kind}"] = record["verdict"]
        _save_state(ctx, state)
        records.append(record)
        if corrected:
            adopted = record
            rows, issues = _assess(problem, kit, report, ctx, owner=owner, cases=cases, known=known, label=label)
    tag = digest(kit.verifier)
    verdicts = {key.split("|", 1)[1]: value for key, value in done.items() if key.startswith(tag + "|")}
    issues = _settle_accepted(issues, verdicts)
    if records:
        return rows, issues, dict(adopted or records[-1]) | {"audits": records}
    if any(_is_dispute(i) or i.accepted for i in issues):
        return rows, issues, {"verdict": "already audited", "corrected": False}
    return rows, issues, None


REPRODUCE_MAX = 3  # counterexample instances run per review


def _reproduce(problem: Problem, kit: Kit, candidate: Candidate, critique: dict | None, ctx: Context, *,
               label: str) -> list[dict]:
    """Run the candidate on the counterexample instances the critique attached to its new author-owned findings
    (REPRODUCE_RULE). A finding stays confirmed only when its instance reproduces a failure (the same
    deterministic classification as every other case, with A5's enumeration as the expected outcome when
    the instance is small enough); the instance is then kept as a shareable regression case. Every other
    confirmed author finding becomes an unreproduced hypothesis. Returns one record per examined finding."""
    if not critique:
        return []
    given = critique.get("instances") or []
    records, jobs = [], []
    folder = ctx.run_dir / "cases" / "regression"
    signatures = _signatures(problem)
    tiny_path = _private(ctx) / "tiny.py"
    tiny_source = _read_text(tiny_path).strip()
    tiny_module = _module_file(ctx, tiny_source + "\n", "tiny") if tiny_source else None

    def unreproduced(finding: Finding, why: str) -> None:
        finding.confirmed = False
        finding.hypothesis = ((finding.hypothesis + " ") if finding.hypothesis else "") + f"[not reproduced: {why}]"

    for k, finding in enumerate(critique.get("findings") or []):
        if finding.owner not in AUTHORS or not finding.confirmed:
            continue
        instance = given[k] if k < len(given) else None
        record = {"finding": k + 1, "owner": finding.owner, "observation": finding.observation[:300]}
        if instance is None:
            unreproduced(finding, "no counterexample instance was given")
            records.append(record | {"reproduced": False, "why": "no instance"})
            continue
        if len(jobs) >= REPRODUCE_MAX:
            unreproduced(finding, f"only {REPRODUCE_MAX} counterexamples are run per review")
            records.append(record | {"reproduced": False, "why": "over the per-review limit"})
            continue
        if not _same_structure(instance, signatures):
            unreproduced(finding, "the instance does not have the structure of the public instances")
            records.append(record | {"reproduced": False, "why": "structure differs"})
            continue
        name = f"{label}_w{k + 1}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.json"
        _write_json(path, instance)
        expected = None
        if tiny_module is not None:
            brute = _brute(ctx, tiny_module, str(path), folder / f"{name}.solution.json")
            if not brute.get("error"):
                expected, _, _ = _expect_one(problem, ctx, kit.verifier, name, str(path), brute)
        jobs.append((finding, record, Case(name=name, path=str(path.resolve()), time_limit=_tiny_limit(problem, ctx),
                                           kind=TINY, expected=expected)))
    if not jobs:
        return records
    cases = [case for _, _, case in jobs]
    report = engine.evaluate(engine.compose(candidate.solver, candidate.strengthening), cases, slug=problem.slug,
                             python=ctx.python, checker=recompute.checker_for(problem, ctx), workers=ctx.workers,
                             keep=ctx.run_dir / "reviews" / "witnesses" / label)
    verdicts = _verify_many(ctx, kit.verifier, [(r.case, c.path, r.solution) for c, r in zip(cases, report.results)
                                                if r.solution]) if kit.verifier else {}
    for (finding, record, case), r in zip(jobs, report.results):
        _, found = _classify(r, case, verdicts.get(case.name), problem.direction, finding.owner, False)
        defects = [i for i in found if i.kind == "defect" and i.finding.confirmed and i.finding.owner in AUTHORS]
        outcome = {"case": case.name, "status": r.status, "objective": r.objective,
                   "expected": (case.expected or {}).get("objective")}
        if defects:
            finding.witness = case.path
            finding.observation = finding.observation.rstrip() + f" Reproduced on {case.name}: " + \
                defects[0].finding.observation.split(": ", 1)[-1][:300]
            regression = replace(case, kind=REGRESSION, expected={
                "feasible": (case.expected or {}).get("feasible"), "objective": (case.expected or {}).get("objective"),
                "why": f"reproduced counterexample of review {label}: {finding.observation[:200]}"}
                | ({"witness": case.expected["solution"]} if ctx.evaluator is not None  # a team requires it of everyone
                   and (case.expected or {}).get("feasible") and case.expected.get("solution") else {}))
            records.append(record | {"reproduced": True, "run": outcome, "case": regression.to_dict()})
        else:
            unreproduced(finding, f"on {case.name} the candidate returned {r.status}"
                                  + (f" with objective {r.objective}" if r.objective is not None else "")
                                  + ", which establishes no defect")
            records.append(record | {"reproduced": False, "why": "no failure", "run": outcome})
    return records


# ------------------------------------------------------------------------------------------ reviews


def _finish(ctx: Context, problem: Problem, checkpoint: str, path: Path, *, subject: str, issues: list[_Issue],
            critique: dict | None, unavailable: str | None, required: tuple, evidence: dict,
            aliases: dict[str, str], untested: list[str], private: dict | None = None,
            deterministic_only: bool = False, reproduction: list[dict] | None = None) -> Review:
    """`reproduction` (C1-C4): the _reproduce records. Then the critique's REVISE stands only when the
    deterministic evidence or a reproduced counterexample backs it; a reproduced counterexample alone makes
    the decision REVISE; unreproduced findings are listed among the untested assumptions."""
    merged = _merge(issues, critique)
    decision = _decide(merged)
    evidence = dict(evidence) | {"deterministic_decision": _decide(issues)}
    if critique:
        said = critique["decision"]
        if reproduction is not None:
            reproduced = [r for r in reproduction if r.get("reproduced")]
            if reproduced:
                said = REVISE
            elif said == HOLD and decision == PASS and combined.author_policy(ctx.settings):
                said = PASS  # a combined run: a doubt without a failing case is recorded, never a block
                evidence["critique_hold_unbacked"] = True
            elif said == REVISE and decision != REVISE:
                said = decision  # an unreproduced claim cannot make REVISE
                evidence["critique_revise_unbacked"] = True
            evidence["reproduction"] = reproduction
            untested = list(untested) + [f"Unreproduced hypothesis ({f.owner}): {f.observation[:240]}"
                                         for f in critique.get("findings") or []
                                         if not f.confirmed and f.owner in AUTHORS][:6]
            evidence["regression_cases"] = [r["case"] for r in reproduced]
        decision = _worst(decision, said)
        evidence |= {"critique": "ok", "critique_decision": critique["decision"], "summary": critique["summary"]}
    elif not deterministic_only:
        evidence["critique"] = f"unavailable: {unavailable}"
        if decision == PASS:  # an automated test pass alone cannot approve an artifact
            decision = HOLD
            merged.append(_Issue("unverified", Finding(
                observation=f"The critique could not be obtained ({(unavailable or '')[:200]}); automated checks alone "
                            "cannot approve the artifact.", owner="A5", severity="major", confirmed=True)))
    untested = list(dict.fromkeys([*((critique or {}).get("untested") or []), *untested]))
    if decision == PASS and not untested:
        untested = ["Private instances may be larger or structurally different from every tested case."]
    findings = [i.finding for i in merged] + list((critique or {}).get("findings") or [])
    feedback = _feedback(merged, critique, required, decision, untested)
    evidence["disclosed"] = sorted(evidence.get("disclosed") or [])
    review = Review(checkpoint=checkpoint, decision=decision, subject=subject, findings=findings, feedback=feedback,
                    untested=untested, evidence=evidence)
    data = _scrub(review.to_dict(), aliases)
    data["evidence"]["disclosed"] = review.evidence["disclosed"]
    review = Review.from_dict(data)
    path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
    if private is not None:
        _write_json(_private(ctx) / "reviews" / path.name, private | {"decision": decision})
    _remember(ctx, problem, "experiments", {"type": "a5_review", "checkpoint": checkpoint, "subject": subject,
                                            "decision": decision, "findings": len(findings)})
    ctx.log(f"A5: {checkpoint} {subject}: {decision} ({len(findings)} finding(s))")
    return review


def _public_rows(rows: list[dict], disclosed: set[str]) -> list[dict]:
    return [r for r in rows if r["kind"] != STRESS or r["case"] in disclosed]


def _stress_summary(rows: list[dict]) -> dict:
    stress = [r for r in rows if r["kind"] == STRESS]
    return {"cases": len(stress), "ok": sum(r["status"] == OK for r in stress),
            "failed": sum(r["status"] != OK for r in stress)}


def _disclosed(issues: list[_Issue]) -> set[str]:
    """Held-out cases with hard, confirmed failures: disclosed for repair (they become regression cases)."""
    return {i.case for i in issues if i.stress and i.kind == "defect" and i.locked and i.finding.confirmed and i.case}


def _critique_or_none(ctx, checkpoint, context, issues, **kw) -> tuple[dict | None, str | None]:
    try:
        return _critique(ctx, checkpoint, context, issues, **kw), None
    except _Unavailable as error:
        return None, str(error)


def _formulation_issues(problem: Problem, formulation: Formulation) -> tuple[list[_Issue], dict]:
    author = formulation.author or "A1"
    issues = []

    def add(observation, severity="major", requirement=None):
        issues.append(_Issue("defect" if severity != "minor" else "note", Finding(
            observation=observation, owner=author, severity=severity, requirement=requirement,
            retest="Resubmit the formulation for C0."), None, True))

    ids = [r.id for r in formulation.requirements]
    if not ids:
        add("The formulation lists no hard requirements (R1, R2, ...).", "critical")
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        add(f"Requirement ids are not unique: {duplicates}.", "minor")
    words = formulation.objective.lower()
    right, wrong = ("minimi", "maximi") if problem.direction == "minimize" else ("maximi", "minimi")
    if re.search(rf"\b{wrong}[sz]", words) and not re.search(rf"\b{right}[sz]", words):
        add(f"The objective is stated as '{wrong}ze' but the problem's direction is {problem.direction}.", "critical")
    if formulation.model_kind not in ("exact", "relaxation", "restriction"):
        add(f"model_kind {formulation.model_kind!r} is not one of exact, relaxation, restriction.", "minor")
    if not formulation.output_reconstruction.strip():
        add("No output reconstruction: how the solution schema is built from the variables is not stated.")
    if not formulation.methods:
        add("No ranked methods are given for A2.")
    tagged = formulation.constraints + "\n" + formulation.variables + "\n" + formulation.objective
    untagged = [r.id for r in formulation.requirements if not re.search(rf"\b{re.escape(r.id)}\b", tagged)]
    return issues, {"untagged_requirements": untagged}


def review_formulation(problem: Problem, kit: Kit, formulation: Formulation, ctx: Context) -> Review:
    """C0: missing or over-restrictive constraints, domains, objective, ability to reconstruct a valid
    output. Findings owned by the formulation's author."""
    _, path = _reserve(ctx, "C0")
    author = formulation.author or "A1"
    issues, extra = _formulation_issues(problem, formulation)
    note = ("Requirements not referenced in the constraints, variables or objective: " + ", ".join(extra["untagged_requirements"])
            if extra["untagged_requirements"] else "")
    plans = strategies.plans_section(formulation) if strategies.enabled(ctx.settings) else ""  # plan task 10
    if plans:
        note = (note + "\n\n" if note else "") + plans
        extra = extra | {"strategy": {m.name: strategies.plan_digest(m.strategy) for m in formulation.methods
                                      if strategies.valid(m.strategy)}}
    context = _context(problem, kit, formulation=formulation, extra=note)
    critique, unavailable = _critique_or_none(ctx, "C0", context, issues, owners=(author, "A5"), required=(author,),
                                              task=TASKS["C0"].format(author=author))
    evidence = {"problem": problem.slug, "formulation_version": formulation.version, "author": author,
                "invariants": len(kit.invariants), "tiny": [c.name for c in kit.tiny], "kit_disputes": _kit_disputes(kit),
                "deterministic": [_brief(i) for i in issues]} | extra
    return _finish(ctx, problem, "C0", path, subject=f"formulation v{formulation.version}", issues=issues,
                   critique=critique, unavailable=unavailable, required=(author,), evidence=evidence,
                   aliases=_aliases(kit, set()), untested=[])


def _brief(issue: _Issue) -> dict:
    return {"kind": issue.kind, "owner": issue.finding.owner, "observation": issue.finding.observation,
            "severity": issue.finding.severity, "confirmed": issue.finding.confirmed}


def _run_review(problem: Problem, kit: Kit, formulation: Formulation | None, candidate: Candidate, report: Report,
                ctx: Context, *, checkpoint: str, required: tuple, cases=()) -> Review:
    n, path = _reserve(ctx, checkpoint)
    rows, issues = _assess(problem, kit, report, ctx, owner="A2", cases=cases)
    rows, issues, audit = _resolve_disputes(problem, kit, report, rows, issues, ctx, owner="A2", cases=cases)
    index = _index(problem, kit, cases)
    minimized = _minimize(problem, kit, candidate, issues, ctx, ctx.run_dir / "reviews" / "witnesses" / f"{checkpoint}-{n}",
                          index)
    disclosed = _disclosed(issues)
    aliases = _aliases(kit, disclosed, cases)
    extra = _raw_decisions(rows, issues)
    if minimized:
        extra += "\n\n# Minimization of the first failing example\n" + json.dumps(minimized, default=str)[:3000]
    plan = _strategy_section(ctx, candidate, formulation)  # plan task 10 ("" with every [strategy] switch off)
    if plan:
        extra = (extra + "\n\n" if extra else "") + plan
    show_verifier = any(i.kind == "dispute" or (i.kind == "defect" and not i.locked) for i in issues)
    context = _scrub(_context(problem, kit, formulation=formulation, candidate=candidate, rows=rows, extra=extra,
                              verifier=show_verifier), aliases)
    scrubbed = [replace(i, finding=replace(i.finding, observation=_scrub(i.finding.observation, aliases))) for i in issues]
    critique, unavailable = _critique_or_none(ctx, checkpoint, context, scrubbed, owners=("A1", "A2", "A5", "engine"),
                                              required=required, task=TASKS[checkpoint] + "\n\n" + REPRODUCE_RULE)
    reproduction = _reproduce(problem, kit, candidate, critique, ctx, label=f"{checkpoint}-{n}")
    untested = []
    if not kit.verifier:
        untested.append("A5 has no independent verifier: feasibility rests on the published checker alone.")
    if not kit.stress and checkpoint == "C2":
        untested.append("No held-out stress cases were available.")
    evidence = {"problem": problem.slug, "candidate": candidate.id, "origin": candidate.origin,
                "formulation_version": formulation.version if formulation else candidate.formulation_version,
                "limits": {r["case"]: r["limit"] for r in rows if r["kind"] != STRESS},
                "cases": _public_rows(rows, disclosed), "stress": _stress_summary(rows), "disclosed": sorted(disclosed),
                "kit_disputes": _kit_disputes(kit), "minimized": minimized, "audit": audit,
                "deterministic": [_brief(i) for i in issues if not i.stress or i.case in disclosed]}
    return _finish(ctx, problem, checkpoint, path, subject=candidate.id, issues=issues, critique=critique,
                   unavailable=unavailable, required=required, evidence=evidence, aliases=aliases, untested=untested,
                   private={"rows": rows, "issues": [_brief(i) | {"case": i.case} for i in issues]},
                   reproduction=reproduction)


def _strategy_section(ctx: Context, candidate: Candidate, formulation: Formulation | None) -> str:
    """Plan task 10: the strategy plan the candidate follows (its search's record, else its method's plan), for C1-C4;
    "" when [strategy] is off or it follows none."""
    if not strategies.enabled(ctx.settings):
        return ""
    return strategies.a5_section(candidate, formulation)


def review_first_run(problem: Problem, kit: Kit, formulation: Formulation, candidate: Candidate,
                     report: Report, ctx: Context, *, cases=()) -> Review:
    """C1, the first-instance protocol: reproduce (record version, input, limits, status, raw decisions,
    objective, runtime), check feasibility requirement by requirement and recompute the objective
    independently, challenge the model on tiny cases, isolate the cause (statement vs equations vs code vs
    serialized output) and minimize any failing example, then issue one report with separate actions for
    A1 and A2 (sent to both even on PASS). `report` covers the first public case and kit.tiny."""
    return _run_review(problem, kit, formulation, candidate, report, ctx, checkpoint="C1", required=("A1", "A2"),
                       cases=cases)


def review_baseline(problem: Problem, kit: Kit, formulation: Formulation, candidate: Candidate,
                    report: Report, ctx: Context, *, cases=()) -> Review:
    """C2: all public cases, tiny and regression cases, stress cases (A5's private set), time and memory,
    earlier failures. A feasible solution worse than a known optimum is a performance gap, not a defect.
    Failed stress cases disclosed for repair are listed in review.evidence["disclosed"] (case names)."""
    return _run_review(problem, kit, formulation, candidate, report, ctx, checkpoint="C2", required=(), cases=cases)


def _origin_owners(origin: str) -> list[str]:
    owners = [part for part in re.split(r"[+,/ ]+", origin or "") if part in AUTHORS]
    return owners or ["A2"]


def _as_report(value) -> Report | None:
    if isinstance(value, Report):
        return value
    if isinstance(value, dict) and isinstance(value.get("results"), list):
        try:
            return Report.from_dict(value)
        except TypeError:
            return None
    return None


def review_candidate(problem: Problem, kit: Kit, incumbent: Candidate, candidate: Candidate,
                     comparison: dict, ctx: Context, *, checkpoint: str = "C3",
                     formulation: Formulation | None = None, cases=()) -> Review:
    """C3 (a candidate could replace the incumbent, or a surprising result) / C4 (integration or a new cut
    family): regressions, unexplained gains, changed assumptions, resource use, validity, variable mapping,
    compatibility with the fallback. `comparison` holds the four-way table and per-case results.

    Read from `comparison`: "candidate" and "incumbent" (Report or Report.to_dict()), or "reports"
    {candidate id: Report | dict}; every other key (the table, references, admission records) is shown to
    the critique as is."""
    n, path = _reserve(ctx, checkpoint)
    owners = _origin_owners(candidate.origin)
    reports = comparison.get("reports") or {}
    mine = _as_report(comparison.get("candidate")) or _as_report(reports.get(candidate.id))
    theirs = _as_report(comparison.get("incumbent")) or _as_report(reports.get(incumbent.id))
    known = {r.case for r in theirs.results if r.ok and r.checked} if theirs else set()
    rows, issues = _assess(problem, kit, mine, ctx, owner=owners[0], cases=cases, known=known) if mine else ([], [])
    audit = None
    if mine:
        rows, issues, audit = _resolve_disputes(problem, kit, mine, rows, issues, ctx, owner=owners[0], cases=cases,
                                                known=known)
    deltas = []
    if mine and theirs:
        before = {r.case: r for r in theirs.results}
        for r in mine.results:
            old = before.get(r.case)
            if old and old.ok and r.ok and old.objective is not None and r.objective is not None and not _close(old.objective, r.objective):
                change = (r.objective - old.objective) / max(1e-9, abs(old.objective))
                change = change if problem.direction == "maximize" else -change
                deltas.append({"case": r.case, "kind": r.kind, "incumbent": old.objective, "candidate": r.objective,
                               "relative_gain": round(change, 6)})
            elif old and old.ok and not r.ok:
                deltas.append({"case": r.case, "kind": r.kind, "incumbent": old.objective, "candidate": r.status,
                               "relative_gain": None})
    deltas.sort(key=lambda d: (d["relative_gain"] is not None, d["relative_gain"] or 0))
    surprising = [d for d in deltas if d["relative_gain"] is not None and d["relative_gain"] > 0.2]
    disclosed = _disclosed(issues)
    aliases = _aliases(kit, disclosed, cases)
    table = {k: v for k, v in comparison.items() if k not in ("candidate", "incumbent", "reports")}
    diff = "\n".join(difflib.unified_diff(incumbent.solver.splitlines(), candidate.solver.splitlines(), "incumbent",
                                          "candidate", lineterm="", n=2))
    extra = ("# Comparison (as provided by the coordinator)\n" + _clip(json.dumps(table, default=str, indent=1), 8000)
             + "\n\n# Per-case change against the incumbent (worst first)\n" + json.dumps(deltas[:30], default=str)
             + "\n\n# Solver diff (incumbent -> candidate)\n```diff\n" + _clip(diff, 30_000) + "\n```")
    if incumbent.strengthening != candidate.strengthening and candidate.strengthening:
        extra += "\n\nThe candidate adds or changes the strengthening module shown with the candidate."
    plan = _strategy_section(ctx, candidate, formulation)  # plan task 10 ("" with every [strategy] switch off)
    if plan:
        extra += "\n\n" + plan
    if (candidate.metrics or {}).get("decomposition"):  # plan task 12: the integrated proposal and what to check
        from fora import relaxation

        extra += "\n\n" + relaxation.c3_section(candidate.metrics["decomposition"])
    if (candidate.metrics or {}).get("hybrid"):  # plan task 13: a price-guided ALNS and what to check in it
        from fora import hybrid

        extra += "\n\n" + hybrid.c3_section(candidate.metrics["hybrid"])
    context = _scrub(_context(problem, kit, formulation=formulation, candidate=candidate, rows=rows, extra=extra), aliases)
    scrubbed = [replace(i, finding=replace(i.finding, observation=_scrub(i.finding.observation, aliases))) for i in issues]
    critique, unavailable = _critique_or_none(ctx, checkpoint, context, scrubbed,
                                              owners=("A1", "A2", "A3", "A4", "A5", "engine"), required=tuple(owners),
                                              task=TASKS["C4" if checkpoint == "C4" else "C3"] + "\n\n" + REPRODUCE_RULE)
    reproduction = _reproduce(problem, kit, candidate, critique, ctx, label=f"{checkpoint}-{n}")
    untested = [] if mine else ["The comparison carried no per-case report: A5 could not re-verify the candidate's solutions."]
    evidence = {"problem": problem.slug, "candidate": candidate.id, "incumbent": incumbent.id, "origin": candidate.origin,
                "cases": _public_rows(rows, disclosed), "stress": _stress_summary(rows), "disclosed": sorted(disclosed),
                "changes": [d for d in deltas if d["kind"] != STRESS][:30], "surprising_gains": surprising[:10],
                "audit": audit, "deterministic": [_brief(i) for i in issues if not i.stress or i.case in disclosed]}
    return _finish(ctx, problem, checkpoint, path, subject=candidate.id, issues=issues, critique=critique,
                   unavailable=unavailable, required=tuple(owners), evidence=evidence, aliases=aliases, untested=untested,
                   private={"rows": rows, "changes": deltas}, reproduction=reproduction)


def _refutation(evidence) -> tuple[bool, str | None]:
    """Does the validator's evidence refute the family? Returns (refuted, witness)."""
    found, witness = False, None

    def walk(value):
        nonlocal found, witness
        if isinstance(value, dict):
            if str(value.get("status", "")).lower() == "refuted" or value.get("refuted") is True or (
                    isinstance(value.get("refuted"), (int, list)) and not isinstance(value.get("refuted"), bool) and value.get("refuted")):
                found = True
            for key in ("witness", "witnesses"):
                if value.get(key) and found and witness is None:
                    witness = str(value[key] if not isinstance(value[key], list) else value[key][0])[:500]
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(evidence)
    return found, witness


def review_validity(problem: Problem, kit: Kit, formulation: Formulation, family: str, argument: str,
                    evidence: dict, ctx: Context) -> Review:
    """C4 for one A4 inequality family: is the validity argument a proof covering its stated assumptions?
    `evidence` has the validator's refutations / certificates. PASS only for a sound proof; HOLD when the
    argument is incomplete (the family stays a research hypothesis, outside the verified solver)."""
    _, path = _reserve(ctx, "C4")
    refuted, witness = _refutation(evidence)
    record = {"problem": problem.slug, "family": family, "validator": json.loads(json.dumps(evidence, default=str)),
              "formulation_version": formulation.version}
    if refuted:
        finding = Finding(observation=f"The fixed validator refutes family {family!r}: a known feasible point violates a "
                                      f"generated inequality (witness: {witness or 'see validator evidence'}).",
                          owner="A4", severity="critical", witness=witness, confirmed=True,
                          retest="Withdraw the family, keep the witness as a regression check, and resubmit a corrected "
                                 "family with its proof for C4.")
        review = Review("C4", REVISE, f"family {family}", [finding],
                        {"A4": "The family is refuted by a feasible witness: withdraw it from the module, preserve the "
                               "witness, and revise the argument (its assumptions do not hold here)."}, [],
                        record | {"decision_basis": "refuted by the validator"})
        path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
        return review
    prompt = (problem.spec_text() + "\n\n# Formulation\n" + formulation.text() + f"\n\n# Inequality family: {family}\n"
              + "## Validity argument (by A4)\n" + _clip(argument, 20_000) + "\n\n## Validator evidence\n"
              + _clip(json.dumps(evidence, default=str, indent=1), 6000) + "\n\n" + VALIDITY_TASK)

    def parse(reply: str) -> dict:
        data = _json_of(reply)
        verdict = str(data.get("verdict") or "").strip().lower()
        if verdict not in ("sound", "flawed", "incomplete"):
            raise ValueError('"verdict" must be "sound", "flawed" or "incomplete"')
        for key in ("assumptions", "gaps"):
            if not isinstance(data.get(key) or [], list):
                raise ValueError(f'"{key}" must be a list of strings')
        if not isinstance(data.get("covered"), bool):
            raise ValueError('"covered" must be true or false')
        if not str(data.get("feedback") or "").strip():
            raise ValueError('"feedback" must give the action for A4')
        return {"verdict": verdict, "assumptions": [str(a) for a in data.get("assumptions") or []],
                "covered": data["covered"], "gaps": [str(g) for g in data.get("gaps") or [] if str(g).strip()],
                "counterexample": _opt(data.get("counterexample")), "feedback": str(data["feedback"]).strip()}

    try:
        judged = _ask(ctx, "a5:validity", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                      parse)[0]
    except _Unavailable as error:
        judged = None
        reason = str(error)
    if judged is None:
        review = Review("C4", HOLD, f"family {family}", [Finding(
            observation=f"The validity argument for {family!r} could not be reviewed ({reason[:200]}).", owner="A5",
            severity="major", confirmed=True)], {"A4": "The family stays a research hypothesis until its proof is reviewed."},
            [], record | {"critique": f"unavailable: {reason}"})
    elif judged["verdict"] == "sound" and judged["covered"] and not judged["gaps"]:
        review = Review("C4", PASS, f"family {family}", [], {"A4": judged["feedback"]},
                        [f"The proof relies on: {a}" for a in judged["assumptions"]]
                        or ["The proof's assumptions were not listed separately."], record | {"verdict": judged})
    elif judged["verdict"] == "flawed":
        review = Review("C4", REVISE, f"family {family}", [Finding(
            observation=f"The argument for {family!r} has a flaw: " + ("; ".join(judged["gaps"]) or "see the counterexample"),
            owner="A4", severity="critical", hypothesis=judged["counterexample"],
            retest="Check the proposed counterexample with the fixed validator and resubmit a corrected proof.",
            confirmed=False)], {"A4": judged["feedback"]}, [], record | {"verdict": judged})
    else:
        gaps = judged["gaps"] or (["the stated assumptions do not hold for this problem"] if not judged["covered"] else
                                  ["the argument is not a complete proof"])
        review = Review("C4", HOLD, f"family {family}", [Finding(
            observation=f"The argument for {family!r} is incomplete: " + "; ".join(gaps), owner="A4", severity="major",
            retest="Complete the proof (or certify every use) and resubmit for C4.", confirmed=True)],
            {"A4": judged["feedback"]}, [], record | {"verdict": judged})
    path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
    ctx.log(f"A5: C4 validity of {family}: {review.decision}")
    return review


def review_decomposition(problem: Problem, kit: Kit, formulation: Formulation, record: dict, checks: dict,
                         ctx: Context) -> Review:
    """C4 for an A4 decomposition proposal (plan task 12): the mathematical argument, apart from the solver that will
    use it (C3 reviews that). `record`: the proposal version under review (fora.agents.a4_research.proposal_record);
    `checks`: the tiny-case bound checks (a4_research.check_bounds; claims they refuted or could not check were removed
    before this review). One a5:decomposition call (fora.relaxation.REVIEW_TASK). PASS when the decomposition, its
    sign conventions, retained set and recovery are acceptable as GUIDANCE; the evidence's "verdict" says whether the
    remaining bound claims are proved ("sound", assumptions covered, no gaps: the coordinator's _proof_of), and
    "claims" is "proved", "rejected" or "none". REVISE (owner A4) when the guidance itself is defective; HOLD when no
    review could be obtained."""
    from fora import relaxation

    _, path = _reserve(ctx, "C4")
    proposal = record.get("proposal") or {}
    subject = f"decomposition {str(record.get('sha256'))[:12]}"
    claims = [c for c in proposal.get("claims") or [] if c.get("status") == "claimed"]
    texts = {r.id: f"[{r.kind}] {r.text}" for r in formulation.requirements}
    base = {"problem": problem.slug, "formulation_version": formulation.version,
            "proposal": {"version": record.get("version"), "sha256": record.get("sha256"), "proof": proposal.get("proof"),
                         "claims": [c["id"] for c in claims]},
            "checks": {"status": (checks or {}).get("status"), "why": str((checks or {}).get("why"))[:2000]}}
    prompt = (problem.spec_text() + "\n\n# Formulation\n" + formulation.text() + "\n\n# Decomposition proposal (by A4)\n"
              + relaxation.render(proposal, texts) + "\n\n## Tiny-case bound checks (exact enumeration)\n"
              + _clip(json.dumps(base["checks"], default=str, indent=1), 4000) + "\n\n" + relaxation.REVIEW_TASK)

    def parse(reply: str) -> dict:
        data = _json_of(reply)
        guidance = str(data.get("guidance") or "").strip().lower()
        if guidance not in ("acceptable", "defective"):
            raise ValueError('"guidance" must be "acceptable" or "defective"')
        verdict = str(data.get("verdict") or "").strip().lower()
        allowed = ("sound", "flawed", "incomplete") if claims else ("none", "sound", "flawed", "incomplete")
        if verdict not in allowed:
            raise ValueError(f'"verdict" must be one of {list(allowed)}')
        for key in ("assumptions", "gaps"):
            if not isinstance(data.get(key) or [], list):
                raise ValueError(f'"{key}" must be a list of strings')
        if not isinstance(data.get("covered"), bool):
            raise ValueError('"covered" must be true or false')
        if not str(data.get("feedback") or "").strip():
            raise ValueError('"feedback" must give the action for A4')
        return {"guidance": guidance, "verdict": verdict, "assumptions": [str(a) for a in data.get("assumptions") or []],
                "covered": data["covered"], "gaps": [str(g) for g in data.get("gaps") or [] if str(g).strip()],
                "counterexample": _opt(data.get("counterexample")), "feedback": str(data["feedback"]).strip()}

    try:
        judged = _ask(ctx, "a5:decomposition", [{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": prompt}], parse)[0]
    except _Unavailable as error:
        judged, reason = None, str(error)
    if judged is None:
        review = Review("C4", HOLD, subject, [Finding(
            observation=f"The decomposition proposal could not be reviewed ({reason[:200]}).", owner="A5",
            severity="major", confirmed=True)], {"A4": "The proposal stays outside the solver until it is reviewed."},
            [], base | {"critique": f"unavailable: {reason}"})
    elif judged["guidance"] == "defective":
        gaps = judged["gaps"] or ["the decomposition or its recovery does not hold for this problem"]
        review = Review("C4", REVISE, subject, [Finding(
            observation="The decomposition is defective as guidance: " + "; ".join(gaps), owner="A4", severity="critical",
            hypothesis=judged["counterexample"], confirmed=False,
            retest="Correct the sign conventions, the retained set or the recovery and resubmit the proposal for C4.")],
            {"A4": judged["feedback"]}, [], base | {"verdict": judged, "claims": "rejected" if claims else "none"})
    else:
        proved = bool(claims) and judged["verdict"] == "sound" and judged["covered"] and not judged["gaps"]
        review = Review("C4", PASS, subject, [], {"A4": judged["feedback"]},
                        [f"The argument relies on: {a}" for a in judged["assumptions"]]
                        or ["The decomposition's assumptions were not listed separately."],
                        base | {"verdict": judged, "claims": "proved" if proved else "rejected" if claims else "none"})
    path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
    ctx.log(f"A5: C4 decomposition {subject}: {review.decision}")
    return review


def review_release(problem: Problem, kit: Kit, candidate: Candidate, native: Report, docker: Report | None,
                   ctx: Context, *, cases=()) -> Review:
    """C5, first step: clean rerun of the exact package: public tests (Docker), held-out tests (native),
    dependency check. Deterministic (no model call except an audit of a verifier dispute): PASS or REVISE (revert
    to the last verified version). A PASS here is NOT an approval: approve_release asks the independent reviewer
    afterwards, as a separate step with its own record."""
    _, path = _reserve(ctx, "C5")
    rows, issues = _assess(problem, kit, native, ctx, owner="A2", cases=cases, label="[native] ")
    rows, issues, audit = _resolve_disputes(problem, kit, native, rows, issues, ctx, owner="A2", cases=cases,
                                            label="[native] ")
    if docker is not None:
        docker_rows, docker_issues = _assess(problem, kit, docker, ctx, owner="A2", cases=cases, label="[docker] ")
        rows += [r | {"run": "docker"} for r in docker_rows]
        issues += docker_issues
    source = engine.compose(candidate.solver, candidate.strengthening)
    dependency = {"imports": [], "outside": [], "both_highspy_ortools": False}

    def defect(observation):
        issues.append(_Issue("defect", Finding(observation=observation, owner="A2", severity="critical", confirmed=True,
                                               retest="Rebuild the package and rerun C5."), None, True))

    try:
        used = sorted(safety.imports(source))
        dependency["imports"] = used
        dependency["outside"] = [p for p in used if p not in safety.ALLOWED_PACKAGES and p not in sys.stdlib_module_names]
        dependency["both_highspy_ortools"] = {"highspy", "ortools"} <= set(used)
        if dependency["outside"]:
            defect(f"The package imports modules outside the allowed set: {dependency['outside']}.")
        if dependency["both_highspy_ortools"]:
            defect("The package imports both highspy and ortools, which cannot be loaded together in the official image.")
        safety.check(candidate.solver, entry="solve", arity=2)
        if candidate.strengthening:
            safety.check(candidate.strengthening, entry="separate", arity=3)
    except safety.Unsafe as error:
        defect(f"The solver fails the safety filter: {error}")
    replayed = {r.case for r in (docker or native).results}
    missing = [c.name for c in problem.public if c.name not in replayed]
    if missing:
        issues.append(_Issue("unverified", Finding(observation=f"Public cases not replayed: {missing}.", owner="engine",
                                                   severity="major", confirmed=True)))
    disclosed = _disclosed(issues)
    untested = ["Docker replay under emulation checks correctness, not speed."] if docker is not None else [
        "The exact package was not replayed in the official Docker image."]
    if not kit.stress:
        untested.append("No held-out stress cases were available.")
    evidence = {"problem": problem.slug, "candidate": candidate.id, "package_digest": digest(source),
                "cases": _public_rows(rows, disclosed), "stress": _stress_summary([r for r in rows if r.get("run") != "docker"]),
                "disclosed": sorted(disclosed), "dependencies": dependency, "docker": docker is not None,
                "kit_disputes": _kit_disputes(kit), "audit": audit,
                "deterministic": [_brief(i) for i in issues if not i.stress or i.case in disclosed]}
    return _finish(ctx, problem, "C5", path, subject=candidate.id, issues=issues, critique=None, unavailable=None,
                   required=(), evidence=evidence, aliases=_aliases(kit, disclosed, cases), untested=untested,
                   private={"rows": rows}, deterministic_only=True)


APPROVAL = "C5A"  # the record name of the independent release approval (reviews/C5A-<n>.json)
APPROVAL_ROLE = "a5:release"  # the one model call of the approval: no other call (an audit, a dispute) can stand in


def approve_release(problem: Problem, kit: Kit, candidate: Candidate, checks: Review, ctx: Context, *, sha256: str,
                    source: str, parent: str | None, author_role: str, author_models: list[str] | None = None,
                    environment: dict | None = None, replay: dict | None = None, task: str = RELEASE_TASK,
                    code_chars: int = CODE_CHARS) -> Review:
    """C5, second step: the independent approval of the exact bytes, requested only after the deterministic
    checks (review_release, `checks`) passed. One model call, role a5:release, answered by this context's A5 (in a
    track or a paired run: the model opposite the authors). The reply must name the full SHA-256 of these bytes
    and their parent (issue 23: exactly the package's parent, or an explicit "parent": null for a root package): a
    missing, unparsable, other-bytes or other-parent reply is HOLD, never PASS. The
    model's REVISE is recorded but cannot block alone (the deterministic checks passed): HOLD. `task`, `code_chars`: a
    combined run's wording and its complete program (fora.changes). A5 records what the
    approval is bound to: hash, parent, author and author models, environment and replay evidence. Record:
    reviews/C5A-<n>.json."""
    _, path = _reserve(ctx, APPROVAL)
    sha256 = str(sha256).strip().lower()
    bound_to = {"problem": problem.slug, "candidate": candidate.id, "sha256": sha256, "parent": parent,
                "author": author_role, "author_models": list(author_models or []), "environment": environment or {},
                "replay": replay or {}, "checks": {"decision": checks.decision, "subject": checks.subject}}

    def finish(decision: str, findings: list[Finding], untested: list[str], extra: dict) -> Review:
        review = Review(APPROVAL, decision, candidate.id, findings=findings,
                        feedback={"A2": "; ".join(f.observation for f in findings)[:800]} if findings else {},
                        untested=untested or ["Private instances may be larger or structurally different from every "
                                              "tested case."], evidence=bound_to | extra)
        path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
        _remember(ctx, problem, "experiments", {"type": "a5_review", "checkpoint": APPROVAL, "subject": candidate.id,
                                                "decision": decision, "findings": len(findings)})
        ctx.log(f"A5: {APPROVAL} {candidate.id}: {decision} ({len(findings)} finding(s))")
        return review

    if checks.decision != PASS:
        return finish(HOLD, [Finding(observation=f"The deterministic release checks are {checks.decision}: no approval "
                                                 "was requested.", owner="A5", severity="major", confirmed=True)],
                      [], {"approval": {"requested": False}})
    shown = {k: (checks.evidence or {}).get(k) for k in ("cases", "stress", "disclosed", "dependencies", "docker",
                                                          "deterministic", "package_digest")}
    prompt = (problem.spec_text()
              + "\n\n# The package under release\n" + json.dumps(
                  {"sha256": sha256, "parent": parent, "candidate": candidate.id, "origin": candidate.origin,
                   "method": candidate.method, "author": author_role, "author_models": list(author_models or []),
                   "environment": environment or {}, "replay": replay or {}}, indent=1, default=str)
              + "\n\n# Deterministic release checks (PASSED)\n" + _clip(json.dumps(shown, indent=1, default=str), 12_000)
              + "\n\nUntested by the checks: " + "; ".join(checks.untested[:6])
              + "\n\n# Package source\n```python\n" + _clip(source, code_chars) + "\n```\n\n" + task)

    def parse(reply: str) -> dict:
        data = _json_of(reply)
        decision = str(data.get("decision") or "").strip().upper()
        if decision not in RANK:
            raise ValueError('"decision" must be "PASS", "HOLD" or "REVISE"')
        named = str(data.get("sha256") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", named):
            raise ValueError('"sha256" must be the full 64-character SHA-256 of the package you approve')
        if "parent" not in data:  # issue 23: the parent is always stated, a root package's as an explicit null
            raise ValueError('"parent" must be given: the package\'s parent exactly as shown, or null when it is null')
        findings = []
        for item in data.get("findings") or []:
            if isinstance(item, dict) and str(item.get("observation") or "").strip():
                severity = str(item.get("severity") or "major").lower()
                findings.append({"observation": str(item["observation"]).strip()[:600],
                                 "severity": severity if severity in SEVERITIES else "major"})
        return {"decision": decision, "sha256": named, "parent": _opt(data.get("parent")), "findings": findings,
                "untested": [str(u) for u in data.get("untested") or [] if str(u).strip()][:8],
                "summary": str(data.get("summary") or "").strip()[:600]}

    try:
        answer = _ask(ctx, APPROVAL_ROLE, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                      parse)[0]
    except _Unavailable as error:
        return finish(HOLD, [Finding(observation=f"The independent release approval could not be obtained "
                                                 f"({str(error)[:200]}); deterministic checks alone cannot approve a "
                                                 "release.", owner="A5", severity="major", confirmed=True)],
                      [], {"approval": {"requested": True, "answered": False, "why": str(error)[:300]}})
    record = {"requested": True, "answered": True, "model_decision": answer["decision"], "sha256": answer["sha256"],
              "parent": answer["parent"], "summary": answer["summary"]}
    findings = [Finding(observation=f["observation"], owner="A2", severity=f["severity"], confirmed=False,
                        hypothesis="raised by the release reviewer; not reproduced by a deterministic check")
                for f in answer["findings"]]
    problems = []
    if answer["sha256"] != sha256:
        problems.append(f"the approval names other bytes ({answer['sha256'][:12]}) than the package ({sha256[:12]})")
    if parent and answer["parent"] is None:  # issue 23: an omitted parent never binds a package that has one
        problems.append(f"the approval omits the package's parent ({parent})")
    elif answer["parent"] != (parent or None):
        problems.append(f"the approval names another parent ({answer['parent']}) than the package's ({parent})")
    record["bound"] = not problems
    if problems:
        decision = HOLD
        findings.append(Finding(observation="The release approval is not bound to this package: " + "; ".join(problems)
                                + ".", owner="A5", severity="major", confirmed=True))
    elif answer["decision"] == PASS:
        decision = PASS
    else:
        decision = HOLD  # a REVISE without a reproduced defect, or an explicit HOLD: the release waits
        findings.append(Finding(observation=f"The release reviewer answered {answer['decision']}: "
                                            f"{answer['summary'][:300]}", owner="A5", severity="major", confirmed=True))
    return finish(decision, findings, answer["untested"], {"approval": record, "critique": "ok"})


# ----------------------------------------------------------------------------------------- disclose


def _as_regression(case: Case, shared: Path) -> Case:
    destination = shared / f"{case.name}.json"
    shutil.copyfile(case.path, destination)
    expected = {k: v for k, v in (case.expected or {}).items() if k not in ("witness", "suite_id")}
    if (case.expected or {}).get("suite_id"):
        expected["disclosed_from"] = case.expected["suite_id"]  # a regression case now: never scored
    witness = _find_witness(case)
    if witness is not None and expected.get("feasible") is True:
        copied = shared / f"{case.name}.witness.json"
        shutil.copyfile(witness, copied)
        expected["witness"] = str(copied)
    expected.setdefault("feasible", None)
    expected.setdefault("objective", None)
    expected["why"] = "disclosed held-out failure" + (f"; {expected['why']}" if expected.get("why") else "")
    return Case(name=case.name, path=str(destination), time_limit=case.time_limit, kind=REGRESSION, expected=expected)


def _disclose_pool(kit: Kit, cases: list[Case], ctx: Context) -> Kit:
    shared = ctx.run_dir / "cases" / "regression"
    shared.mkdir(parents=True, exist_ok=True)
    taken = {c.name for c in kit.regression}
    moved = [_as_regression(c, shared) for c in cases if c.name not in taken]
    note = f"DISCLOSED final-set {', '.join(c.name for c in moved)} -> regression" if moved else ""
    return replace(kit, regression=[*kit.regression, *moved], notes="\n".join(filter(None, [kit.notes, note])))


def disclose(problem: Problem, kit: Kit, names: list[str], ctx: Context, *, pool=()) -> Kit:
    """Turn disclosed stress cases into REGRESSION cases and replace each C2 case with a fresh unseen stress
    case from A5's private generator. `pool` holds other sealed cases that may be disclosed (a C5 final set:
    those become regression cases too, without a replacement, since every C5 draws a fresh set). Returns the
    updated kit (saved)."""
    pool = [c for c in pool if c.kind == STRESS and all(c.name != s.name for s in kit.stress)]
    from_pool = [n for n in dict.fromkeys(names) if any(c.name == n for c in pool)]
    names = [n for n in dict.fromkeys(names) if any(c.name == n for c in kit.stress)]
    if from_pool:
        kit = _disclose_pool(kit, [c for c in pool if c.name in from_pool], ctx)
    if not names:
        if from_pool:
            _save_kit(ctx, kit)
            ctx.log(f"A5: disclosed final-set cases {from_pool}")
        return kit
    shared = ctx.run_dir / "cases" / "regression"
    shared.mkdir(parents=True, exist_ok=True)
    notes = []
    moved = [_as_regression(case, shared) for case in kit.stress if case.name in names]
    remaining = [c for c in kit.stress if c.name not in names]
    fresh: list[Case] = []
    if kit.generator:
        state = _state(ctx)
        seed = int(state.get("next_seed", int(time.time()) % 1_000_000))
        state["next_seed"] = seed + 1000
        _save_state(ctx, state)
        levels = stress_knobs(ctx, "stress")
        wanted = [levels[i % len(levels)] for i in range(len(names))]
        try:
            cases, problems = instances.generate(
                problem, kit.generator, ctx, kind=STRESS, knobs=wanted, out_dir=_private(ctx) / "cases" / f"fresh-{seed}",
                seed=SEED_BLOCKS["stress"] + seed, prefix="stress",
                verifier=None if problem.checker else _witness_verifier(ctx, kit.verifier))
        except Exception as error:  # noqa: BLE001
            cases, problems = [], [f"{type(error).__name__}: {error}"]
        taken = {c.name for c in [*kit.tiny, *kit.regression, *kit.stress, *moved]}
        for case in cases:
            if len(fresh) >= len(names):
                break
            name = case.name
            while name in taken:
                name = f"{name}_s{seed}"
            taken.add(name)
            fresh.append(replace(case, name=name, kind=STRESS))
        fresh = _stress_expectations(problem, ctx, fresh, kit.verifier)
        if problems:
            notes.append(f"STRESS refresh (seed {seed}) problems: " + "; ".join(map(str, problems))[:500])
        if len(fresh) < len(names):
            notes.append(f"STRESS refresh (seed {seed}) produced {len(fresh)} of {len(names)} replacement case(s)")
    else:
        notes.append("STRESS refresh impossible: no generator source")
    notes.append(f"DISCLOSED {', '.join(names)} -> regression")
    updated = Kit(invariants=kit.invariants, verifier=kit.verifier, tiny=kit.tiny, stress=remaining + fresh,
                  regression=kit.regression + moved, generator=kit.generator,
                  notes="\n".join(filter(None, [kit.notes, *notes])))
    _save_kit(ctx, updated)
    _remember(ctx, problem, "failures", {"type": "a5_disclosed", "cases": names, "fresh": [c.name for c in fresh]})
    ctx.log(f"A5: disclosed {names}; {len(fresh)} fresh held-out case(s)")
    return updated
