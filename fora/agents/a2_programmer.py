"""A2 - systems programmer (architecture sections 1, 3). Owner: A1A2 agent.

Translates the reviewed model into an efficient solver with open-source tools, keeps input handling,
output reconstruction and validation outside the evolvable blocks, reserves time for validation and
output, retains a feasible fallback, and maps every requirement to a model constraint, data structure or
check. Repairs implementation defects reported by A5. Integrates A3/A4 changes (checks compatibility).
The generated-solver contract is in CONTRACTS.md (model-facing text in a2_prompts.CONTRACT).

Model calls (all charged to role "a2"): a2:build (first version), a2:repair (answer to A5), a2:fix (A2's
own follow-up after a reply that could not run). A reply is one ```python block (the whole solver) and one
```json block {"mapping": {requirement id: component}, "notes": str}. Generated code is only extracted
and checked, never edited. integrate() makes no model call.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from fora import dossier, engine, safety
from fora.agents import a2_prompts as prompts
from fora.agents import a2_static as static
from fora.agents.a1_text import code_block, json_block, public_stats
from fora.types import (CHECKER_ERROR, INFEASIBLE, OK, BudgetExceeded, Candidate, Context, Formulation, Method,
                        Problem, Report, Review, RunResult, digest)

RUNNABLE = (OK, INFEASIBLE, CHECKER_ERROR)  # the program ran and wrote a usable output; the verdict is A5's
HELPER = Path(__file__).with_name("a2_integration_check.py")
INTEGRATION_TIMEOUT_S = 180.0
LP_SECONDS = 20.0


class BuildFailed(RuntimeError):
    """No runnable candidate within the repair budget. Carries the last report in .report (may be None)."""

    def __init__(self, message: str, report: Report | None = None):
        super().__init__(message)
        self.report = report


@dataclasses.dataclass
class _Attempt:
    """One model reply after extraction, static checks and the first-case run."""

    problem: str | None  # model-facing description of what must change (None: all good)
    candidate: Candidate | None = None
    report: Report | None = None
    runnable: bool = False


# ------------------------------------------------------------------------------------------ helpers


def _first_run(result: RunResult) -> dict:
    return {"case": result.case, "status": result.status, "message": result.message[:300],
            "objective": result.objective, "claimed": result.claimed, "seconds": result.seconds,
            "limit": result.limit, "peak_mb": result.peak_mb, "solution": result.solution}


def _safety(code: str, strengthening: str | None = None) -> None:
    """fora.safety on the solver and on the A4 module (each against its own entry point), plus the one rule
    that spans both: highspy and ortools may not be loaded in one program."""
    safety.check(code)
    if strengthening:
        safety.check(strengthening, entry="separate", arity=3)
        if {"highspy", "ortools"} <= safety.imports(code) | safety.imports(strengthening):
            raise safety.Unsafe("The solver and the cut module together import both highspy and ortools, which "
                                "cannot be loaded in one process in the official image. Keep one of them "
                                "(scipy.optimize.milp has its own HiGHS and works with either).")


def _meta(reply: str) -> tuple[dict[str, str], str]:
    """The mapping and notes of the reply's JSON block (optional: a missing block is only recorded)."""
    try:
        data = json_block(reply)
    except ValueError:
        return {}, "(the reply had no JSON block with the requirement mapping)"
    mapping = data.get("mapping") if isinstance(data.get("mapping"), dict) else {}
    notes = data.get("notes", "")
    return ({str(k).strip(): str(v) for k, v in mapping.items()},
            notes if isinstance(notes, str) else json.dumps(notes))


def _run_first(problem: Problem, source: str, candidate_id: str, ctx: Context) -> Report:
    return engine.evaluate(source, [problem.public[0]], slug=problem.slug, python=ctx.python,
                           checker=problem.checker, workers=1, keep=ctx.run_dir / "solutions" / candidate_id)


def _attempt(reply: str, *, problem: Problem, formulation: Formulation, method: Method, ctx: Context,
             origin: str, parent: str | None, strengthening: str | None, previous: str | None,
             needs_mip: bool) -> _Attempt:
    try:
        code = code_block(reply)
    except ValueError as error:
        return _Attempt(prompts.fix_message(f"{error} Put the whole solver in one ```python block."))
    error = static.syntax_error(code)
    if error:
        return _Attempt(prompts.fix_message(f"The code does not parse.\n{error}"))
    if previous is not None and code.strip() == previous.strip():
        return _Attempt(prompts.fix_message("The code is identical to the current solver, but the review "
                                            "requires a change."))
    try:
        _safety(code, strengthening)
    except safety.Unsafe as unsafe:
        return _Attempt(prompts.fix_message(f"The static safety check rejected the code before it ran: {unsafe}"))

    facts = static.analyse(code)
    mapping, notes = _meta(reply)
    candidate = Candidate(
        solver=code, origin=origin, method=method.name, parent=parent, strengthening=strengthening,
        mapping=mapping, uses_mip=facts.exports_model or (method.uses_mip and facts.mip_api),
        exports_model=facts.exports_model, formulation_version=formulation.version, notes=notes)
    report = _run_first(problem, engine.compose(code, strengthening), candidate.id, ctx)
    result = report.results[0]
    if result.status not in RUNNABLE:
        return _Attempt(prompts.failure_message(result), candidate, report)
    gaps = static.contract_gaps(facts, needs_mip=needs_mip)
    candidate.metrics = {"first_run": _first_run(result), "gaps": gaps,
                         "unmapped": [r.id for r in formulation.requirements if r.id not in mapping]}
    if not gaps:
        return _Attempt(None, candidate, report, runnable=True)
    return _Attempt(prompts.fix_message(
        f'The solver runs on "{result.case}" (status {result.status}), but it misses part of the contract:\n- '
        + "\n- ".join(gaps) + "\nKeep everything that works and fix only these points."), candidate, report, True)


def _develop(problem: Problem, formulation: Formulation, method: Method, ctx: Context, messages: list[dict], *,
             role: str, origin: str, parent: str | None = None, strengthening: str | None = None,
             previous: str | None = None, needs_mip: bool = False) -> Candidate:
    """Ask, check and run; on a defect of A2's own (no code, unsafe, crash, timeout, memory, no or invalid
    output, contract gaps) send it back, at most settings.budget["repairs"] times. A runnable candidate
    with contract gaps is kept as the fallback."""
    if not problem.public:
        raise BuildFailed(f"{problem.slug} has no public instance to run")
    repairs = max(0, int(ctx.settings.budget.get("repairs", 3)))
    history: list[dict] = []
    fallback: Candidate | None = None
    last: Report | None = None
    reply = ctx.ask(role, messages)
    attempt = 0
    while True:
        outcome = _attempt(reply, problem=problem, formulation=formulation, method=method, ctx=ctx,
                           origin=origin, parent=parent, strengthening=strengthening, previous=previous,
                           needs_mip=needs_mip)
        status = outcome.report.results[0].status if outcome.report else "rejected"
        history.append({"attempt": attempt, "candidate": outcome.candidate.id if outcome.candidate else None,
                        "status": status, "problem": (outcome.problem or "")[:400]})
        last = outcome.report or last
        if outcome.runnable and outcome.problem is None:
            return _accept(outcome.candidate, history, ctx)
        if outcome.runnable:
            fallback = outcome.candidate
        ctx.log(f"A2 {role} attempt {attempt}: {status}")
        if attempt >= repairs:
            break
        attempt += 1
        try:
            reply = ctx.ask("a2:fix", messages + [{"role": "assistant", "content": reply},
                                                  {"role": "user", "content": outcome.problem}])
        except BudgetExceeded:
            if fallback is None:
                raise
            break
    if fallback is not None:
        return _accept(fallback, history, ctx)
    first_line = (history[-1]["problem"] or "").splitlines()[0] if history else ""
    raise BuildFailed(f"A2: no runnable solver for method {method.name!r} after {len(history)} attempt(s); "
                      f"last: {first_line}", last)


def _accept(candidate: Candidate, history: list[dict], ctx: Context) -> Candidate:
    candidate.metrics["attempts"] = len(history)
    candidate.metrics["history"] = history
    ctx.save(f"a2/candidate-{candidate.id}.json", candidate.to_dict())
    first = candidate.metrics.get("first_run", {})
    ctx.log(f"A2: candidate {candidate.id} ({candidate.origin}, {candidate.method}) runnable: "
            f"{first.get('status')} on {first.get('case')} in {first.get('seconds')} s"
            + (f"; open gaps: {len(candidate.metrics['gaps'])}" if candidate.metrics.get("gaps") else ""))
    return candidate


def _method_of(formulation: Formulation, candidate: Candidate) -> Method:
    method = next((m for m in formulation.methods if m.name == candidate.method), None)
    if method is None:
        method = Method(name=candidate.method or "current method", family="", rank=0,
                        plan="Keep the current solver's method and structure.", applies="", resources="",
                        reproducible="", experiment="", uses_mip=candidate.uses_mip)
    if candidate.exports_model and not method.uses_mip:  # keep the model export the candidate already has
        method = dataclasses.replace(method, uses_mip=True)
    return method


# --------------------------------------------------------------------------------------- entry points


def build(problem: Problem, formulation: Formulation, method: Method, ctx: Context) -> Candidate:
    """Write the first runnable candidate for `method` from the reviewed formulation. 'Runnable' means:
    passes fora.safety.check, and on the first (smallest) public case finishes in time and writes a
    JSON object with a numeric objective_value (statuses ok or infeasible). Crash / timeout / no output /
    invalid output are A2's own to repair (up to settings.budget["repairs"]); an infeasible verdict is
    left for A5's first-run review. Candidate.origin "A2", .mapping requirement -> component, .uses_mip,
    .exports_model, .formulation_version. Saves a2/candidate-<id>.json."""
    messages = prompts.build_messages(problem, formulation, method, public_stats(problem),
                                      dossier.section(ctx.run_dir, "a2", method=method))
    return _develop(problem, formulation, method, ctx, messages, role="a2:build", origin="A2",
                    needs_mip=method.uses_mip)


def repair(problem: Problem, formulation: Formulation, candidate: Candidate, review: Review, ctx: Context,
           report: Report | None = None) -> Candidate:
    """Fix the implementation per A5's feedback for A2 (raw decisions, variable domains, decoding,
    serialization, deadline). Returns a new runnable candidate (parent = candidate.id)."""
    method = _method_of(formulation, candidate)
    messages = prompts.repair_messages(problem, formulation, method, candidate, review, report, public_stats(problem),
                                       dossier.section(ctx.run_dir, "a2", method=method))
    return _develop(problem, formulation, method, ctx, messages, role="a2:repair",
                    origin=candidate.origin if candidate.strengthening else "A2", parent=candidate.id,
                    strengthening=candidate.strengthening, previous=candidate.solver, needs_mip=method.uses_mip)


def integrate(problem: Problem, solver: Candidate, strengthening: str, ctx: Context) -> tuple[Candidate | None, str]:
    """Combine an evolved solver (A3) with an A4 strengthening module. Compatible when the solver exports
    the model (export_model/to_variables), calls separate() at the root and its variable names match the
    names the module uses (checked by running the module on the solver's exported model of the first
    public case). Returns (Candidate(origin "A2+A4", strengthening=module), reason) or (None, reason)."""
    folder = ctx.run_dir / "a2" / "integration" / digest(solver.solver + "\x00" + strengthening)
    folder.mkdir(parents=True, exist_ok=True)

    def verdict(candidate: Candidate | None, reason: str, details: dict | None = None):
        (folder / "result.json").write_text(json.dumps(
            {"solver": solver.id, "compatible": candidate is not None, "candidate": candidate.id if candidate else None,
             "reason": reason, "details": details or {}}, indent=1))
        ctx.log(f"A2 integrate {solver.id} + module: {'compatible' if candidate else 'incompatible'}: {reason[:200]}")
        return candidate, reason

    # 1. Static compatibility.
    error = static.syntax_error(solver.solver) or static.syntax_error(strengthening)
    if error:
        return verdict(None, f"code does not parse: {error}")
    facts = static.analyse(solver.solver)
    if not facts.exports_model:
        return verdict(None, "the solver does not export its model; missing: " + ", ".join(facts.missing_exports()))
    names = static.code_names(strengthening)
    if "separate" not in static.analyse(strengthening).defines:
        return verdict(None, "the module does not define separate(instance, point, round_index)")
    clash = sorted((names - {"separate"}) & facts.names)
    if clash:
        return verdict(None, f"the module redefines names of the solver: {clash[:10]}")
    try:
        _safety(solver.solver, strengthening)
    except safety.Unsafe as unsafe:
        return verdict(None, f"safety check failed: {unsafe}")
    if not problem.public:
        return verdict(None, "no public instance to check the variable mapping on")

    # 2. Variable names: run the module on the solver's exported model of the first public case.
    case = problem.public[0]
    composed = engine.compose(solver.solver, strengthening)
    program, out = folder / "solve.py", folder / "check.json"
    program.write_text(composed)
    out.unlink(missing_ok=True)
    args = [str(program), case.path, str(out), "--lp-seconds", str(LP_SECONDS)]
    known = ctx.run_dir / "solutions" / solver.id / f"{case.name}.json"
    if known.is_file():
        args += ["--solution", str(known)]
    timeout = min(INTEGRATION_TIMEOUT_S, max(30.0, ctx.budget.remaining_s()))
    run = engine.run_helper(ctx.python, HELPER, args, timeout=timeout)
    try:
        check = json.loads(out.read_text())
    except (OSError, ValueError):
        why = "timed out" if run.get("timed_out") else f"exit code {run.get('code')}"
        return verdict(None, f"the integration check gave no verdict ({why}): {run.get('output', '')[-300:]}")
    if not check.get("ok"):
        parts = []
        if check.get("unknown_count"):
            parts.append(f"{check['unknown_count']} variable name(s) unknown to the solver's model, e.g. "
                         f"{check['unknown'][:5]}")
        parts += [str(e)[:300] for e in check.get("errors", [])[:3]]
        return verdict(None, "incompatible on " + case.name + ": " + "; ".join(parts), check)

    # 3. The composed program must run (and be feasible) on that case.
    candidate = Candidate(solver=solver.solver, origin="A2+A4", method=solver.method, parent=solver.id,
                          strengthening=strengthening, mapping=dict(solver.mapping), uses_mip=True,
                          exports_model=True, formulation_version=solver.formulation_version)
    report = _run_first(problem, composed, candidate.id, ctx)
    result = report.results[0]
    if result.status not in RUNNABLE or result.status == INFEASIBLE:
        return verdict(None, f"the composed program failed on {case.name}: {result.status}: {result.message[:300]}",
                       {"check": check, "first_run": _first_run(result)})
    cuts = sum(check.get("cuts", {}).values())
    reason = (f"compatible: {check['variables']} model variables; separate() returned {cuts} cut(s) at "
              f"{len(check.get('cuts', {}))} test point(s) on {case.name}"
              + (", all names in the model" if cuts else " (no cut returned: names not exercised)")
              + ("; to_variables() names checked" if check.get("mapping_checked") else "")
              + f"; composed program {result.status} on {case.name}"
              + (f" (objective {result.objective:.10g})" if result.objective is not None else "")
              + f" in {result.seconds:.1f}/{result.limit} s")
    candidate.metrics = {"integration": check, "first_run": _first_run(result), "names_verified": bool(cuts)}
    candidate.notes = reason
    ctx.save(f"a2/candidate-{candidate.id}.json", candidate.to_dict())
    return verdict(candidate, reason, {"check": check})
