"""A2 - systems programmer (architecture sections 1, 3). Owner: A1A2 agent.

Translates the reviewed model into an efficient solver with open-source tools, keeps input handling,
output reconstruction and validation outside the evolvable blocks, reserves time for validation and
output, retains a feasible fallback, and maps every requirement to a model constraint, data structure or
check. Repairs implementation defects reported by A5. Integrates A3/A4 changes (checks compatibility).
The generated-solver contract is in CONTRACTS.md (model-facing text in a2_prompts.CONTRACT).

Feasibility gate (A2's integration check before C1, improvement 6): build() and repair() take `gate`, A6's
feature-rich TRAIN cases with a planted witness (every optional constraint family active). After the first
public case runs, the candidate runs on them; an empty, infeasible, crashed or late answer there is A2's own
defect with a witness (the case): it goes back to A2 (a2:fix) like a crash, within the same repair budget,
and is recorded in Candidate.metrics["gate"]. A candidate that still fails the gate is kept only as the
fallback (C1 then runs the same cases and A5 routes the failure).

Model calls (all charged to role "a2"): a2:build (first version), a2:repair (answer to A5), a2:fix (A2's
own follow-up after a reply that could not run), a2:migrate (a legacy release without editable source, paired runs),
a2:feasibility (the feasibility-repair line of a problem that keeps failing the same blocking cases, P1-a). A reply is one ```python block (the whole solver) and one
```json block {"mapping": {requirement id: component}, "notes": str}. Generated code is only extracted
and checked, never edited. integrate() makes no model call.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from fora import alns, combined, dossier, engine, feasibility, hybrid, lessons, recompute, safety
from fora import strategy as strategies
from fora.agents import a2_prompts as prompts
from fora.agents import a2_static as static
from fora.agents.a1_text import code_block, json_block, public_stats
from fora.types import (CHECKER_ERROR, INFEASIBLE, OK, BudgetExceeded, Candidate, Case, Context, Formulation,
                        Method, Problem, Report, Review, RunResult, digest)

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
    gate_failures: int = 0  # feature-rich training cases answered empty, infeasibly, late or not at all

    @property
    def rank(self) -> tuple:
        """Fallback preference: fewer gate failures, then fewer contract gaps."""
        gaps = len((self.candidate.metrics or {}).get("gaps", [])) if self.candidate else 99
        return (self.gate_failures, gaps)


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


def late_gaps(report: Report) -> list[str]:
    """The time budget, checked on real runs (contract point 3): a run that answered but ended after the contract
    deadline plus the exit allowance (engine.time_budget(limit) + engine.EXIT_ALLOWANCE_S, i.e. 90% of the limit)
    leaves too little room on a larger instance or a slower machine."""
    out = []
    for r in report.results:
        if r.status in RUNNABLE and r.limit and r.seconds > engine.time_budget(r.limit) + engine.EXIT_ALLOWANCE_S:
            out.append(f'On "{r.case}" the program ended after {r.seconds:.1f} s of its {r.limit} s limit, past the '
                       f"contract deadline ({engine.time_budget(r.limit):.0f} s from process start, then about "
                       f"{engine.EXIT_ALLOWANCE_S:.0f} s to write and exit): stop by the deadline (contract point 3).")
    return out


def _run_first(problem: Problem, source: str, candidate_id: str, ctx: Context) -> Report:
    return engine.evaluate(source, [problem.public[0]], slug=problem.slug, python=ctx.python,
                           checker=recompute.checker_for(problem, ctx), workers=1,
                           keep=ctx.run_dir / "solutions" / candidate_id)


def _run_gate(problem: Problem, source: str, candidate_id: str, ctx: Context, gate: list[Case]) -> tuple[Report, list]:
    """The feasibility gate: run on the feature-rich witnessed TRAIN cases; returns (report, failures) where
    failures are (case, result, classification) of a feasibility class (fora.feasibility.FEASIBILITY)."""
    report = engine.evaluate(source, list(gate), slug=problem.slug, python=ctx.python,
                             checker=recompute.checker_for(problem, ctx), workers=max(1, ctx.workers),
                             keep=ctx.run_dir / "solutions" / candidate_id / "gate")
    failures = []
    for case, result in zip(gate, report.results):
        info = feasibility.classify(result, case, direction=problem.direction)
        if feasibility.is_feasibility_failure(info["class"]):
            failures.append((case, result, info))
    return report, failures


def _gate_record(gate: list[Case], report: Report, failures: list) -> dict:
    failed = {case.name: info for case, _result, info in failures}
    return {"cases": [c.name for c in gate],
            "results": [{"case": r.case, "status": r.status, "objective": r.objective, "seconds": r.seconds,
                         "limit": r.limit, "class": (failed.get(r.case) or {}).get("class"),
                         "message": (r.message or "")[:200]} for r in report.results],
            "failed": sorted(failed), "witnesses": {c.name: c.path for c, _r, _i in failures}}


def _attempt(reply: str, *, problem: Problem, formulation: Formulation, method: Method, ctx: Context,
             origin: str, parent: str | None, strengthening: str | None, previous: str | None,
             needs_mip: bool, gate: list[Case] = (), priced: bool = False) -> _Attempt:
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
    source = engine.compose(code, strengthening)
    report = _run_first(problem, source, candidate.id, ctx)
    result = report.results[0]
    if result.status not in RUNNABLE:
        return _Attempt(prompts.failure_message(result), candidate, report)
    gaps = static.contract_gaps(facts, needs_mip=needs_mip) + late_gaps(report) + (
        alns.gaps(code, priced=True) if priced else _alns_gaps(ctx, method, code))  # priced: the hybrid (task 13)
    candidate.metrics = {"first_run": _first_run(result), "gaps": gaps,
                         "unmapped": [r.id for r in formulation.requirements if r.id not in mapping]}
    failures: list = []
    if gate:
        gate_report, failures = _run_gate(problem, source, candidate.id, ctx, list(gate))
        candidate.metrics["gate"] = _gate_record(list(gate), gate_report, failures)
        report = Report(report.results + gate_report.results)
        gaps += [g for g in late_gaps(gate_report) if g not in gaps]
        candidate.metrics["gaps"] = gaps
    if failures:
        return _Attempt(prompts.gate_message(result, failures, gaps), candidate, report, True, len(failures))
    if not gaps:
        return _Attempt(None, candidate, report, runnable=True)
    return _Attempt(prompts.fix_message(
        f'The solver runs on "{result.case}" (status {result.status}), but it misses part of the contract:\n- '
        + "\n- ".join(gaps) + "\nKeep everything that works and fix only these points."), candidate, report, True)


def _develop(problem: Problem, formulation: Formulation, method: Method, ctx: Context, messages: list[dict], *,
             role: str, origin: str, parent: str | None = None, strengthening: str | None = None,
             previous: str | None = None, needs_mip: bool = False, gate: list[Case] = (),
             priced: bool = False) -> Candidate:
    """Ask, check and run; on a defect of A2's own (no code, unsafe, crash, timeout, memory, no or invalid
    output, a failed feasibility gate, contract gaps) send it back, at most settings.budget["repairs"] times.
    A runnable candidate that fails the gate or has contract gaps is kept as the fallback (fewest gate
    failures first, then fewest gaps). `priced` (plan task 13, the hybrid integration): the ALNS layout with its
    pricing section is part of the contract (fora.alns.gaps(priced=True))."""
    if not problem.public:
        raise BuildFailed(f"{problem.slug} has no public instance to run")
    repairs = max(0, int(ctx.settings.budget.get("repairs", 3)))
    history: list[dict] = []
    fallback: _Attempt | None = None
    last: Report | None = None
    reply = ctx.ask(role, messages)
    attempt = 0
    while True:
        outcome = _attempt(reply, problem=problem, formulation=formulation, method=method, ctx=ctx,
                           origin=origin, parent=parent, strengthening=strengthening, previous=previous,
                           needs_mip=needs_mip, gate=gate, priced=priced)
        status = outcome.report.results[0].status if outcome.report else "rejected"
        history.append({"attempt": attempt, "candidate": outcome.candidate.id if outcome.candidate else None,
                        "status": status, "gate_failures": outcome.gate_failures,
                        "problem": (outcome.problem or "")[:400]})
        last = outcome.report or last
        if outcome.runnable and outcome.problem is None:
            return _accept(outcome.candidate, history, ctx, method=method, formulation=formulation)
        if outcome.runnable and (fallback is None or outcome.rank <= fallback.rank):
            fallback = outcome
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
        return _accept(fallback.candidate, history, ctx, method=method, formulation=formulation)
    first_line = (history[-1]["problem"] or "").splitlines()[0] if history else ""
    raise BuildFailed(f"A2: no runnable solver for method {method.name!r} after {len(history)} attempt(s); "
                      f"last: {first_line}", last)


def _strategy(ctx: Context, method: Method) -> tuple:
    """Plan task 10: (plan section, rules) of `method`'s strategy plan for A2's prompt when [strategy] is on; () else
    (the control's prompt, unchanged). Plan task 11: for the alns variant (its plan selects alns and [strategy] alns is
    on) the rules end with the ALNS contract (fora.alns.A2_CONTRACT); plan task 13: for the hybrid variant (its plan
    selects hybrid, every switch it needs on) the ALNS contract and the hybrid's build note (fora.hybrid.A2_BUILD: the
    unpriced ALNS first)."""
    if not strategies.enabled(ctx.settings):
        return ()
    section = strategies.a2_section(method)
    if not section[0]:
        return ()
    values = strategies.settings(ctx.settings)
    contract = "\n\n".join(t for t in (alns.a2_section(method, values), hybrid.a2_section(method, values)) if t)
    return (section[0], section[1] + "\n\n" + contract) if contract else section


def _alns_gaps(ctx: Context, method: Method, code: str) -> list[str]:
    """Plan task 11: the ALNS layout gaps (fora.alns.gaps) of a build of the alns variant, repaired like the other
    contract gaps while the budget allows; [] for every other method and with [strategy] alns off."""
    if not strategies.enabled(ctx.settings) or not alns.method_applies(method, strategies.settings(ctx.settings)):
        return []
    return alns.gaps(code)


def _accept(candidate: Candidate, history: list[dict], ctx: Context, *, method: Method | None = None,
            formulation: Formulation | None = None) -> Candidate:
    candidate.metrics["attempts"] = len(history)
    candidate.metrics["history"] = history
    plan = getattr(method, "strategy", None)
    if strategies.valid(plan) and strategies.enabled(ctx.settings):  # plan task 10: the plan it was built from
        candidate.metrics["strategy"] = {
            "variant": plan["selected"], "method": method.name, "plan_sha256": strategies.plan_digest(plan),
            "plan": dict(plan), "requirements": strategies.requirement_texts(formulation, plan) if formulation else {},
            "parent": candidate.parent, "origin": candidate.origin}
    ctx.save(f"a2/candidate-{candidate.id}.json", candidate.to_dict())
    first = candidate.metrics.get("first_run", {})
    gate = candidate.metrics.get("gate") or {}
    ctx.log(f"A2: candidate {candidate.id} ({candidate.origin}, {candidate.method}) runnable: "
            f"{first.get('status')} on {first.get('case')} in {first.get('seconds')} s"
            + (f"; feasibility gate {len(gate['cases']) - len(gate['failed'])}/{len(gate['cases'])}"
               if gate.get("cases") else "")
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


def build(problem: Problem, formulation: Formulation, method: Method, ctx: Context, *,
          gate: list[Case] | tuple = ()) -> Candidate:
    """Write the first runnable candidate for `method` from the reviewed formulation. 'Runnable' means:
    passes fora.safety.check, and on the first (smallest) public case finishes in time and writes a
    JSON object with a numeric objective_value (statuses ok or infeasible). Crash / timeout / no output /
    invalid output are A2's own to repair (up to settings.budget["repairs"]); an infeasible verdict on the
    public case is left for A5's first-run review. `gate`: the feasibility gate (module docstring): a
    feasibility failure on a witnessed feature-rich case is A2's own to repair. Candidate.origin "A2",
    .mapping requirement -> component, .uses_mip, .exports_model, .formulation_version, .metrics["gate"].
    Saves a2/candidate-<id>.json."""
    # Withhold diagnostic examples during independent design. The same gate still runs on every attempt.
    fresh = combined.discovery(ctx.settings)
    messages = prompts.build_messages(problem, formulation, method, public_stats(problem),
                                      dossier.guidance(ctx, "a2", method=method), gate=() if fresh else gate,
                                      history=lessons.patterns(ctx.run_dir) if fresh else lessons.section(ctx.run_dir, "a2"),
                                      strategy=_strategy(ctx, method))
    return _develop(problem, formulation, method, ctx, messages, role="a2:build", origin="A2",
                    needs_mip=method.uses_mip, gate=list(gate))


def repair(problem: Problem, formulation: Formulation, candidate: Candidate, review: Review, ctx: Context,
           report: Report | None = None, *, gate: list[Case] | tuple = ()) -> Candidate:
    """Fix the implementation per A5's feedback for A2 (raw decisions, variable domains, decoding,
    serialization, deadline, feasibility-first construction). Returns a new runnable candidate (parent =
    candidate.id), checked on `gate` like build()."""
    method = _method_of(formulation, candidate)
    messages = prompts.repair_messages(problem, formulation, method, candidate, review, report, public_stats(problem),
                                       dossier.guidance(ctx, "a2", method=method), gate=gate,
                                       history=lessons.section(ctx.run_dir, "a2"), strategy=_strategy(ctx, method))
    return _develop(problem, formulation, method, ctx, messages, role="a2:repair",
                    origin=candidate.origin if candidate.strengthening else "A2", parent=candidate.id,
                    strengthening=candidate.strengthening, previous=candidate.solver, needs_mip=method.uses_mip,
                    gate=list(gate))


def repair_feasibility(problem: Problem, formulation: Formulation, candidate: Candidate, ctx: Context,
                       report: Report | None = None, *, failing: list[Case] | tuple = (), gate: list[Case] | tuple = (),
                       seed: str = "", attempts: list[dict] | tuple = (), attribution: dict | None = None) -> Candidate:
    """The feasibility-repair line (reviewer item P1-a; role a2:feasibility, charged to a2): make the strongest
    available solver answer the known-feasible cases it fails (`failing`: blocking regression cases first, each shown
    with its size, structure, outcome and the checker's message) without breaking what passes; the prompt carries the
    failure history of earlier attempts (fora.lessons). No review is needed to ask: the failures are deterministic
    evidence. Plan task 4: `attempts`, the line's earlier repairs (what each fixed, broke or left unmeasured, and
    why it was or was not kept), and `attribution`, the ablation's verdict on the failing component, go into the
    prompt too. Returns a new runnable candidate (parent = candidate.id, origin "A2"), checked on `gate` like build()."""
    method = _method_of(formulation, candidate)
    messages = prompts.feasibility_messages(problem, formulation, method, candidate, report, list(failing),
                                            public_stats(problem), dossier.guidance(ctx, "a2", method=method),
                                            gate=gate, history=lessons.section(ctx.run_dir, "a2"), seed=seed,
                                            attempts=list(attempts), attribution=attribution,
                                            strategy=_strategy(ctx, method))
    return _develop(problem, formulation, method, ctx, messages, role="a2:feasibility", origin="A2",
                    parent=candidate.id, strengthening=candidate.strengthening, previous=candidate.solver,
                    needs_mip=method.uses_mip, gate=list(gate))


def migrate(problem: Problem, formulation: Formulation, legacy: str, sha256: str, ctx: Context, *,
            method: Method | None = None, gate: list[Case] | tuple = ()) -> Candidate:
    """A legacy released solve.py without editable source (amendment section 2): A2 writes a NEW candidate that keeps
    its algorithm under the current contract (role a2:migrate; the harness's hooks and loader are appended by
    engine.compose, never twice). Checked like build() (runnable, gate). Candidate.origin "A2 (migration)", parent =
    the legacy sha256[:12]."""
    method = method or Method(name="incumbent (migrated)", family="", rank=0, plan="Keep the legacy program's algorithm.",
                              applies="", resources="", reproducible="", experiment="")
    messages = prompts.migration_messages(problem, formulation, method, legacy, sha256, public_stats(problem),
                                          dossier.guidance(ctx, "a2", method=method), gate=gate,
                                          history=lessons.section(ctx.run_dir, "a2"))
    return _develop(problem, formulation, method, ctx, messages, role="a2:migrate", origin="A2 (migration)",
                    parent=sha256[:12], previous=legacy, needs_mip=method.uses_mip, gate=list(gate))


def construct(problem: Problem, formulation: Formulation, ctx: Context, *, report: Report | None = None,
              previous: Candidate | None = None, gate: list[Case] | tuple = ()) -> Candidate:
    """The guaranteed chain's construction (decision 3; fora.fallback): when no solver passes the public cases, the
    simplest constraint-respecting feasible construction from the reviewed formulation, under the feasibility-first
    contract (role a2:construct). `report`/`previous`: the last construction and its failing results (a repair).
    Checked like build() (runnable, contract gaps, gate). Candidate.origin "A2 (construction)"."""
    method = prompts.CONSTRUCTION_METHOD
    messages = prompts.construction_messages(problem, formulation, public_stats(problem),
                                             dossier.guidance(ctx, "a2", method=method), gate=gate, report=report,
                                             previous=previous.solver if previous is not None else None,
                                             history=lessons.section(ctx.run_dir, "a2"))
    return _develop(problem, formulation, method, ctx, messages, role="a2:construct", origin="A2 (construction)",
                    parent=previous.id if previous is not None else None, needs_mip=False, gate=list(gate))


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


def integrate_decomposition(problem: Problem, formulation: Formulation, parent: Candidate, record: dict, ctx: Context,
                            *, gate: list[Case] | tuple = ()) -> Candidate:
    """Plan task 12: integrate an APPROVED A4 decomposition proposal (`record`, the version that passed C4 with every
    rejected or unchecked claim removed: fora.agents.a4_research.proposal_record) into `parent`'s generated body through
    a recorded reply (role a2:decomposition). Checked like build() (safe, runnable on the first public case under the
    published checker, contract gaps, `gate`). Candidate.origin "A2+A4", parent = parent.id, the parent's method and
    its reviewed cut module unchanged (strengthening);
    metrics["decomposition"] binds the proposal's version, SHA-256, proof status and the claims a solver may act on
    (fora.relaxation.claims_allowed); the edit boundaries are recorded (fora.strategy.boundaries)."""
    from fora import relaxation

    method = _method_of(formulation, parent)
    proposal = record["proposal"]
    texts = {r.id: f"[{r.kind}] {r.text}" for r in formulation.requirements}
    messages = prompts.decomposition_messages(problem, formulation, method, parent, relaxation.render(proposal, texts),
                                              relaxation.A2_RULES, public_stats(problem),
                                              dossier.guidance(ctx, "a2", method=method), gate=gate,
                                              history=lessons.section(ctx.run_dir, "a2"))
    candidate = _develop(problem, formulation, method, ctx, messages, role="a2:decomposition", origin="A2+A4",
                         parent=parent.id, strengthening=parent.strengthening, previous=parent.solver,
                         needs_mip=method.uses_mip, gate=list(gate))
    candidate.metrics["decomposition"] = {
        "sha256": record["sha256"], "version": record["version"], "proof": proposal.get("proof"),
        "claims": [c["id"] for c in relaxation.claims_allowed(proposal)],
        "removed": [{"id": c["id"], "status": c["status"]} for c in proposal.get("removed") or []],
        "review": record.get("review"), "parent": parent.id, "boundaries": strategies.boundaries(candidate.solver)}
    if strategies.valid(record.get("plan")):  # the plan the proposal followed, also for a parent whose method has none
        candidate.metrics["strategy"] = {
            "variant": "decomposition", "method": parent.method, "plan_sha256": record.get("plan_sha256"),
            "plan": dict(record["plan"]), "requirements": dict(record.get("requirements") or {}), "parent": parent.id,
            "origin": candidate.origin}
    ctx.save(f"a2/candidate-{candidate.id}.json", candidate.to_dict())
    return candidate


def integrate_hybrid(problem: Problem, formulation: Formulation, base: Candidate, record: dict, ctx: Context,
                     *, gate: list[Case] | tuple = ()) -> Candidate:
    """Plan task 13: combine the tested unpriced ALNS `base` (a body with a valid ALNS layout: A3's best or the parent)
    with the prices of the APPROVED A4 decomposition proposal `record` (the version variant R integrates) through a
    recorded reply (role a2:hybrid, charged to A2): priced removal operators mixed with the unpriced ones, the refresh
    rule and the fallback (fora.hybrid.INTEGRATION). Checked like build() with the ALNS layout and its pricing section
    as part of the contract (fora.alns.gaps(priced=True)). Candidate.origin "A2+A4", parent = base.id, base's method and
    cut module unchanged; metrics["decomposition"] binds the proposal exactly as for R (so its C3 review, nomination
    and finalize admission check the same approved version), metrics["hybrid"] the ALNS body and the pricing section
    (fora.hybrid.record), metrics["strategy"] the variant "hybrid"."""
    from fora import relaxation

    method = _method_of(formulation, base)
    proposal = record["proposal"]
    texts = {r.id: f"[{r.kind}] {r.text}" for r in formulation.requirements}
    messages = prompts.hybrid_messages(problem, formulation, method, base, relaxation.render(proposal, texts),
                                       relaxation.A2_RULES + "\n\n" + hybrid.INTEGRATION + "\n\n" + alns.A2_CONTRACT,
                                       hybrid.TASK, public_stats(problem), dossier.guidance(ctx, "a2", method=method),
                                       gate=gate, history=lessons.section(ctx.run_dir, "a2"))
    candidate = _develop(problem, formulation, method, ctx, messages, role="a2:hybrid", origin="A2+A4", parent=base.id,
                         strengthening=base.strengthening, previous=base.solver, needs_mip=method.uses_mip,
                         gate=list(gate), priced=True)
    candidate.metrics["decomposition"] = {
        "sha256": record["sha256"], "version": record["version"], "proof": proposal.get("proof"),
        "claims": [c["id"] for c in relaxation.claims_allowed(proposal)],
        "removed": [{"id": c["id"], "status": c["status"]} for c in proposal.get("removed") or []],
        "review": record.get("review"), "parent": base.id, "boundaries": strategies.boundaries(candidate.solver)}
    candidate.metrics["hybrid"] = hybrid.record(base, record, candidate.solver)
    if strategies.valid(record.get("plan")):
        candidate.metrics["strategy"] = {
            "variant": hybrid.VARIANT, "method": base.method, "plan_sha256": record.get("plan_sha256"),
            "plan": dict(record["plan"]), "requirements": dict(record.get("requirements") or {}), "parent": base.id,
            "origin": candidate.origin}
    ctx.save(f"a2/candidate-{candidate.id}.json", candidate.to_dict())
    return candidate
