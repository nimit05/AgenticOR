"""The opposite-model audit of A5's test logic (amendment section 2: "A separate opposite-model context audits
A5's test logic"). Owner: A5 helpers. Generic: nothing here names a problem.

In a paired run (fora/paired.py) each track's A5 is the model opposite the track's authors. This audit is run by
the model opposite A5 (role "audit"; in a paired run the track's pinned author model) in a FRESH context: it sees
the specification, A5's invariants, A5's verifier source and A5's tiny cases with their expected outcomes, and
nothing from any author conversation, solver or sealed set.

A finding is CONFIRMED only when it is reproduced against the published checker (the Main track's definition of
feasibility), the way A5's own REVISE needs a reproducible defect:
  - verifier: the auditor gives an instance and a solution; the published checker and A5's verifier disagree on
    feasibility (or on the objective beyond a 1e-6 relative tolerance) and the checker agrees with the auditor;
  - tiny: the auditor gives a solution of a tiny case that the published checker accepts and that is strictly
    better than the optimum A5 expects (or a feasible solution of a case A5 expects infeasible).
Everything else is an unconfirmed hypothesis (recorded, blocks nothing). Without a published checker nothing can
be confirmed. Decision: REVISE with at least one confirmed finding, else PASS; "unavailable" when the auditor gave
no valid reply (a missing audit).

Correction (correct(); [paired] audit = "hold", the default): a confirmed defect holds the track's nominees UNTIL
A5's tests are corrected. A refuted tiny-case expectation is corrected from the checker's own verdict, with no model
call (the claimed optimum becomes unknown; a case A5 called infeasible becomes known feasible). A verifier defect goes
back to A5 (role "a5:audit": the track's A5 model, the owner of the tests) once, with the reproduced disagreements;
its corrected verifier is adopted only if it agrees with the published checker on every confirmed witness and on
every enumerated tiny solution the checker judged. Every confirmed finding is then reproduced again against the
corrected kit: the tests count as corrected only when none still reproduces.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from fora import engine, llm
from fora.types import INFEASIBLE, OK, PASS, REVISE, BudgetExceeded, Case, Context, Kit, Problem

ROLE = "audit"
UNAVAILABLE = "unavailable"
VERIFIER_CHARS = 30_000
TINY_BYTES = 6_000  # tiny instances up to this size are shown raw
MAX_FINDINGS = 8
TOL = 1e-6

SYSTEM = ("You audit the TEST LOGIC of an independent checker (A5) for an optimization solver. You are not the checker "
          "and not an author; you have never seen any solver. Find concrete defects in the checker's tests: a "
          "verifier that accepts an infeasible solution or rejects a feasible one, computes the objective wrongly, or "
          "misreads the statement; a tiny case whose expected optimum or feasibility is wrong; an invariant that "
          "contradicts the statement. Report a defect only with a concrete witness (an instance and a solution) when "
          "you can; say PASS when you find none. Never speculate about solvers.")

TASK = """# Task: audit A5's tests against the specification

{spec}

## A5's invariants
{invariants}

## A5's verifier (Python; verify(instance, solution) -> {{"feasible", "objective", "violations"}})
```python
{verifier}
```

## A5's tiny cases with their expected outcomes
{tiny}

Reply with one ```json block and nothing else:
{{"decision": "PASS" | "REVISE",
  "findings": [{{"target": "verifier" | "tiny" | "invariant",
                 "name": "<tiny case name or invariant id; empty for the verifier>",
                 "requirement": "<the statement's rule at stake>",
                 "problem": "<what is wrong, one or two sentences>",
                 "instance": <a small instance object, or null to use the named tiny case>,
                 "solution": <a solution object in the solution schema, or null>,
                 "feasible": true | false | null,
                 "objective": <its objective value, or null>}}],
  "summary": "<one sentence>"}}
At most {limit} findings. A finding without a witness is recorded as a hypothesis only."""


def _invariant_text(kit: Kit) -> str:
    return "\n".join(f"- {i}" for i in kit.invariants) or "(none)"


def _tiny_text(kit: Kit) -> str:
    rows = []
    for case in kit.tiny:
        expected = {k: v for k, v in (case.expected or {}).items() if k in ("feasible", "objective", "why")}
        try:
            raw = Path(case.path).read_text()
        except OSError:
            raw = ""
        shown = raw.strip() if raw and len(raw) <= TINY_BYTES else f"({len(raw)} bytes, not shown)"
        rows.append(f"### {case.name}\nexpected: {json.dumps(expected)}\n```json\n{shown}\n```")
    return "\n\n".join(rows) or "(no tiny cases)"


def messages(problem: Problem, kit: Kit) -> list[dict]:
    verifier = kit.verifier if len(kit.verifier) <= VERIFIER_CHARS else kit.verifier[:VERIFIER_CHARS] + "\n# ... (clipped)"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": TASK.format(spec=problem.spec_text(), invariants=_invariant_text(kit),
                                                     verifier=verifier or "# (no verifier)", tiny=_tiny_text(kit),
                                                     limit=MAX_FINDINGS)}]


def _parse(reply: str) -> dict:
    data = llm.extract_json(reply)
    decision = str(data.get("decision", "")).upper()
    if decision not in (PASS, REVISE):
        raise ValueError(f"decision must be PASS or REVISE, got {data.get('decision')!r}")
    findings = data.get("findings") or []
    if not isinstance(findings, list):
        raise ValueError("findings must be a list")
    return {"decision": decision, "findings": [f for f in findings if isinstance(f, dict)][:MAX_FINDINGS],
            "summary": str(data.get("summary") or "")[:500]}


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def _confirm(problem: Problem, kit: Kit, finding: dict, ctx: Context, folder: Path, n: int) -> dict:
    """Reproduce one finding against the published checker (and A5's verifier). Returns the finding with
    "confirmed" (bool) and "evidence"."""
    out = dict(finding)
    out["confirmed"] = False
    if not problem.checker:
        return out | {"evidence": "no published checker: unconfirmable (hypothesis)"}
    solution = finding.get("solution")
    if not isinstance(solution, dict):
        return out | {"evidence": "no solution given: hypothesis"}
    target = str(finding.get("target") or "")
    tiny = {c.name: c for c in kit.tiny}
    case = tiny.get(str(finding.get("name") or "")) if target == "tiny" else None
    instance = finding.get("instance")
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(instance, dict):
        instance_path = folder / f"f{n}-instance.json"
        instance_path.write_text(json.dumps(instance))
    elif case is not None:
        instance_path = Path(case.path)
    else:
        return out | {"evidence": "no instance given: hypothesis"}
    solution_path = folder / f"f{n}-solution.json"
    solution_path.write_text(json.dumps(solution))
    try:
        status, message, objective = engine.check(ctx.python, problem.checker, str(instance_path), solution_path)
    except Exception as error:  # noqa: BLE001
        return out | {"evidence": f"the published checker could not run: {type(error).__name__}: {error}"}
    evidence = {"checker": status, "message": message[:200], "checker_objective": objective}
    if status not in (OK, INFEASIBLE):  # the checker could not judge it: a defective witness, not a verdict
        return out | {"evidence": evidence | {"why": "the published checker gave no verdict"}}
    checker_ok = status == OK
    if target == "tiny" and case is not None and isinstance(instance, dict) is False:
        expected = case.expected or {}
        if expected.get("feasible") is False and checker_ok:
            return out | {"confirmed": True, "evidence": evidence | {"why": "A5 expects the case infeasible; the "
                                                                              "published checker accepts this solution"}}
        target_value = expected.get("objective")
        if checker_ok and isinstance(target_value, (int, float)) and objective is not None:
            better = objective > target_value if problem.direction == "maximize" else objective < target_value
            if better and not _close(objective, float(target_value)):
                return out | {"confirmed": True, "evidence": evidence | {
                    "why": f"A5 expects the optimum {target_value}; the published checker accepts {objective}"}}
        return out | {"evidence": evidence | {"why": "not reproduced against A5's expectation"}}
    if not kit.verifier:
        return out | {"evidence": evidence | {"why": "A5 has no verifier"}}
    try:
        from fora.agents import a5_checker as a5

        verdict = a5.verify(problem, kit, Case("audit", str(instance_path), 1, "tiny"), str(solution_path), ctx)
    except Exception as error:  # noqa: BLE001
        return out | {"evidence": evidence | {"why": f"A5's verifier could not run: {type(error).__name__}: {error}"}}
    evidence["verifier"] = {k: verdict.get(k) for k in ("feasible", "objective", "violations", "error")}
    if verdict.get("feasible") is None:
        return out | {"evidence": evidence | {"why": "A5's verifier gave no verdict"}}
    disagree = bool(verdict["feasible"]) != checker_ok
    if not disagree and checker_ok and objective is not None and isinstance(verdict.get("objective"), (int, float)):
        disagree = not _close(float(verdict["objective"]), float(objective))
    claimed = finding.get("feasible")
    agrees_with_auditor = claimed is None or bool(claimed) == checker_ok
    if disagree and agrees_with_auditor:
        return out | {"confirmed": True, "evidence": evidence | {"why": "A5's verifier and the published checker "
                                                                          "disagree on this solution"}}
    return out | {"evidence": evidence | {"why": "A5's verifier agrees with the published checker" if not disagree
                                          else "the checker does not side with the auditor"}}


def audit(problem: Problem, kit: Kit, ctx: Context, *, out_dir: Path) -> dict:
    """The audit of A5's tests (module docstring). Writes <out_dir>/audit.json. Returns {"decision": PASS | REVISE |
    "unavailable", "confirmed": [...], "hypotheses": [...], "summary", "time", "error"?}. Raises BudgetExceeded only
    when the problem's wall-clock budget is spent."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    record: dict = {"decision": UNAVAILABLE, "confirmed": [], "hypotheses": [], "summary": "", "time": round(started, 3),
                    "role": ROLE, "subject": "A5 kit (invariants, verifier, tiny cases)"}
    conversation = messages(problem, kit)
    parsed, error = None, ""
    for attempt in range(2):
        try:
            reply = ctx.ask(ROLE, conversation)
        except BudgetExceeded as failure:
            if ctx.budget.remaining_s() <= 0:
                raise
            error = f"{type(failure).__name__}: {str(failure)[:300]}"
            break
        except llm.LLMError as failure:
            error = f"{type(failure).__name__}: {str(failure)[:300]}"
            break
        try:
            parsed = _parse(reply)
            break
        except (ValueError, TypeError, KeyError, AttributeError) as failure:
            error = f"malformed reply: {str(failure)[:300]}"
            conversation = conversation + [{"role": "assistant", "content": reply},
                                           {"role": "user", "content": f"Your reply was rejected: {error}. Reply again "
                                                                       "in exactly the requested format."}]
    if parsed is None:
        record["error"] = error or "no reply"
        (out_dir / "audit.json").write_text(json.dumps(record, indent=2, default=str))
        return record
    findings = [_confirm(problem, kit, f, ctx, out_dir / "witnesses", n) for n, f in enumerate(parsed["findings"], 1)]
    confirmed = [f for f in findings if f["confirmed"]]
    record |= {"decision": REVISE if confirmed else PASS, "auditor_decision": parsed["decision"],
               "confirmed": confirmed, "hypotheses": [f for f in findings if not f["confirmed"]],
               "summary": parsed["summary"], "seconds": round(time.time() - started, 1)}
    (out_dir / "audit.json").write_text(json.dumps(record, indent=2, default=str))
    return record


CORRECT_TASK = """# Task: correct your verifier
An independent audit of your tests reproduced the disagreements below between your verifier and the published
competition checker, which defines feasibility and the objective for scoring in this track. Read the statement
again and correct your verifier so that it follows the statement exactly and agrees with the checker on these
solutions; keep every other check it makes. Reply with the complete corrected module (it defines
verify(instance, solution) -> {"feasible": bool, "objective": float | None, "violations": [str]}) in one ```python
block."""


def _files(finding: dict, kit: Kit, folder: Path, n: int) -> tuple[Path, Path] | None:
    """(instance path, solution path) of a finding's witness, written into `folder`; None without one."""
    solution = finding.get("solution")
    if not isinstance(solution, dict):
        return None
    folder.mkdir(parents=True, exist_ok=True)
    instance = finding.get("instance")
    if isinstance(instance, dict):
        instance_path = folder / f"c{n}-instance.json"
        instance_path.write_text(json.dumps(instance))
    else:
        case = {c.name: c for c in kit.tiny}.get(str(finding.get("name") or ""))
        if case is None:
            return None
        instance_path = Path(case.path)
    solution_path = folder / f"c{n}-solution.json"
    solution_path.write_text(json.dumps(solution))
    return instance_path, solution_path


def _correct_tiny(kit: Kit, findings: list[dict]) -> tuple[list[Case], list[str]]:
    """Refuted tiny expectations corrected from the checker's verdict (no model call)."""
    tiny, fixed = list(kit.tiny), []
    for finding in findings:
        name = str(finding.get("name") or "")
        evidence = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}
        for k, case in enumerate(tiny):
            if case.name != name:
                continue
            expected = dict(case.expected or {})
            refuted = {k2: expected.get(k2) for k2 in ("feasible", "objective")}
            expected.update(feasible=True, objective=None, best_known=evidence.get("checker_objective"),
                            refuted={"expected": refuted, "by": "the published checker (audit of A5's tests)",
                                     "why": str(evidence.get("why") or "")[:200]})
            tiny[k] = dataclasses.replace(case, expected=expected)
            fixed.append(f"tiny {name}: expectation {refuted} refuted by the published checker; optimum now unknown")
    return tiny, fixed


def correct(problem: Problem, kit: Kit, record: dict, ctx: Context, *, out_dir: Path) -> dict:
    """Correct A5's tests against the audit's CONFIRMED findings (module docstring). Returns {"corrected": bool,
    "kit": the corrected Kit (the input kit when nothing changed), "fixed": [...], "still": [findings that still
    reproduce], "why"}. Raises BudgetExceeded only when the problem's wall-clock budget is spent."""
    out_dir = Path(out_dir)
    confirmed = [f for f in record.get("confirmed") or [] if isinstance(f, dict)]
    result = {"corrected": not confirmed, "kit": kit, "fixed": [], "still": [], "why": ""}
    if not confirmed:
        return result | {"why": "nothing confirmed"}
    tiny, fixed = _correct_tiny(kit, [f for f in confirmed if f.get("target") == "tiny"])
    new = dataclasses.replace(kit, tiny=tiny, invariants=list(kit.invariants))
    verifier = [f for f in confirmed if f.get("target") == "verifier"]
    if verifier and kit.verifier:
        from fora.agents import a5_checker as a5

        jobs, expect, shown = [], {}, []
        for n, finding in enumerate(verifier, 1):
            files = _files(finding, kit, out_dir / "witnesses", n)
            evidence = finding.get("evidence") if isinstance(finding.get("evidence"), dict) else {}
            if files is None:
                continue
            jobs.append((f"d{n}", str(files[0]), str(files[1])))
            expect[f"d{n}"] = (evidence.get("checker"), evidence.get("checker_objective"))
            shown.append(f"## Disagreement {n}: {finding.get('problem') or ''}\nInstance:\n```json\n"
                         f"{files[0].read_text()[:4000]}\n```\nSolution:\n```json\n{files[1].read_text()[:3000]}\n```\n"
                         f"The published checker: {evidence.get('checker')} (objective {evidence.get('checker_objective')}); "
                         f"your verifier: {json.dumps(evidence.get('verifier'))[:400]}")
        for case in kit.tiny:  # a correction must keep agreeing with the checker on A5's enumerated tiny solutions
            exp = case.expected or {}
            check = (exp.get("checks") or {}).get("checker")
            if exp.get("solution") and check and Path(exp["solution"]).is_file():
                jobs.append((f"t:{case.name}", case.path, exp["solution"]))
                expect[f"t:{case.name}"] = (check.get("status"), check.get("objective"))
        prompt = (problem.spec_text() + "\n\n# Your verifier\n```python\n" + kit.verifier[:VERIFIER_CHARS]
                  + "\n```\n\n" + "\n\n".join(shown) + "\n\n" + CORRECT_TASK)
        try:
            code, _ = a5._ask(ctx, "a5:audit", [{"role": "system", "content": a5.SYSTEM},
                                                 {"role": "user", "content": prompt}],
                              lambda reply: a5._checked_code(a5._code_of(reply), "verify", 2), reasks=1)
        except a5._Unavailable as error:
            code, result["why"] = None, f"A5 gave no corrected verifier: {error}"
        if code:
            verdicts = a5._verify_many(ctx, code, jobs)
            disagree = [key for key, (status, objective) in expect.items()
                        if not a5._agrees(verdicts.get(key), status, objective)]
            if disagree:
                result["why"] = f"the corrected verifier still disagrees with the published checker on {disagree[:5]}"
            else:
                note = "verifier corrected after the opposite-model audit of A5's tests"
                new = dataclasses.replace(new, verifier=code, invariants=[*new.invariants, f"I-AUDIT [correction] {note}"],
                                          notes="\n".join(filter(None, [kit.notes, note])))
                fixed.append(f"verifier: corrected; agrees with the published checker on {len(jobs)} solution(s)")
    still = [f for n, f in enumerate(confirmed, 1)
             if _confirm(problem, new, f, ctx, out_dir / "recheck", n).get("confirmed")]
    result.update(kit=new, fixed=fixed, still=[{k: f.get(k) for k in ("target", "name", "problem")} for f in still],
                  corrected=not still)
    if not still:
        result["why"] = f"every confirmed finding ({len(confirmed)}) no longer reproduces against the corrected tests"
    elif not result["why"]:
        result["why"] = f"{len(still)} confirmed finding(s) still reproduce"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "correction.json").write_text(json.dumps({k: v for k, v in result.items() if k != "kit"}, indent=2,
                                                        default=str))
    return result
