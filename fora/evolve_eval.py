"""The OpenEvolve evaluator of the evolve worker (Python 3.12). Owner: SEARCH agent.

OpenEvolve loads a two-line shim (`from fora.evolve_eval import evaluate`) written into the job folder and
calls evaluate(program_path, job_path=..., phase=...) through its evaluator_args. Every distinct program
is evaluated once (cached by code digest in <out>/evals/) so phases seeded with an earlier best do not
re-run it, and the ranking survives a killed worker.

mode "solver" (A3): the program is a solver body. Fitness = engine.evaluate(compose(body)) on the job's
    training cases, mean official score against the fixed references, failures 0 (Report.quality).
mode "strengthening" (A4): the program is a separate() module; the job's baseline solver is fixed.
    First the fixed cut validator runs on the validation instances against known feasible solutions:
    a violated known solution gives fitness 0 and the witness as an artifact. Otherwise fitness is the
    quality of compose(solver, module) on the training cases, with the validator's proxy measures.
Artifacts (checker violations, crash tails, witnesses) go back to the model in the next prompt.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from fora import engine, evolve_store, safety
from fora.types import Case, Report, score

ARTIFACT_CHARS = 3000
TAIL_CHARS = 1500


def evaluate(program_path: str, job_path: str | None = None, phase: str | None = None):
    from openevolve.evaluation_result import EvaluationResult

    job = evolve_store.load_job(job_path)
    out = Path(job["out"])
    code = Path(program_path).read_text()
    cached = evolve_store.cached_eval(out, code)
    if cached:
        return EvaluationResult(metrics=dict(cached["metrics"]), artifacts=dict(cached.get("artifacts") or {}))
    start = time.time()
    if job["mode"] == "solver":
        metrics, artifacts, extra = evaluate_solver(job, code)
    else:
        metrics, artifacts, extra = evaluate_strengthening(job, code)
    extra["seconds"] = round(time.time() - start, 2)
    evolve_store.save_eval(out, code, metrics, artifacts, phase or "", extra)
    return EvaluationResult(metrics=metrics, artifacts=artifacts)


# --------------------------------------------------------------------------------------------- shared


def _cases(job: dict) -> list[Case]:
    return [Case.from_dict(c) for c in job["cases"]]


def _failed(job: dict, message: str, key: str) -> tuple[dict, dict, dict]:
    metrics = {"combined_score": 0.0, "feasible": 0.0, "time_share": 1.0, "failures": float(len(job["cases"]))}
    return metrics, {key: message[:ARTIFACT_CHARS]}, {}


def run_cases(job: dict, source: str) -> tuple[Report, int]:
    """Run the composed program on the job's cases; stop after the first (smallest) case if it fails.
    Returns the report and the number of cases (the denominator: unrun cases count as failures)."""
    cases = _cases(job)
    common = dict(slug=job["slug"], python=job["python"], checker=job.get("checker"))
    first = engine.evaluate(source, cases[:1], workers=1, **common)
    if len(cases) > 1 and first.all_ok():
        rest = engine.evaluate(source, cases[1:], workers=int(job.get("workers", 2)), **common)
        return Report(first.results + rest.results), len(cases)
    return first, len(cases)


def report_metrics(job: dict, report: Report, total: int) -> tuple[dict, dict, dict]:
    refs = job.get("references") or {}
    direction = job["direction"]
    run = len(report.results)
    quality = report.quality(direction, refs) * run / total if run else 0.0
    time_share = (report.time_share() * run + (total - run)) / total if run else 1.0
    failures = total - report.feasible
    metrics = {"combined_score": round(quality, 6), "feasible": round(report.feasible / total, 4),
               "time_share": round(time_share, 4), "failures": float(failures)}
    lines, failed = [], []
    for r in report.results:
        if r.ok and r.objective is not None:
            ref = refs.get(r.case)
            versus = f" vs reference {ref:.10g} -> score {score(r.objective, ref, direction):.4f}" if ref is not None else ""
            lines.append(f"{r.case}: feasible, objective {r.objective:.10g}{versus}, {r.seconds:.1f}/{r.limit} s")
        else:
            lines.append(f"{r.case}: {r.status}: {r.message[:300]}")
            failed.append(r)
    if run < total:
        lines.append(f"{total - run} more case(s) not run because the first case failed")
    artifacts = {"per_case": "\n".join(lines)[:ARTIFACT_CHARS]}
    if failed:
        artifacts["failures"] = "\n".join(f"{r.case}: {r.status}: {r.message}" for r in failed)[:ARTIFACT_CHARS]
        crashed = next((r for r in failed if r.log.strip()), None)
        if crashed:
            artifacts["crash_tail"] = f"{crashed.case} output tail:\n" + crashed.log[-TAIL_CHARS:]
    rows = [{k: v for k, v in r.to_dict().items() if k != "log"} for r in report.results]
    return metrics, artifacts, {"report": rows}


# ----------------------------------------------------------------------------------------- A3 solvers


def evaluate_solver(job: dict, code: str) -> tuple[dict, dict, dict]:
    try:
        safety.check(code, entry="solve", arity=2)
    except safety.Unsafe as error:
        return _failed(job, f"Rejected before running: {error}", "safety")
    report, total = run_cases(job, engine.compose(code, job.get("fixed_strengthening")))
    return report_metrics(job, report, total)


# ------------------------------------------------------------------------------------ A4 strengthening


def validate_module(job: dict, source: str, *, certify: bool = False) -> list[dict]:
    """Run the fixed cut validator on each validation instance. Returns the validator outputs."""
    outputs = []
    limit = float(job.get("validator_seconds", 60))
    with tempfile.TemporaryDirectory(prefix="fora-val-") as scratch:
        program = Path(scratch) / "program.py"
        program.write_text(source)
        for k, item in enumerate(job.get("validate") or []):
            target = Path(scratch) / f"out{k}.json"
            args = [str(program), item["instance"], str(target), "--time-limit", str(limit)]
            if item.get("known"):
                args += ["--known", *item["known"]]
            if certify:
                args.append("--certify")
            run = engine.run_helper(job["python"], Path(job["validator"]), args, timeout=limit + 60)
            result = evolve_store.read_json(target)
            if not isinstance(result, dict):
                tail = (run.get("output") or "")[-TAIL_CHARS:]
                result = {"ok": False, "error": ("validator timed out" if run.get("timed_out") else
                                                 f"validator wrote no result (exit {run.get('code')})") + f": {tail}",
                          "families": {}}
            result["case"] = item.get("case", Path(item["instance"]).stem)
            outputs.append(result)
    return outputs


def evaluate_strengthening(job: dict, code: str) -> tuple[dict, dict, dict]:
    try:
        safety.check(code, entry="separate", arity=3)
    except safety.Unsafe as error:
        return _failed(job, f"Rejected before running: {error}", "safety")
    source = engine.compose(job["fixed_solver"], code)
    outputs = validate_module(job, source, certify=bool(job.get("validate_certify")))
    allowed = set(job.get("families") or [])
    problems, notes = [], []
    gains, per_round, sep_seconds = [], [], 0.0
    for result in outputs:
        case = result.get("case")
        if result.get("error"):
            notes.append(f"{case}: validator: {str(result['error'])[:400]}")
        for err in result.get("separate_errors") or []:
            notes.append(f"{case}: separate() raised: {str(err)[:400]}")
        for family, info in (result.get("families") or {}).items():
            if allowed and family not in allowed:
                problems.append(f"{case}: cuts of an undeclared family {family!r}; allowed families: {sorted(allowed)}")
            if info.get("status") == "refuted":
                problems.append(f"{case}: family {family!r} cuts off a known feasible solution. Witness: "
                                + json.dumps(info.get("witness"))[:1500])
            if info.get("unmapped"):
                notes.append(f"{case}: {info['unmapped']} cut(s) of {family!r} use names that are not model variables")
            if info.get("malformed"):
                notes.append(f"{case}: {info['malformed']} malformed cut(s) of {family!r}")
        if isinstance(result.get("bound_gain"), (int, float)):
            gains.append(float(result["bound_gain"]))
        rounds = result.get("rounds") or []
        if rounds:
            per_round.append(sum(r.get("violated", 0) for r in rounds) / len(rounds))
        sep_seconds += float(result.get("separation_seconds") or 0.0)
    proxy = {"bound_gain": round(sum(gains) / len(gains), 6) if gains else 0.0,
             "cuts_per_round": round(sum(per_round) / len(per_round), 3) if per_round else 0.0,
             "separation_seconds": round(sep_seconds, 3)}
    validation = [{k: v for k, v in r.items() if k != "cuts"} for r in outputs]
    if problems:
        metrics = {"combined_score": 0.0, "violated_known": 1.0, **proxy}
        artifacts = {"validity": "\n".join(problems)[:ARTIFACT_CHARS]}
        if notes:
            artifacts["validator_notes"] = "\n".join(notes)[:ARTIFACT_CHARS]
        return metrics, artifacts, {"validation": validation}
    report, total = run_cases(job, source)
    metrics, artifacts, extra = report_metrics(job, report, total)
    metrics.update(proxy, violated_known=0.0)
    if notes:
        artifacts["validator_notes"] = "\n".join(notes)[:ARTIFACT_CHARS]
    extra["validation"] = validation
    return metrics, artifacts, extra
