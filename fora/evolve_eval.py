"""The OpenEvolve evaluator of the evolve worker (Python 3.12). Owner: SEARCH agent.

OpenEvolve loads a two-line shim (`from fora.evolve_eval import evaluate`) written into the job folder and
calls evaluate(program_path, job_path=..., phase=...) through its evaluator_args. Every distinct program
is evaluated once (cached by code digest in <out>/evals/) so phases seeded with an earlier best do not
re-run it, and the ranking survives a killed worker.

mode "solver" (A3): the program is a solver body. Fitness = engine.evaluate(compose(body)) on the job's
    training cases, mean official score against the fixed references, failures 0 (Report.quality).
mode "strengthening" (A4): the program is a separate() module; the job's baseline solver is fixed.
    First the fixed cut validator runs on the validation instances against known feasible solutions:
    a violated known solution gives fitness 0 and the witness as an artifact. A run that checked nothing
    because separate() raised or the validator failed first (fora.types.cut_run_inconclusive; plan task 12)
    is inconclusive: fitness 0 with the reason as an artifact. Otherwise fitness is the quality of
    compose(solver, module) on the training cases, with the validator's proxy measures.
Artifacts (checker violations, crash tails, witnesses) go back to the model in the next prompt.

Progressive evaluation (job "screen", from fora.selection.Policy.screen_config; on by default): before the
full run, a child runs on the job's first `cases` cases (smallest first) with reduced limits (`share` of the
limit, at least `min_s`). Its paired score there is compared with the job seed's screen run (each case's
reference is the seed's screen objective, so the seed scores 1): a child that fails a screen case the seed
solved, or scores below 1 - `tolerance`, is screened out without the full run. Its combined_score is half its
paired screen score (below every program that reached the full run without failing), with the reason as an
artifact. The seed's screen run is kept in <out>/evals/_screen_seed.json (rerun on demand if missing).

ALNS development diagnostics (plan task 11): a job whose "strategy" carries an "alns" section with diagnostics on
(fora.alns.wanted: an alns A3 search, [strategy] alns on) runs its full evaluations with fora.alns.develop(source): the
composed program plus a tail that prints the solver's ALNS_STATS after the answer is written. fora.alns.collect turns
the rows into per-case and summary diagnostics (time to the first feasible answer apart from the improvement after it,
moves by operator), kept in the evaluation record ("alns", then in result.json's program and the candidate's
metrics["alns"]) and shown to the model as the "alns" artifact. The fitness is unchanged; screens run the plain
program. A child that breaks the layout its seed kept (fora.alns.rejected) is refused before running (fitness 0, the
"alns_layout" artifact), like unsafe code. Every other job runs exactly engine.compose(...), as before.

Host sleep: rows the engine marks HOST_SLEPT are left out of every fitness denominator; an evaluation with such
rows is recorded (so it ranks) but not reused from the cache (it is measured again when met again). A row the
published checker could not judge (CHECKER_ERROR) is not a measurement for release decisions (it holds there, never
suspends: fora.types.RunResult.measured), but in the SEARCH it still scores 0: a program whose output the checker
cannot judge in time must never rank above one it can (no fitness gain from making the checker time out).

No published checker: the job names A5's kits (fora.recompute.job_entry) and every fitness uses the objective their
verifiers recompute; a false claim is a failure and an answer they cannot settle scores 0, like a checker error.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import time
from pathlib import Path

from fora import alns, engine, evolve_store, recompute, safety
from fora.types import CHECKER_ERROR, HOST_SLEPT, INFEASIBLE, Case, Report, cut_run_inconclusive, score

SCREEN = {"enabled": True, "cases": 3, "share": 0.25, "min_s": 5, "tolerance": 0.02}
SCREEN_SEED = "_screen_seed.json"

ARTIFACT_CHARS = 3000
TAIL_CHARS = 1500


def evaluate(program_path: str, job_path: str | None = None, phase: str | None = None):
    from openevolve.evaluation_result import EvaluationResult

    job = evolve_store.load_job(job_path)
    out = Path(job["out"])
    code = Path(program_path).read_text()
    cached = evolve_store.cached_eval(out, code)
    if cached and not (cached.get("metrics") or {}).get("host_slept"):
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


def _slept(r) -> bool:
    """Left out of the search's fitness: only a run the host slept through. A checker error scores 0 here."""
    return r.status == HOST_SLEPT


def _failed(job: dict, message: str, key: str) -> tuple[dict, dict, dict]:
    metrics = {"combined_score": 0.0, "feasible": 0.0, "time_share": 1.0, "failures": float(len(job["cases"]))}
    return metrics, {key: message[:ARTIFACT_CHARS]}, {}


def run_cases(job: dict, source: str) -> tuple[Report, int]:
    """Run the composed program on the job's cases; stop after the first (smallest) case if it fails.
    Returns the report and the number of cases (the denominator: unrun cases count as failures)."""
    cases = _cases(job)
    common = dict(slug=job["slug"], python=job["python"], checker=recompute.of_job(job))
    early = job.get("early") or {}
    refs = job.get("references") or {}
    head = cases[:int(early.get("cases", 0))]
    if head and len(head) < len(cases) and all(c.name in refs for c in head):
        # A standalone A3 session: an attempt that fails or clearly loses on its first cases is not run on the rest.
        first = engine.evaluate(source, head, workers=int(job.get("workers", 2)), **common)
        if all(r.measured for r in first.results) and (
                not all(r.ok for r in first.results)
                or first.quality(job["direction"], refs) < 1.0 - float(early.get("drop", 0.0))):
            return first, len(cases)
        rest = engine.evaluate(source, cases[len(head):], workers=int(job.get("workers", 2)), **common)
        return Report(first.results + rest.results), len(cases)
    if job.get("feasibility") or job.get("rebase"):
        return engine.evaluate(source, cases, workers=int(job.get("workers", 2)), **common), len(cases)
    first = engine.evaluate(source, cases[:1], workers=1, **common)
    if len(cases) > 1 and all(r.ok or _slept(r) for r in first.results):
        rest = engine.evaluate(source, cases[1:], workers=int(job.get("workers", 2)), **common)
        return Report(first.results + rest.results), len(cases)
    return first, len(cases)


def report_metrics(job: dict, report: Report, total: int) -> tuple[dict, dict, dict]:
    unavailable = job.get("iterative") and (any(not r.measured for r in report.results)
                                             or (job.get("feasibility") and len(report.results) != total))
    # a checker error is a failure IN THE SEARCH (score 0, full time share): Report leaves it out as unmeasured
    report = Report([dataclasses.replace(r, status=INFEASIBLE) if r.status == CHECKER_ERROR else r
                     for r in report.results])
    refs = job.get("references") or {}
    direction = job["direction"]
    slept = sum(1 for r in report.results if _slept(r))
    total = max(1, total - slept)  # a run the host slept through is not a measurement
    run = len(report.results) - slept
    quality = report.quality(direction, refs) * run / total if run else 0.0
    if job.get("feasibility"):
        quality = report.feasible / total
    time_share = (report.time_share() * run + (total - run)) / total if run else 1.0
    failures = total - report.feasible
    metrics = {"combined_score": round(quality, 6), "feasible": round(report.feasible / total, 4),
               "time_share": round(time_share, 4), "failures": float(failures)}
    if slept:
        metrics["host_slept"] = float(slept)
    if unavailable:
        metrics["unmeasured"] = 1.0
    if job.get("iterative") and (unavailable or (failures and not job.get("feasibility"))):
        # Incomplete trials cannot dominate the search archive with a gain on a subset.
        metrics["combined_score"] = 0.0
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
    if slept:
        lines.append(f"{slept} case(s) not measured: the host slept through the run")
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
    broken = alns.rejected(job, code)  # plan task 11: an alns child keeps its parent's layout
    if broken:
        return _failed(job, broken, "alns_layout")
    source = engine.compose(code, job.get("fixed_strengthening"))
    screened = screen(job, code, source)
    if screened is not None and not screened["passed"]:
        return screened_out(job, screened)
    diagnosed = alns.wanted(job)  # plan task 11: an alns search runs the development program (fora.alns.develop)
    report, total = run_cases(job, alns.develop(source) if diagnosed else source)
    metrics, artifacts, extra = report_metrics(job, report, total)
    if job.get("early") and len(report.results) < total:
        metrics.update(screened_out=1.0, early_quality=round(report.quality(job["direction"], job["references"]), 6))
    if screened is not None:
        extra["screen"] = {k: v for k, v in screened.items() if k not in ("rows", "crash_tail")}
    if diagnosed:
        found = alns.collect(report.results, job["direction"])
        if found:
            extra["alns"] = found
            artifacts["alns"] = alns.artifact(found, ARTIFACT_CHARS)
    return metrics, artifacts, extra


# --------------------------------------------------------------------------------------- screening


def _compose(job: dict, code: str) -> str:
    """The program a search evaluates for `code` (a solver body for A3, a separate() module for A4)."""
    if job["mode"] == "solver":
        return engine.compose(code, job.get("fixed_strengthening"))
    return engine.compose(job["fixed_solver"], code)


def screen_cases(job: dict) -> list[Case]:
    """The first (smallest) cases at reduced limits; [] when the screen would not save time."""
    cfg = SCREEN | dict(job.get("screen") or {})
    cases = _cases(job)
    if job.get("feasibility") or not cfg.get("enabled") or len(cases) < 2 or int(cfg["cases"]) <= 0:
        return []
    chosen = cases[:max(1, min(int(cfg["cases"]), len(cases) - 1))]
    if job.get("compact") and len(chosen) >= 2:
        chosen = [cases[round(i * (len(cases) - 1) / (len(chosen) - 1))] for i in range(len(chosen))]
    reduced = [Case(c.name, c.path, int(min(c.time_limit, max(int(cfg["min_s"]), round(c.time_limit * float(cfg["share"]))))),
                    c.kind, c.reference, c.expected) for c in chosen]
    if sum(c.time_limit for c in reduced) >= 0.6 * sum(c.time_limit for c in cases):
        return []
    return reduced


def _screen_run(job: dict, source: str, cases: list[Case]) -> Report:
    common = dict(slug=job["slug"], python=job["python"], checker=recompute.of_job(job))
    return engine.evaluate(source, cases, workers=int(job.get("workers", 2)), **common)


def _seed_screen(job: dict, cases: list[Case]) -> dict:
    """The job seed's screen objectives and statuses (computed once per job, under a lock)."""
    out = Path(job["out"])
    path = evolve_store.evals_dir(out) / SCREEN_SEED
    with evolve_store._locked(path.with_suffix(".lock")):
        record = evolve_store.read_json(path)
        if isinstance(record, dict) and record.get("digest") == evolve_store.digest(job["seed_program"]):
            return record
        report = _screen_run(job, _compose(job, job["seed_program"]), cases)
        record = {"digest": evolve_store.digest(job["seed_program"]),
                  "rows": [{"case": r.case, "status": r.status, "objective": r.objective, "measured": r.measured}
                           for r in report.results]}
        evolve_store.write_json(path, record)
        return record


def screen(job: dict, code: str, source: str) -> dict | None:
    """Stage 1 of a child's evaluation (None: no screen for this program or job)."""
    cases = screen_cases(job)
    if not cases or evolve_store.digest(code) == evolve_store.digest(job["seed_program"]):
        return None
    cfg = SCREEN | dict(job.get("screen") or {})
    seed = {row["case"]: row for row in _seed_screen(job, cases)["rows"]}
    report = _screen_run(job, source, cases)
    direction = job["direction"]
    scores, lost, lines = [], [], []
    for r in report.results:
        mine = seed.get(r.case) or {}
        if _slept(r) or not mine.get("measured", True):
            lines.append(f"{r.case}: not measured (host slept)")
            continue
        ref = mine.get("objective") if mine.get("status") == "ok" else None
        if not r.ok:
            if mine.get("status") == "ok":
                lost.append(r.case)
            scores.append(0.0 if mine.get("status") == "ok" else None)
            lines.append(f"{r.case} (limit {r.limit} s): {r.status}: {r.message[:200]}")
            continue
        value = 1.0 if ref is None else score(r.objective, ref, direction)
        scores.append(value)
        lines.append(f"{r.case} (limit {r.limit} s): objective {r.objective:.10g}"
                     + (f" vs seed {ref:.10g} -> {value:.4f}" if ref is not None else ""))
    counted = [v for v in scores if v is not None]
    mean = sum(counted) / len(counted) if counted else 1.0
    passed = not lost and mean >= 1.0 - float(cfg["tolerance"])
    why = ("screen passed" if passed else
           f"screened out at reduced limits: fails {lost} which the seed solves" if lost else
           f"screened out at reduced limits: paired score {mean:.4f} < {1.0 - float(cfg['tolerance']):.4f} "
           "(the seed scores 1)")
    crashed = next((r for r in report.results if r.measured and not r.ok and r.log.strip()), None)
    return {"passed": passed, "mean": round(mean, 6), "lost": lost, "why": why, "lines": lines,
            "crash_tail": f"{crashed.case} output tail:\n" + crashed.log[-TAIL_CHARS:] if crashed else None,
            "rows": [{k: v for k, v in r.to_dict().items() if k != "log"} for r in report.results]}


def screened_out(job: dict, screened: dict) -> tuple[dict, dict, dict]:
    total = len(job["cases"])
    metrics = {"combined_score": round(0.5 * min(1.0, screened["mean"]), 6), "feasible": 0.0, "time_share": 1.0,
               "failures": float(total), "screened_out": 1.0}
    artifacts = {"screen": (screened["why"] + " - the full evaluation was not run.\n"
                            + "\n".join(screened["lines"]))[:ARTIFACT_CHARS]}
    if screened.get("crash_tail"):
        artifacts["crash_tail"] = screened["crash_tail"]
    return metrics, artifacts, {"stage": "screen", "report": screened["rows"], "screen": {
        k: v for k, v in screened.items() if k not in ("rows", "crash_tail")}}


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
    blind = []  # plan task 12: a run that checked nothing (separate() raised, or the validator failed, first)
    for result in outputs:
        case = result.get("case")
        why = cut_run_inconclusive(result)
        if why:
            blind.append(f"{case}: inconclusive: {why}: the cuts' validity is unknown")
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
    if blind and not problems:  # never scored: validity unknown (a refutation found elsewhere still wins below)
        metrics = {"combined_score": 0.0, "inconclusive": 1.0, "violated_known": 0.0, **proxy}
        artifacts = {"validity": "\n".join(blind)[:ARTIFACT_CHARS]}
        if notes:
            artifacts["validator_notes"] = "\n".join(notes)[:ARTIFACT_CHARS]
        return metrics, artifacts, {"validation": validation}
    if problems:
        metrics = {"combined_score": 0.0, "violated_known": 1.0, **proxy}
        artifacts = {"validity": "\n".join(problems)[:ARTIFACT_CHARS]}
        if notes:
            artifacts["validator_notes"] = "\n".join(notes)[:ARTIFACT_CHARS]
        return metrics, artifacts, {"validation": validation}
    screened = screen(job, code, source)
    if screened is not None and not screened["passed"]:
        metrics, artifacts, extra = screened_out(job, screened)
        metrics.update(proxy, violated_known=0.0)
        extra["validation"] = validation
        return metrics, artifacts, extra
    report, total = run_cases(job, source)
    metrics, artifacts, extra = report_metrics(job, report, total)
    metrics.update(proxy, violated_known=0.0)
    if screened is not None:
        extra["screen"] = {k: v for k, v in screened.items() if k not in ("rows", "crash_tail")}
    if notes:
        artifacts["validator_notes"] = "\n".join(notes)[:ARTIFACT_CHARS]
    extra["validation"] = validation
    return metrics, artifacts, extra
