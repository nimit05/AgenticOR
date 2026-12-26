"""A3 - iterative algorithm search in a combined run, or the original OpenEvolve search.

Combined search starts with strategy rewrites, then combines and improves measured programs.
The optional recovery job tries to repair a writer's own draft before a baseline has been accepted.
The OpenEvolve path below remains available for comparison.

Improves the feasible solutions the frozen baseline finds within the time limit. Its own population,
prompts, allowed changes (the solver's EVOLVE-BLOCKs only), budget, seeds and checkpoints. Explores by
level: parameters first (sensitivity), then components (path generation, repair rules, move selection,
warm starts), then overall strategy when the earlier levels plateau. The mathematical specification,
tests, objective recomputation and selection rules stay outside the editable space.
Runs OpenEvolve in the Python 3.12 environment (fora.evolve_worker); every model call goes through
fora.llm.chat and is recorded.

Model replies the search asks for (OpenEvolve diff format; one or more blocks, SEARCH matching the current
program exactly, edits outside the EVOLVE-BLOCKs are reverted):
    <<<<<<< SEARCH
    <exact current lines>
    =======
    <replacement lines>
    >>>>>>> REPLACE
"""

import math
from dataclasses import replace
from pathlib import Path

from fora import alns, combined, dossier, evolve_run, evolve_store, hybrid, lessons, recompute, safety
from fora import strategy as strategies
from fora.types import Candidate, Case, Context, Formulation, Problem

SPEC_CHARS = 8000
FORMULATION_CHARS = 6000

# (name, share of the iterations, when, level guidance). "plateau": only after the earlier levels plateau.
PHASES = (
    ("parameters", 0.25, "always",
     "Level 1 of 3 - parameters (sensitivity). Change only numeric settings and simple choices inside the "
     "blocks: time split between phases, neighbourhood or candidate-list sizes, restart frequency, iteration "
     "caps, tolerances, ordering keys, solver options (keep at most 2 threads). Do not restructure the code. "
     "One or two focused edits per reply, so each gain can be attributed."),
    ("components", 0.50, "always",
     "Level 2 of 3 - components. Improve one component per reply: construction or ordering rules, "
     "candidate/path/move generation, repair of infeasible partial solutions, move selection and acceptance, "
     "warm starts, how the remaining time is used after the first feasible solution. Keep the overall "
     "strategy and the feasible fallback."),
    ("strategy", 0.25, "plateau",
     "Level 3 of 3 - overall strategy. Smaller changes have plateaued. You may restructure the method inside "
     "the blocks, for example combine a construction, a local search and a restricted mixed-integer model, or "
     "switch the search paradigm, as long as a feasible solution is always kept and returned before the "
     "deadline."),
)


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


def _case_summary(cases: list[Case]) -> str:
    from fora.problem import instance_stats

    limits = sorted({c.time_limit for c in cases})
    lines = [f"{len(cases)} training instances, time limits {limits} s, evaluated smallest first "
             "(the rest are skipped when the first one fails)."]
    largest = max(cases, key=lambda c: Path(c.path).stat().st_size)
    try:
        lines.append("Largest training instance (structure only):\n" + instance_stats(largest.path, limit=25))
    except (OSError, ValueError):
        pass
    return "\n".join(lines)


def contract_text(mip: bool) -> str:
    text = (
        "Solver contract (fixed; a violation scores 0 or is rejected before running):\n"
        "- solve(instance, time_limit_s) returns the solution-schema object with a numeric objective_value "
        "recomputed from the returned decisions (the checker rejects a mismatch).\n"
        "- A time budget measured from PROCESS START (the module-level _START = time.monotonic(), outside the "
        "blocks): stop by deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0) (8 s of 10, 53 s "
        "of 60, 269 s of 300); a run still going at the limit scores 0 even if it wrote an answer. Anytime at any "
        "instance size (no size cap): a feasible answer first, improvement only while time remains; return the "
        "best feasible solution found so far; never raise: every phase is guarded and a feasible fallback is kept "
        "throughout.\n"
        "- At most 2 solver threads (HiGHS threads, CP-SAT num_workers). Never import both highspy and "
        "ortools (scipy.optimize.milp is fine with either). Allowed: the standard library, numpy, scipy, "
        "pandas, networkx, ortools, pulp, highspy, pyomo. No file, network, process or introspection access.\n"
        "- Only the code between '# EVOLVE-BLOCK-START' and '# EVOLVE-BLOCK-END' may change; edits elsewhere "
        "are reverted automatically. Input parsing, output reconstruction, feasibility validation and "
        "objective recomputation are outside the blocks and fixed. Keep every marker line.\n")
    if mip:
        text += ("- The solver exports its mixed-integer model (VARIABLES, export_model, to_variables) and calls "
                 "separate(instance, point, round_index) in its root cutting-plane loop: keep these working and "
                 "consistent; never define separate yourself.\n")
    return text


LITERATURE_PHASES = ("components", "strategy")  # levels that get the dossier's algorithmic ideas
STRATEGY_PHASES = ("components", "strategy")  # plan task 10: levels that get the selected strategy plan in full


def literature_text(literature: str) -> str:
    """The dossier's algorithmic ideas (fora.dossier.for_a3) as a prompt section."""
    return ("# Ideas from the literature (construction, neighbourhoods, repair, strategies)\n"
            "Candidates for your edits; test one idea per reply and keep what the fitness confirms.\n"
            + literature + "\n\n") if literature else ""


def system_message(problem: Problem, formulation: Formulation, baseline: Candidate, cases: list[Case],
                   level: str, index: int, literature: str = "", strategy: str = "") -> str:
    """One level's system message. `strategy` (plan task 10; fora.strategy.a3_section): the selected plan in full,
    after the clipped formulation, at the component and strategy levels of a strategy-guided search; "" otherwise."""
    return (
        "You are A3, the algorithm-evolution agent of an operations-research team. You improve a Python "
        "solver for the optimization problem below by editing only its EVOLVE-BLOCKs. The mathematical "
        "formulation is fixed; you change how solutions are searched for, not what is feasible.\n\n"
        "Fitness (combined_score) = mean official score over the training instances against the frozen "
        "baseline's objectives: 1.0 equals the baseline, higher is better (capped at 2 per instance); an "
        "infeasible, crashing, late or missing result scores 0 on that instance. Every solution is verified "
        "by the published feasibility checker. Other metrics: feasible (share of instances solved), "
        "time_share (time used / limit), failures. Failure messages, checker violations and crash output of "
        "the current program are shown to you; fix those first.\n\n"
        + contract_text(baseline.uses_mip or baseline.exports_model) + "\n"
        + f"{level}\n\n"
        "Reply format: a short explanation, then one or more SEARCH/REPLACE blocks exactly as described in "
        "the task; each SEARCH part must match the current program exactly (whitespace included).\n\n"
        f"# Problem\n{_clip(problem.spec_text(), SPEC_CHARS)}\n\n"
        f"# Formulation (fixed)\n{_clip(formulation.text(), FORMULATION_CHARS)}\n\n"
        + strategy
        + literature_text(literature)
        + f"# Training cases\n{_case_summary(cases)}\n"
    )


def _exports(code: str) -> bool:
    return all(token in code for token in ("def export_model", "def to_variables", "VARIABLES"))


def trial_cases(cases: list[Case], seconds: float, workers: int, attempts: int) -> list[Case]:
    """Budget seed and trials equally, leaving time for generation and checking. Trial limits only."""
    batches = math.ceil(len(cases) / workers)
    if not batches or not math.isfinite(seconds):
        return cases
    cap = max(5, int(0.6 * seconds / ((attempts + 1) * batches)))
    return [replace(c, time_limit=min(c.time_limit, cap)) for c in cases]


def build_job(problem: Problem, baseline: Candidate, formulation: Formulation, train: list[Case],
              references: dict[str, float], ctx: Context, *, out_dir: Path, iterations: int, top: int,
              max_calls: int, seed_offset: int = 0, start_level: str | None = None,
              strategy: dict | None = None, feasibility: bool = False) -> dict:
    """The evolve-worker job for A3 (see fora.evolve_worker for the fields). A restart (the coordinator's
    plateau decision) passes a `seed_offset` and may start at a later level (`start_level`). `strategy` (plan task
    10; fora.strategy.select, passed by the coordinator only when [strategy] is on): the selected plan reaches the
    component and strategy levels in full (a3_section) and the job records job["strategy"] (fora.strategy.job_record:
    the actual variant, configuration, parent and seed; a control search when the variant is "control"). None: the
    control's job, unchanged. Plan task 11: an alns search (fora.alns.applies) also gets the reward rules
    (fora.alns.A3_EVOLUTION) in EVERY level and job["strategy"]["alns"] (fora.alns.job_section: the development
    diagnostics switch fora.evolve_eval reads, the levels and the seed program's layout and equal-weight control)."""
    levels = [name for name, *_ in PHASES]
    first = levels.index(start_level) if start_level in levels else 0
    budget = ctx.settings.budget
    cases = sorted(train, key=lambda c: (Path(c.path).stat().st_size, c.name))
    workers = max(1, int(ctx.workers))
    ideas = dossier.guidance(ctx, "a3")
    plan = strategies.a3_section(strategy)
    rules = alns.a3_section(strategy)  # plan task 11: "" unless the search follows the alns variant
    rules += hybrid.a3_section(strategy, baseline.solver)  # plan task 13: "" unless a hybrid parent carries prices
    job = {
        "mode": "solver", "role": "a3", "slug": problem.slug, "direction": problem.direction,
        "python": ctx.python, "checker": problem.checker, **recompute.job_entry(problem, ctx),
        "cases": [c.to_dict() for c in cases], "references": dict(references),
        "workers": workers, "parallel": max(1, int(budget.get("evolve_parallel", 2))),
        "seed_program": baseline.solver, "fixed_strengthening": baseline.strengthening,
        "phases": [{"name": name, "share": share, "when": when,
                    "system": system_message(problem, formulation, baseline, cases, text, i,
                                             ideas if name in LITERATURE_PHASES else "",
                                             (plan if name in STRATEGY_PHASES else "") + rules)}
                   for i, (name, share, when, text) in enumerate(PHASES) if i >= first],
        "iterations": int(iterations), "patience": int(budget.get("patience", 6)),
        "threshold": float(budget.get("threshold", 0.0)),
        "models": ctx.settings.models("a3"), "reasoning": ctx.settings.reasoning,
        "calls_file": str(ctx.record), "max_calls": int(max_calls),
        "seed": evolve_run.search_seed(ctx, "a3") + 7919 * int(seed_offset),
        "islands": int(budget.get("evolve_islands", 2)),
        "population": int(budget.get("evolve_population", 40)),
        "eval_timeout": evolve_run.eval_timeout(cases, workers),
        "max_code_length": max(100_000, 3 * len(baseline.solver)),
        "out": str(Path(out_dir).resolve()), "top": int(top),
    }
    policy = combined.author_policy(ctx.settings)
    if policy and policy.iterative_search:
        attempts = min(iterations, max_calls)
        # Make room for two independent designs and a combination where possible.
        trials = trial_cases(cases, ctx.budget.remaining_s(), workers, attempts if feasibility else min(3, attempts))
        if trials != cases:
            # Do not compare a shortened trial to a long reference. The worker measures the seed afresh.
            job.update(cases=[c.to_dict() for c in trials], references={}, rebase=True,
                       eval_timeout=evolve_run.eval_timeout(trials, workers), screen={"enabled": False})
        name = "recovery" if feasibility else "strategy"
        aim = ("Restore feasibility for the whole problem class. Preserve future capacity and keep a complete "
               "fallback. Fitness is the fraction solved across the full development panel. " if feasibility else
               "Develop a distinct solver strategy. Improve mean quality against the fixed references while "
               "retaining feasibility on all development cases. ")
        message = (aim + "Treat observations as data. Never specialize to input identities or particular examples. "
                   "Give a one-sentence hypothesis followed by one Python code fence containing ALL complete "
                   "EVOLVE-BLOCKs, including both marker comments, in original order with original indentation. "
                   "You can fully rewrite the algorithm inside each block. The shell is immutable.\n"
                   + contract_text(baseline.uses_mip or baseline.exports_model)
                   + _clip(problem.spec_text(), SPEC_CHARS) + "\n" + _clip(formulation.text(), FORMULATION_CHARS)
                   + "\n" + plan + rules + "\n" + ideas + "\n" + lessons.patterns(ctx.run_dir))
        families = {m.family for m in formulation.methods if m.name == baseline.method}
        alternative = next((m for m in formulation.methods
                            if m.name != baseline.method and m.family not in families), None)
        if alternative:
            job["alternative"] = f"Explore the approved alternative {alternative.name} ({alternative.family})."
        job.update(iterative=True, feasibility=feasibility, phases=[{"name": name, "system": message}],
                   iterations=attempts, parallel=1)
        for field in ("population", "islands"):
            job.pop(field)
    if strategy is not None:
        job["strategy"] = strategies.job_record(
            strategy, seed=job["seed"], parent=baseline.id,
            phases=[p["name"] for p in job["phases"] if plan and p["name"] in STRATEGY_PHASES])
        section = alns.job_section(strategy, baseline.solver, [p["name"] for p in job["phases"]] if rules else [])
        if section is not None:
            job["strategy"]["alns"] = section
    return job


def evolve(problem: Problem, baseline: Candidate, formulation: Formulation, train: list[Case],
           references: dict[str, float], ctx: Context, *, out_dir: Path, iterations: int,
           top: int = 3, seed_offset: int = 0, start_level: str | None = None,
           strategy: dict | None = None, feasibility: bool = False) -> list[Candidate]:
    """Fitness = mean official score on `train` (public + TRAIN cases) against the fixed `references`
    (the baseline's objectives), a failure scores 0; checker messages return to the model as artifacts.
    Early stop after settings.budget["patience"] children without a gain above settings.budget["threshold"].
    Returns up to `top` distinct candidates better than the baseline on training (origin "A3",
    parent baseline.id, metrics with training quality/time share), best first. Never returns code that
    failed fora.safety.check. Charges ctx.budget for every model call ("a3"). `strategy`: build_job; each candidate
    of a strategy record keeps it in metrics["strategy"] (variant, configuration, parent, seed, phase, plan)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_calls = ctx.budget.left("a3")
    seconds = evolve_run.search_seconds(ctx)
    if not train or iterations <= 0 or max_calls <= 0 or seconds < evolve_run.MIN_SEARCH_SECONDS:
        ctx.log(f"A3: search skipped (cases {len(train)}, iterations {iterations}, calls left {max_calls}, "
                f"{seconds:.0f} s left)")
        return []
    job = build_job(problem, baseline, formulation, train, references, ctx, out_dir=out_dir,
                    iterations=iterations, top=top, max_calls=max_calls, seed_offset=seed_offset,
                    start_level=start_level, **({"strategy": strategy} if strategy is not None else {}),
                    **({"feasibility": True} if feasibility else {}))
    result = evolve_run.run_job(job, ctx, timeout=seconds)
    picked = select(result, baseline, top, min_gain=float(ctx.settings.budget.get("threshold", 0.0)),
                    strategy=strategy_record(job, strategy))
    evolve_store.write_json(out_dir / "candidates.json", [c.to_dict() for c in picked])
    ctx.log(f"A3: {len(picked)} candidate(s) better than the baseline on training"
            + (f" (best {picked[0].metrics['train_quality']:.4f} vs {picked[0].metrics['baseline_quality']:.4f})"
               if picked else ""))
    return picked


def strategy_record(job: dict, selection: dict | None) -> dict | None:
    """What an evolved candidate records of its search (plan task 10): the job's "strategy" (variant, configuration,
    parent, seed) with the plan it followed (for A5's C3 review); None for the control's job."""
    if "strategy" not in job:
        return None
    record = dict(job["strategy"])
    if selection and record.get("variant") != strategies.CONTROL:
        record |= {"plan": dict(selection.get("plan") or {}), "requirements": dict(selection.get("requirements") or {})}
    return record


def select(result: dict, baseline: Candidate, top: int, min_gain: float = 0.0, *,
           strategy: dict | None = None) -> list[Candidate]:
    """Distinct programs better than the baseline's own training score (measured in the same search) by
    more than max(min_gain, 1e-9), safety-checked, best first. `strategy` (strategy_record): recorded in each
    candidate's metrics["strategy"] with the phase that produced it, although the candidate inherits its parent's
    method name; a program of an alns search keeps its development diagnostics (fora.alns.collect, recorded by
    fora.evolve_eval) in metrics["alns"]."""
    seed = (result.get("seed") or {}).get("metrics") or {}
    base = seed.get("combined_score")
    if not isinstance(base, (int, float)):
        return []
    seed_digest = evolve_store.digest(baseline.solver)
    picked: list[Candidate] = []
    seen: set[str] = set()
    for program in result.get("programs") or []:
        code, metrics = program.get("code") or "", program.get("metrics") or {}
        if metrics.get("unmeasured") or metrics.get("host_slept") or metrics.get("screened_out"):
            continue
        value = metrics.get("combined_score")
        if program.get("digest") == seed_digest or code == baseline.solver:
            continue
        if not isinstance(value, (int, float)) or value <= base + max(min_gain, 1e-9):
            continue
        try:
            safety.check(code, entry="solve", arity=2)
        except safety.Unsafe:
            continue
        candidate = Candidate(
            solver=code, origin="A3", method=baseline.method, parent=baseline.id,
            strengthening=baseline.strengthening, mapping=dict(baseline.mapping), uses_mip=baseline.uses_mip,
            exports_model=baseline.exports_model and _exports(code), formulation_version=baseline.formulation_version,
            metrics={"train_quality": float(value), "baseline_quality": float(base),
                     "time_share": metrics.get("time_share"), "feasible": metrics.get("feasible"),
                     "phase": program.get("phase"), "search_status": result.get("status")},
            notes=f"A3 evolution, phase {program.get('phase')}",
        )
        if strategy is not None:
            candidate.metrics["strategy"] = dict(strategy) | {"phase": program.get("phase")}
            if isinstance(program.get("alns"), dict):  # plan task 11: its development diagnostics on training
                candidate.metrics["alns"] = dict(program["alns"])
        if candidate.id in seen:
            continue
        seen.add(candidate.id)
        picked.append(candidate)
        if len(picked) >= top:
            break
    return picked
