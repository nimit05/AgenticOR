"""A4 - OR researcher: a separate OpenEvolve search for cuts, separation strategies and other
mathematical improvements (architecture section 6). Owner: SEARCH agent.

Starts from established valid inequality families (Formulation.cut_families) and evolves how to find
violated members: which constraints to inspect, how to form candidate sets, which violated cuts to add,
when to stop separating. Validity is kept separate from performance: a FIXED validator (cut_validator.py)
checks every cut against known feasible solutions and, on small instances, certifies
v* = max_{x in X} (a.x - b) <= 0 with an exact MIP over the solver's exported model; a positive violation
is a witness that refutes the family on that instance. A family enters the verified solver only if it was
never refuted AND A5 accepted its general proof (C4, the proof's assumptions checked against this problem): the
validator's checks on a few small instances, and even a certificate of every cut generated on one of them, cover
those cuts only, never the cuts the family will generate on other instances (issue 15). A module is rejected outright
when the validator sees a family it did not declare, refutes one, or could not check every cut generated; an admitted
module is restricted (restrict) so that only its admitted families' cuts reach the model at run time. Otherwise it is a
research hypothesis and stays out. If the baseline has no useful relaxation (not MIP-based / no model
export), A4 is not applicable and the coordinator gives its budget to A3.

Model replies:
- seed_module: a ```json block {"families": [name, ...], "arguments": {name: validity argument}} and one
  ```python block with the complete module (defines only separate(instance, point, round_index) plus
  private helpers, tunable logic inside EVOLVE-BLOCKs).
- research (OpenEvolve): SEARCH/REPLACE diff blocks over the module, as for A3.
"""

import ast
import json
from pathlib import Path

from fora import dossier, engine, evolve_eval, evolve_run, evolve_store, llm, safety
from fora import strategy as strategies
from fora.types import (BudgetExceeded, Candidate, Case, Context, Formulation, Problem, Strengthening,
                        cut_check_gaps, cut_run_inconclusive)

VALIDATOR = Path(__file__).resolve().with_name("cut_validator.py")
SPEC_CHARS = 8000
FORMULATION_CHARS = 6000
SOLVER_CHARS = 30000
VALIDATION_CASES = 2  # smallest instances with known solutions checked by the validator during search


# ------------------------------------------------------------------------------------------- applicability


def _top_level(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, set(), set()
    functions = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    names = set()
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return tree, functions, names


def applicable(baseline: Candidate) -> bool:
    """MIP-based, exports its model (VARIABLES, export_model, to_variables) and calls separate()."""
    if not baseline.uses_mip:
        return False
    tree, functions, names = _top_level(baseline.solver)
    if tree is None or "separate" in functions:
        return False
    calls = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "separate"
                for n in ast.walk(tree))
    return {"export_model", "to_variables"} <= functions and "VARIABLES" in names and calls


def model_interface(solver: str) -> str:
    """The solver's VARIABLES, export_model and to_variables source (what a module needs for names)."""
    tree, _, _ = _top_level(solver)
    if tree is None:
        return ""
    parts = []
    for node in tree.body:
        wanted = (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ("export_model", "to_variables")) or (
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VARIABLES" for t in node.targets))
        if wanted:
            segment = ast.get_source_segment(solver, node)
            if segment:
                parts.append(segment)
    return "\n\n".join(parts)


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


# --------------------------------------------------------------------------------------- known solutions


def _validation_items(cases: list[Case], known: dict[str, list[str]] | None, limit: int = VALIDATION_CASES) -> list[dict]:
    items = []
    for case in sorted(cases, key=lambda c: (Path(c.path).stat().st_size, c.name)):
        paths = [str(Path(p).resolve()) for p in (known or {}).get(case.name, []) if Path(p).is_file()]
        if paths:
            items.append({"case": case.name, "instance": str(Path(case.path).resolve()), "known": paths})
        if len(items) >= limit:
            break
    return items


def _baseline_known(problem: Problem, baseline: Candidate, cases: list[Case], ctx: Context) -> dict[str, list[str]]:
    """Checker-accepted solutions of the baseline on the smallest cases (when no known solutions are given)."""
    small = sorted(cases, key=lambda c: (Path(c.path).stat().st_size, c.name))[:VALIDATION_CASES]
    if not small:
        return {}
    keep = ctx.run_dir / "research" / "seed_known"
    report = engine.evaluate(engine.compose(baseline.solver, baseline.strengthening), small, slug=problem.slug,
                             python=ctx.python, checker=problem.checker, workers=ctx.workers, keep=keep)
    return {r.case: [r.solution] for r in report.results if r.ok and r.solution}


def _exact_items(cases: list[Case], limit: int = VALIDATION_CASES) -> list[dict]:
    """Validation without known solutions: the smallest instances, checked with the exact certificate."""
    small = sorted(cases, key=lambda c: (Path(c.path).stat().st_size, c.name))[:limit]
    return [{"case": c.name, "instance": str(Path(c.path).resolve()), "known": []} for c in small]


def _validate(ctx: Context, source: str, items: list[dict], *, certify: bool = False, seconds: float = 60) -> list[dict]:
    job = {"python": ctx.python, "validator": str(VALIDATOR), "validator_seconds": seconds, "validate": items}
    return evolve_eval.validate_module(job, source, certify=certify)


# -------------------------------------------------------------------------------------------- seed module

SEED_SYSTEM = (
    "You are A4, the operations-research researcher of a solver team. You strengthen a fixed mixed-integer "
    "model with established valid inequalities. You write a cut-separation module for an existing solver; "
    "you never change the solver or the model. Validity comes first: every cut you return must be satisfied "
    "by every integer-feasible solution of the exported model.")


def literature_text(literature: str) -> str:
    """The dossier's inequality families, decompositions, preprocessing and bounds (fora.dossier.for_a4)."""
    return ("# From the literature dossier (families, decompositions, preprocessing, bounds)\n"
            "Validity still has to hold for THIS model: the fixed validator decides, whatever a source says.\n"
            + literature + "\n\n") if literature else ""


def _seed_prompt(problem: Problem, formulation: Formulation, baseline: Candidate, literature: str = "",
                 strategy: str = "") -> str:
    families = "\n".join(f"- {f}" for f in formulation.cut_families) or (
        "- (none listed: use well-established families that apply to the exported model's constraints)")
    return (
        f"{_clip(problem.spec_text(), SPEC_CHARS)}\n\n# Formulation\n{_clip(formulation.text(), FORMULATION_CHARS)}\n\n"
        f"# Known valid-inequality families (from the formulation)\n{families}\n\n"
        + strategy + literature_text(literature) +
        "# The solver (fixed)\nIt exports its model with export_model(instance) and maps solutions with "
        "to_variables(instance, solution). After each LP solve of its root loop it calls "
        "separate(instance, point, round_index) and adds the returned cuts as rows.\n"
        f"```python\n{_clip(baseline.solver, SOLVER_CHARS)}\n```\n\n"
        "# Task\nWrite the module that defines separate(instance, point, round_index) for this model, "
        "implementing the known families above.\n"
        "- A cut is a tuple (coefs, sense, rhs, family): coefs is {variable name: coefficient} using exactly "
        "the variable names of export_model(instance); sense is '<=', '>=' or '=='; family is one of the "
        "family names you declare.\n"
        "- `point` is the current LP solution {name: value}. Return cuts that this point violates; return [] "
        "when there is nothing useful (the loop then stops). round_index counts the calls (0, 1, ...).\n"
        "- Keep separation fast: it runs inside the solver's time limit. Never raise on any input.\n"
        "- Define only separate (one top-level function with exactly 3 parameters) plus private helpers and "
        "constants. Standard library and numpy only. No file, network or process access, no printing.\n"
        "- Put the tunable separation logic (which constraints to inspect, how candidate sets are formed, "
        "which violated cuts to return and how many, when to stop) between '# EVOLVE-BLOCK-START' and "
        "'# EVOLVE-BLOCK-END' lines; a later search evolves only those blocks.\n"
        "- A fixed validator checks every cut against known feasible solutions and, on small instances, "
        "certifies validity with an exact MIP. A cut that removes a feasible solution rejects its family.\n\n"
        "Reply with exactly two blocks:\n"
        "1. ```json\n{\"families\": [\"<name>\", ...], \"arguments\": {\"<name>\": \"<validity argument: which "
        "model constraints the family is derived from and why every cut holds for every integer-feasible "
        "solution>\"}}\n```\n"
        "2. ```python\n<the complete module>\n```\n")


def _module_problems(code: str, families: list[str], arguments: dict) -> list[str]:
    problems = []
    try:
        safety.check(code, entry="separate", arity=3)
    except safety.Unsafe as error:
        problems.append(f"The module was rejected before running: {error}")
    if "EVOLVE-BLOCK-START" not in code or "EVOLVE-BLOCK-END" not in code:
        problems.append("Mark the tunable separation logic with '# EVOLVE-BLOCK-START' / '# EVOLVE-BLOCK-END' lines.")
    if not families:
        problems.append("Declare at least one family in the JSON block.")
    missing = [f for f in families if not str(arguments.get(f, "")).strip()]
    if missing:
        problems.append(f"Give a validity argument for every family; missing: {missing}.")
    return problems


def _validation_problems(outputs: list[dict], families: list[str]) -> tuple[list[str], dict]:
    problems, summary = [], {}
    for result in outputs:
        case = result.get("case")
        if result.get("error"):
            problems.append(f"{case}: the validator failed: {str(result['error'])[:600]}")
        for err in result.get("separate_errors") or []:
            problems.append(f"{case}: separate() raised: {str(err)[-600:]}")
        for err in result.get("known_errors") or []:
            summary.setdefault("_known_errors", []).append(f"{case}: {err}")
        for family, info in (result.get("families") or {}).items():
            row = summary.setdefault(family, {"cuts": 0, "violated_known": 0, "instances": {}})
            row["cuts"] += info.get("cuts", 0)
            row["violated_known"] += info.get("violated_known", 0)
            row["instances"][case] = info.get("status")
            if family not in families:
                problems.append(f"{case}: cuts of an undeclared family {family!r}; declare it or rename it.")
            if info.get("status") == "refuted":
                problems.append(f"{case}: family {family!r} cuts off a known feasible solution. Witness: "
                                + json.dumps(info.get("witness"))[:1500])
            if info.get("unmapped") or info.get("malformed"):
                problems.append(f"{case}: family {family!r} returned {info.get('unmapped', 0)} cut(s) with unknown "
                                f"variable names and {info.get('malformed', 0)} malformed cut(s): {info.get('notes')}")
    return problems, summary


def seed_module(problem: Problem, formulation: Formulation, baseline: Candidate, ctx: Context, *,
                known: dict[str, list[str]] | None = None, cases: list[Case] | None = None,
                attempts: int = 2, strategy: dict | None = None) -> Strengthening | None:
    """The first separate() module implementing the formulation's known families, with a validity
    argument per family; must pass the validator on known solutions. None if no family survives.
    `known`/`cases` give known feasible solutions; without them the baseline's checked solutions on the
    smallest public cases are used. Each attempt is one "a4" model call; failures are fed back. `strategy` (plan task
    10; fora.strategy.select, only when [strategy] is on): the plan's coupling and separable constraints and recovery
    join the prompt as guidance (fora.strategy.a4_section)."""
    if not applicable(baseline):
        return None
    pool = list(cases or problem.public)
    items = _validation_items(pool, known)
    if not items:
        items = _validation_items(list(problem.public), _baseline_known(problem, baseline, list(problem.public), ctx))
    exact = not items  # no known solution at all: certify the cuts exactly on the smallest instances
    if exact:
        items = _exact_items(list(problem.public) or pool)
    seconds = float(ctx.settings.budget.get("validator_seconds", 60))
    messages = [{"role": "system", "content": SEED_SYSTEM},
                {"role": "user", "content": _seed_prompt(problem, formulation, baseline,
                                                         dossier.section(ctx.run_dir, "a4"),
                                                         strategies.a4_section(strategy))}]
    folder = ctx.run_dir / "research" / "seed"
    for attempt in range(max(1, attempts)):
        try:
            reply = ctx.ask("a4", list(messages))
        except (BudgetExceeded, llm.LLMError) as error:
            ctx.log(f"A4: seed module stopped: {error}")
            return None
        messages.append({"role": "assistant", "content": reply})
        try:
            data = llm.extract_json(reply)
            code = llm.extract_code(reply)
        except ValueError as error:
            messages.append({"role": "user", "content": f"Your reply could not be read ({error}). Reply with the "
                                                        "```json block and the ```python block as asked."})
            continue
        families = [str(f) for f in data.get("families") or []]
        arguments = {str(k): str(v) for k, v in (data.get("arguments") or {}).items()}
        problems = _module_problems(code, families, arguments)
        summary: dict = {}
        if not problems:
            outputs = _validate(ctx, engine.compose(baseline.solver, code), items, certify=exact, seconds=seconds)
            problems, summary = _validation_problems(outputs, families)
        evolve_store.write_json(folder / f"attempt{attempt + 1}.json",
                                {"families": families, "arguments": arguments, "code": code,
                                 "problems": problems, "validation": summary, "cases": [i["case"] for i in items]})
        if not problems:
            ctx.log(f"A4: seed module with families {families} passed the validator on {len(items)} instance(s)")
            return Strengthening(code=code, families=families, arguments=arguments,
                                 metrics={"seed_validation": summary, "validated_on": [i["case"] for i in items]})
        messages.append({"role": "user", "content": "The module was rejected:\n- " + "\n- ".join(problems)
                         + "\nFix it (drop a family you cannot make valid) and reply again with both blocks."})
    ctx.log("A4: no seed module passed the validator")
    return None


# ------------------------------------------------------------------------------------------------ research


def research_system(problem: Problem, formulation: Formulation, baseline: Candidate, seed: Strengthening,
                    literature: str = "", strategy: str = "") -> str:
    arguments = "\n".join(f"- {f}: {seed.arguments.get(f, '')}" for f in seed.families)
    return (
        "You are A4, the operations-research researcher. You evolve a cut-separation module for a fixed "
        "mixed-integer solver. Only the code between '# EVOLVE-BLOCK-START' and '# EVOLVE-BLOCK-END' of the "
        "module may change; edits elsewhere are reverted. The solver and its model are fixed.\n\n"
        "The module defines separate(instance, point, round_index) -> list of cuts (coefs, sense, rhs, family): "
        "coefs {variable name: coefficient} with the exported model's names, sense '<=' | '>=' | '==', family "
        f"one of {seed.families} (no new families). `point` is the LP solution of the current root round; "
        "return violated cuts, [] to stop.\n\n"
        "Validity first: a fixed validator checks every cut against known feasible solutions; any cut that "
        "removes one makes the fitness 0 and the witness is shown to you. Use only the validity arguments "
        "below.\n\nFitness (combined_score) = mean official score of the full solver with your module on the "
        "training instances against the baseline's objectives (1.0 = baseline; failures 0). Proxy metrics: "
        "bound_gain (relative LP bound improvement), cuts_per_round (violated cuts per round), "
        "separation_seconds (time spent in separate; it counts against the solver's time limit).\n"
        "Evolve which constraints to inspect, how candidate sets are formed, which violated cuts to add (most "
        "violated first, how many per round) and when to stop separating. Never raise; standard library and "
        "numpy only; no I/O.\n\nReply format: a short explanation, then one or more SEARCH/REPLACE blocks "
        "exactly as described in the task; each SEARCH part must match the current module exactly.\n\n"
        f"# Families and validity arguments\n{arguments}\n\n"
        + strategy + literature_text(literature) +
        f"# The solver's model interface (fixed)\n```python\n{_clip(model_interface(baseline.solver), 12000)}\n```\n\n"
        f"# Problem\n{_clip(problem.spec_text(), SPEC_CHARS)}\n\n# Formulation (fixed)\n"
        f"{_clip(formulation.text(), FORMULATION_CHARS)}\n")


def research(problem: Problem, formulation: Formulation, baseline: Candidate, train: list[Case],
             references: dict[str, float], known: dict[str, list[str]], ctx: Context, *, out_dir: Path,
             iterations: int, top: int = 2, seed: Strengthening | None = None,
             strategy: dict | None = None) -> list[Strengthening]:
    """OpenEvolve over the strengthening module (its EVOLVE-BLOCKs) with the baseline solver fixed.
    Fitness: 0 if the validator finds a violated known solution (the witness is returned as an artifact);
    otherwise the mean official score of compose(baseline.solver, module) on `train` against `references`,
    with proxy measures (bound improvement per second, violated cuts per round, separation time) as extra
    metrics. `known` = {case name: [checker-accepted solution paths]}. Returns the best modules (metrics
    filled, admission empty), best first. Charges ctx.budget ("a4"). `seed` defaults to seed_module(). `strategy`
    (plan task 10, only when [strategy] is on): seed_module's guidance, also in the research level, and the job's
    "strategy" record (fora.strategy.job_record). None: the control's prompts and job, unchanged."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not train or iterations <= 0 or not applicable(baseline):
        return []
    if seed is None:
        seed = seed_module(problem, formulation, baseline, ctx, known=known, cases=train,
                           **({"strategy": strategy} if strategy is not None else {}))
        if seed is None:
            return []
    evolve_store.write_json(out_dir / "seed.json", seed.to_dict())
    budget = ctx.settings.budget
    max_calls = ctx.budget.left("a4")
    seconds = evolve_run.search_seconds(ctx)
    if max_calls <= 0 or seconds < evolve_run.MIN_SEARCH_SECONDS:
        ctx.log(f"A4: search skipped (calls left {max_calls}, {seconds:.0f} s left); returning the seed module")
        return [seed]
    cases = sorted(train, key=lambda c: (Path(c.path).stat().st_size, c.name))
    items = _validation_items(cases, known)
    if not items:  # validity must always be checked: use the baseline's checked solutions
        items = _validation_items(cases, _baseline_known(problem, baseline, cases, ctx))
    exact = not items  # still none: certify the cuts exactly on the smallest training instances
    if exact:
        items = _exact_items(cases)
    workers = max(1, int(ctx.workers))
    validator_seconds = float(budget.get("validator_seconds", 60))
    job = {
        "mode": "strengthening", "role": "a4", "slug": problem.slug, "direction": problem.direction,
        "python": ctx.python, "checker": problem.checker,
        "cases": [c.to_dict() for c in cases], "references": dict(references),
        "workers": workers, "parallel": max(1, int(budget.get("evolve_parallel", 2))),
        "seed_program": seed.code, "fixed_solver": baseline.solver, "families": list(seed.families),
        "validate": items, "validate_certify": exact, "validator": str(VALIDATOR),
        "validator_seconds": validator_seconds,
        "phases": [{"name": "separation", "share": 1.0, "when": "always",
                    "system": research_system(problem, formulation, baseline, seed,
                                              dossier.section(ctx.run_dir, "a4"), strategies.a4_section(strategy))}],
        "iterations": int(iterations), "patience": int(budget.get("patience", 6)),
        "threshold": float(budget.get("threshold", 0.0)),
        "models": ctx.settings.models("a4"), "reasoning": ctx.settings.reasoning,
        "calls_file": str(ctx.record), "max_calls": int(max_calls),
        "seed": evolve_run.search_seed(ctx, "a4"), "islands": int(budget.get("evolve_islands", 2)),
        "population": int(budget.get("evolve_population", 40)),
        "eval_timeout": evolve_run.eval_timeout(cases, workers, extra=len(items) * (validator_seconds + 60)),
        "max_code_length": 60_000, "out": str(out_dir.resolve()), "top": int(top),
    }
    if strategy is not None:
        job["strategy"] = strategies.job_record(strategy, seed=job["seed"], parent=baseline.id,
                                                phases=["separation"] if strategies.a4_section(strategy) else [])
    result = evolve_run.run_job(job, ctx, timeout=seconds)
    seed_metrics = (result.get("seed") or {}).get("metrics") or {}
    modules, seen = [], set()
    for program in result.get("programs") or []:
        metrics = program.get("metrics") or {}
        value = metrics.get("combined_score")
        if not isinstance(value, (int, float)) or value <= 0 or metrics.get("violated_known"):
            continue
        if program.get("digest") in seen:
            continue
        seen.add(program.get("digest"))
        modules.append(Strengthening(
            code=program["code"], families=list(seed.families), arguments=dict(seed.arguments),
            metrics={"train_quality": float(value), "seed_quality": seed_metrics.get("combined_score"),
                     **{k: metrics.get(k) for k in ("bound_gain", "cuts_per_round", "separation_seconds",
                                                     "time_share", "feasible")},
                     "phase": program.get("phase"), "search_status": result.get("status")}))
        if len(modules) >= top:
            break
    evolve_store.write_json(out_dir / "modules.json", [m.to_dict() for m in modules])
    ctx.log(f"A4: {len(modules)} module(s) from the search")
    return modules


# ------------------------------------------------------------------------------------------------- certify


def certify(problem: Problem, baseline: Candidate, module: Strengthening, cases: list[Case],
            known: dict[str, list[str]], ctx: Context) -> Strengthening:
    """Run the fixed validator per family on `cases` (small instances), certifying EVERY distinct cut generated there,
    and fill module.admission (family -> row). Three kinds of evidence are kept apart (issue 15):
      - "refuted": a cut removes a feasible solution on some instance (witness saved, the refuted cut's index): the
        family is rejected, whatever else holds;
      - "checks": the sample checks, per instance (status, how many distinct cuts were generated and certified);
      - "certificates": the instances on which every cut generated was certified, each a certificate for that
        individual use only.
    No sample, however clean, approves a family for the solver: a family that is not refuted stays "open" until the
    coordinator's C4 review of A4's general proof (with its assumptions checked) makes it "proved".
    All of the validator's output counts (issue 15): every family it reports, declared or not (an undeclared one gets
    a row marked "undeclared" and rejects the module), a refutation reported by a run that then failed, and a family
    whose cuts were not all checked (the run failed, a cut was never certified because the run sampled, a cut was left
    "open" because the deadline came first or its certificate's time limit ran out, a cut was unmapped or malformed, or
    the counts are missing: fora.types.cut_check_gaps) is "incomplete": no review can admit it. Plan task 12: an
    instance where separate() raised, or the validator failed, before any family was checked (inconclusive()) makes
    every family "inconclusive" (row "inconclusive": true): the run is evidence of nothing, and no review admits it."""
    folder = ctx.run_dir / "research" / "certify" / evolve_store.digest(module.code)
    items = []
    for case in sorted(cases, key=lambda c: (Path(c.path).stat().st_size, c.name)):
        paths = [str(Path(p).resolve()) for p in (known or {}).get(case.name, []) if Path(p).is_file()]
        items.append({"case": case.name, "instance": str(Path(case.path).resolve()), "known": paths})
    seconds = float(ctx.settings.budget.get("certify_seconds", 60))
    outputs = _validate(ctx, engine.compose(baseline.solver, module.code), items, certify=True, seconds=seconds)
    evolve_store.write_json(folder / "validator.json", outputs)
    families = list(module.families)
    for result in outputs:
        for family in result.get("families") or {}:
            if family not in families:
                families.append(family)
    admission: dict[str, dict] = {}
    blind = {result.get("case"): inconclusive(result) for result in outputs}  # plan task 12: nothing was checked there
    for family in families:
        instances, checks, certificates, notes, witness, refuted_cuts = {}, {}, {}, [], None, []
        incomplete = []  # issue 15: why some cut generated on a checked instance was never checked
        unseen = []  # plan task 12: instances where a failure came before any family was checked
        for result in outputs:
            case = result.get("case")
            info = (result.get("families") or {}).get(family)
            if blind.get(case):
                instances[case] = "inconclusive"
                unseen.append(case)
                incomplete.append(f"{case}: inconclusive: {blind[case]}")
                notes.append(f"{case}: {blind[case]}")
                continue
            if result.get("error"):
                instances[case] = "error"
                notes.append(f"{case}: validator error: {str(result['error'])[:300]}")
                incomplete.append(f"{case}: the validator failed")
                if not (info and (info.get("refuted") or info.get("violated_known"))):
                    continue
                info = dict(info, status="refuted")  # a refutation found before the failure still counts
            if info is None:
                instances[case] = "no cuts"
                continue
            status = "refuted" if info.get("refuted") or info.get("violated_known") else info.get("status", "open")
            instances[case] = status
            gaps = [] if status == "refuted" else cut_check_gaps(info)  # an open (time-limited) cut is not checked
            if gaps:
                incomplete.append(f"{case}: cut(s) not fully checked: {', '.join(gaps)}")
            checks[case] = {k: info.get(k) for k in ("status", "scope", "distinct", "checked", "certified",
                                                     "open", "unchecked", "unmapped", "malformed")}
            if status == "certified" and not gaps:
                certificates[case] = (f"every one of the {info.get('checked')} distinct cut(s) generated on this "
                                      "instance was certified (this use only)")
            if status == "refuted":
                refuted_cuts += [dict(c, case=case) for c in info.get("refuted_cuts") or []]
                if witness is None:
                    path = folder / f"witness-{evolve_store.digest(family)}-{case}.json"
                    evolve_store.write_json(path, {"family": family, "case": case, "witness": info.get("witness"),
                                                   "refuted_cuts": info.get("refuted_cuts")})
                    witness = str(path)
            notes += [f"{case}: {n}" for n in info.get("notes") or []][:3]
        statuses = [s for s in instances.values() if s not in ("no cuts",)]
        if "refuted" in statuses:
            status = "refuted"
        elif unseen:
            status = "inconclusive"  # plan task 12: a separator exception or a failed run before any family was checked
        elif incomplete:
            status = "incomplete"  # issue 15: a cut generated on a checked instance was never checked
        else:
            status = "open"  # never approved by checks: a reviewed general proof is required (the coordinator's C4)
            if not statuses:
                notes.append("no cuts produced on the checked instances")
        row = {"status": status, "instances": instances,
               "checks": {"kind": "sample", "instances": checks,
                          "note": f"fixed-validator checks of the cuts generated on {len(checks)} small instance(s): "
                                  "evidence about these cuts only, never a proof for the cuts the family generates "
                                  "elsewhere"},
               "certificates": certificates, "proof": None}
        if refuted_cuts:
            row["refuted_cuts"] = refuted_cuts[:5]
        if witness:
            row["witness"] = witness
        if incomplete:
            row["incomplete"] = incomplete[:8]
        if unseen:
            row["inconclusive"] = True
        if family not in module.families:
            row["undeclared"] = True  # issue 15: rejects the module (Strengthening.admitted, _Run.admit)
            notes.append("family not declared by the module: the module is rejected")
        if notes:
            row["notes"] = notes[:8]
        admission[family] = row
    module.admission = admission
    ctx.log("A4: validator checks " + ", ".join(f"{f}: {r['status']} ({len(r['certificates'])} instance certificate(s))"
                                              for f, r in admission.items()))
    return module


inconclusive = cut_run_inconclusive  # plan task 12 (fora.types): a run that checked nothing


FAMILIES_MARK = "# fora: the module's admitted families (issue 15): engine.compose drops every cut of another family"


def restrict(code: str, families: list[str]) -> str:
    """The admitted module's text: `code` followed by the framework's line naming the admitted families
    (engine.ADMITTED_FAMILIES). engine.compose then wraps separate() so that only cuts tagged with one of them reach the
    solver's model, also on instances the validator never saw (issue 15). Idempotent; the last line wins."""
    block = f"\n\n{FAMILIES_MARK}\n{engine.ADMITTED_FAMILIES} = {tuple(str(f) for f in families)!r}\n"
    return code if code.endswith(block) else code.rstrip() + block
