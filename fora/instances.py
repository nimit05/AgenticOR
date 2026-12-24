"""Synthetic instances (architecture section 7, data separation). Owner: INFRA agent.

A model writes a generator from the statement, the schemas and structural statistics of the public
instances (never their raw data). Generated instances must have the public instances' structure
(same keys, types and nesting; sizes may differ). Feasibility evidence: the generator may return a
witness solution, accepted only if the published checker (or A5's verifier when no checker exists)
accepts it; otherwise a caller's solver run proves feasibility later.

Two generator contracts:
  1. generate(seed, scale) -> {"instance", "witness"}: `scale` multiplies the largest public instance.
  2. generate(seed, knobs) -> {"instance", "witness", "measures"} with SIZE_MAX declared by the module:
     knobs = {"size": multiplier >= 1, "density", "tightness", "hardness" in [0, 1],
     "features": "all" | "none" | [feature ids]}. Callers give LEVELS (`knobs=[{"size": level >= 0, ...}]`); the
     runner maps the size level to SIZE_MAX ** level: level 1 is the largest realistic instance the generator
     declares, and a level above 1 asks for larger instances still. SIZE_MAX calibrates the axis; it is NOT a cap:
     no size is refused (a case is valid at any size; a solver must still answer it in time). A level entry may
     instead name the multiplier itself, "multiple": m >= 1 (m x the largest public instance, whatever SIZE_MAX):
     the scale ladder (reviewer item P1-b, fora.agents.a6_adversary.scale_targets) asks for the sizes of known cases
     that way, e.g. the registry's regression cases.

Users (each in its own context):
  - A6 (fora/agents/a6_adversary.py): TRAIN (A3/A4 feedback), VALIDATION (selection) and adversarial cases;
  - A5: its sealed STRESS sets for C2 and C5 (held out; larger, tighter, edge cases).

Layout of `out_dir` after generate()/make(): <name>.json (instances, name f"{kind}-{scale:g}-{seed}"),
witness/<name>.json (accepted or unverified witnesses), rejected/ (instances with the wrong structure and
refused witnesses, for diagnosis), records.json (per case: knobs asked and used, the generator's measures,
seconds, bytes, witness); make() also writes generator.py and generator.json (attempt history).
A case whose witness was accepted carries expected = {"feasible": True, "objective": None, "why": ...,
"witness": <path>, "witness_objective": <float>, "checker_seconds": <float>, "checker_mb": <float>}: known
feasible, optimum unknown.

Structure, not bytes (plan task 3). Every generated case also records its DIMENSIONS (`dimensions`/`shape`: the
length of every top-level collection and the common length of every uniform nested one, by path, e.g.
"routes[]" or "arrivals[].counts[]"), its instance and witness bytes, the generator's version and its memory. Bytes
are diagnostics only: a byte ratio is never turned into a size multiplier. Contract 2 takes an optional
knobs["dimensions"] = {path: count} (set those dimensions independently of the size knob); a module declares the
paths it honours in DIMENSIONS. A dropped draw (wrong structure, generator error, witness above the answer limit,
witness the checker could not judge or rejected) keeps its diagnostics in rejected/records.json (`rejections`):
seed, knobs, dimensions, bytes, witness bytes and digest, checker cost, generator version and the reason.

Resources are monitored per process: the generator (its batch under engine.MEMORY_MB, and its own peak per call),
the checker (bounded by its allowance while it judges a witness) and, in fora.engine, the solver and the checker
separately. A reading that could not be taken is UNKNOWN (None), never 0. An unusually expensive witness check (over
RECHECK_SHARE of the allowance, or of unknown cost) is run again: the higher reading counts, and differing verdicts
make the case a defective test (dropped).

Checker cost (a TEST-VALIDITY rule only, never a size rule): a case whose witness the published checker cannot
judge cannot serve as a measurement (its reference is unverified), so it is dropped. The allowance is the checker's
own real limits: engine.CHECKER_TIMEOUT_S (120 s, the sandbox's checker timeout) and the checker container's
engine.MEMORY_MB (4 GB): CHECKER_SHARE = 1.0, the most permissive setting those limits allow ([data]
checker_share, checker_time_share, checker_memory_share lower it). The checker's time and peak memory on the
witness are measured at generation (records.json, expected); a case is never shrunk or redrawn smaller because of
it. A witness larger than the 16 MB solution limit is dropped by the same rule (the reference is not a
submittable answer). A checker failure on a contender's answer later is a defective test (a missing measurement,
never a solver failure).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from fora import engine, llm, recompute, safety
from fora.problem import instance_stats
from fora.types import CHECKER_ERROR, INFEASIBLE, OK, BudgetExceeded, Case, Context, Problem

RUNNER = Path(__file__).resolve().parent / "infra_genrunner.py"
GEN_TIMEOUT_S = 60  # allowance per generate() call (the first call runs twice: determinism check)
MAX_PUBLIC_IN_PROMPT = 6
SIZE_RATIO = (0.2, 5.0)  # generated bytes / (scale x largest public bytes) outside this range is reported
_ID_KEY = re.compile(r"[A-Za-z_]{0,12}[-_]?\d+")  # "12", "N3", "node_7": keys that are data, not field names

SYSTEM = ("You are an operations-research engineer who writes instance generators for optimization benchmarks. "
          "Reply with the complete Python module in a single ```python code block.")
AXES = ("size", "density", "tightness", "hardness")
SMALL_BYTES = 0.15  # a case asked for size >= 2 whose JSON is smaller than this x size x the largest public is reported
CHECKER_SHARE = 1.0  # the published checker must judge a witness within its own real limits (120 s, 4 GB): validity only
RECHECK_SHARE = 0.5  # a witness check above this share of the allowance (time or memory), or of unknown cost, runs twice
MAX_DIMENSIONS = 64  # dimension paths recorded per instance (the largest first)


class GeneratorFailed(RuntimeError):
    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code  # the rejected generator source, if any (for repair feedback)


def write_generator(problem: Problem, ctx: Context, *, role: str, purpose: str, feedback: str = "",
                    knobs: bool = False, features: str = "", guidance: str = "", construction: str = "") -> str:
    """Ask the model (via ctx.ask(role, ...)) for a module defining
        generate(seed: int, scale: float) -> {"instance": dict, "witness": dict | None}
    or, with `knobs`, contract 2 (SIZE_MAX and generate(seed, knobs)); `features` lists the optional
    features (ids and text) the knobs may ask for and `guidance` how this problem reads the axes.
    `purpose` steers it ("diverse realistic training instances", "hard but feasible stress instances").
    `construction` (contract 2) replaces the default planted-witness construction with another method, so that
    independent generators (A5's validation suites versus A6's training data) build instances differently.
    Returns the source after fora.safety.check(code, entry="generate", arity=2)."""
    text = _knob_prompt(problem, purpose, feedback, features, guidance, construction) if knobs else \
        _prompt(problem, purpose, feedback)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    reply = ctx.ask(role, messages)
    try:
        code = llm.extract_code(reply)
    except ValueError:
        raise GeneratorFailed("The reply had no ```python code block. Return the complete generator module in "
                              "one ```python block.") from None
    try:
        safety.check(code, entry="generate", arity=2)
    except safety.Unsafe as error:
        raise GeneratorFailed(str(error), code) from None
    return code


def generate(problem: Problem, code: str, ctx: Context, *, kind: str, scales: list[float] | None = None,
             out_dir: Path, seed: int, per_scale: int = 1, time_limit: int | None = None,
             verifier: Callable[[str, str], dict] | None = None, timeout: float | None = None,
             knobs: list[dict] | None = None, prefix: str | None = None, start: int = 0) -> tuple[list[Case], list[str]]:
    """Run the generator in the algorithm environment (engine.run_helper), write instances to out_dir,
    check structure against the public instances, check witnesses with the published checker. `scale` is a
    multiple of the largest public instance's size. Returns (cases of `kind`, problems found). Cases use
    the public time limit unless `time_limit` is given; reference stays None.

    `verifier(instance_path, solution_path) -> {"feasible": bool, "objective": float|None, ...}` checks
    witnesses when the problem has no published checker (e.g. A5's verifier). `timeout` bounds the whole
    generator run (default: GEN_TIMEOUT_S per call, within the remaining budget). Problems are model-facing.

    `knobs` (contract 2) replaces `scales`: one case per entry (levels, see the module docstring), named
    f"{prefix or kind}-k{index}-{seed}" with seed, seed+1, ... (index counted from `start`); a case without a witness
    is reported as a problem (every contract-2 case should carry a planted solution)."""
    try:
        safety.check(code, entry="generate", arity=2)
    except safety.Unsafe as error:
        return [], [str(error)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if knobs is not None:
        jobs = [{"name": _knob_name(prefix or kind, start + i, seed + i), "seed": seed + i, "levels": _levels(k)}
                for i, k in enumerate(knobs)]
    else:
        scaled = [float(s) for s in (scales or [1.0]) for _ in range(max(1, per_scale))]
        jobs = [{"name": _name(kind, s, seed + i), "seed": seed + i, "scale": s} for i, s in enumerate(scaled)]
    publics = [json.loads(Path(c.path).read_text()) for c in problem.public]
    shape_sig = functools.reduce(_combine, [signature(p) for p in publics]) if publics else None
    largest = max((len(_compact(p)) for p in publics), default=0)
    limit = int(time_limit or _public_limit(problem))
    budget = timeout or (20 + GEN_TIMEOUT_S * (len(jobs) + 1))
    if math.isfinite(ctx.budget.remaining_s()):
        budget = max(10.0, min(budget, ctx.budget.remaining_s()))

    cases: list[Case] = []
    problems: list[str] = []
    records: dict[str, dict] = {}
    rejected: dict[str, dict] = {}
    allowance = checker_allowance(ctx)
    version, full = _digest(code), hashlib.sha256(code.encode()).hexdigest()  # the store's version; the full SHA-256

    def batch(work: Path, todo: list[dict], label: str) -> bool:
        """Run `todo` through the generator; keep the good cases. False when the module failed to load."""
        (work / f"jobs{label}.json").write_text(json.dumps(todo))
        staged = work / f"out{label}"
        run = engine.run_helper(ctx.python, RUNNER, [work / "generator.py", work / f"jobs{label}.json", staged],
                                timeout=budget)
        loaded = staged / "_load.status.json"
        if loaded.is_file():
            problems.append(f"The generator module failed when loaded: {json.loads(loaded.read_text())['error']}")
            return False
        stopped = ""
        if run.get("memory_killed"):  # the generator's own memory, monitored apart from the solver's and the checker's
            stopped = f"stopped at the {engine.MEMORY_MB} MB memory limit"
            problems.append(f"The generator was stopped at the {engine.MEMORY_MB} MB memory limit (peak "
                            f"{_mb(run.get('peak_mb'))}); build instances in memory linear in their size")
        elif run["timed_out"]:
            stopped = f"stopped after {budget:.0f} s"
            problems.append(f"The generator did not finish all {len(todo)} calls within {budget:.0f} s; make "
                            f"generate() faster (about {GEN_TIMEOUT_S // 2} s per call at most)")
        elif run["code"] or run["signal"]:
            last = next((line.strip() for line in reversed(run.get("output", "").splitlines()) if line.strip()), "")
            problems.append(f"The generator process failed (exit code {run['code']}, signal {run['signal']})"
                            + (f": {last[:300]}" if last else ""))
        for job in todo:
            name = job["name"]
            call = f"generate(seed={job['seed']}, scale={job['scale']:g})" if "scale" in job else \
                f"generate(seed={job['seed']}, knobs={_show(job['levels'])})"
            base = {"seed": job["seed"], "levels": job.get("levels"), "scale": job.get("scale"), "generator": version,
                    "generator_sha256": full}
            status_file = staged / f"{name}.status.json"
            if not status_file.is_file():
                problems.append(f"{call}: no result (the process ended before this call finished)")
                rejected[name] = base | {"reason": f"no result ({stopped or 'the process ended first'})",
                                         "generator_mb": _rounded(run.get("peak_mb"))}
                continue
            status = json.loads(status_file.read_text())
            if status.get("knobs"):
                call = f"generate(seed={job['seed']}, knobs={_show(status['knobs'])})"
            base |= {"knobs": status.get("knobs"), "seconds": status.get("seconds"), "bytes": status.get("bytes"),
                     "generator_mb": _rounded(status.get("peak_mb")), "declared": status.get("dimensions")}
            if not status.get("ok"):
                problems.append(f"{call} failed: {status.get('error')}")
                rejected[name] = base | {"reason": f"generator error: {str(status.get('error'))[:300]}"}
                continue
            instance = json.loads((staged / f"{name}.json").read_text())
            dims = shape(dimensions(instance))
            witness_file = staged / f"{name}.witness.json"
            witness_bytes = witness_file.stat().st_size if status.get("witness") and witness_file.is_file() else None
            base |= {"dims": dims, "witness_bytes": witness_bytes}
            differences = _diff(shape_sig, signature(instance), "") if shape_sig is not None else []
            if differences:
                problems.append(f"{call}: the instance's structure differs from the public instances: "
                                + "; ".join(differences[:8]) + (f"; and {len(differences) - 8} more"
                                                                if len(differences) > 8 else ""))
                _stash(staged / f"{name}.json", out_dir / "rejected" / f"{name}.json")
                rejected[name] = base | {"reason": "structure differs from the public instances: "
                                         + "; ".join(differences[:3])}
                continue
            if "scale" in job:
                ratio = status.get("bytes", 0) / max(1.0, job["scale"] * largest)
                if largest and not SIZE_RATIO[0] <= ratio <= SIZE_RATIO[1]:
                    problems.append(f"{call}: the instance has {status.get('bytes', 0) // 1024} KB of JSON, about "
                                    f"{ratio:.2g} times the expected size (scale x the largest public instance, "
                                    f"{largest // 1024} KB); size the instance by `scale`")
            else:
                size = float((status.get("knobs") or {}).get("size", 1.0))
                if largest and size >= 2 and status.get("bytes", 0) < SMALL_BYTES * size * largest \
                        and not (status.get("knobs") or {}).get("dimensions"):
                    problems.append(f"{call}: the instance has {status.get('bytes', 0) // 1024} KB of JSON although "
                                    f"knobs['size'] = {size:g} asks for about {size:g} times the entities of the largest "
                                    f"public instance ({largest // 1024} KB); grow the main dimensions with knobs['size']")
                if not status.get("witness"):
                    problems.append(f"{call}: no witness was returned; plant a feasible solution while building the "
                                    "instance and return it, so that the case counts as known feasible")
            if status.get("deterministic") is False:
                problems.append(f"{call}: two calls with the same seed and scale gave different output; draw all "
                                f"randomness from random.Random(seed) or numpy.random.default_rng(seed)")
            if witness_bytes is not None and witness_bytes > engine.MAX_SOLUTION_BYTES:
                problems.append(f"{call}: the witness is {witness_bytes // 2**20} MB, above the "
                                f"{engine.MAX_SOLUTION_BYTES // 2**20} MB solution limit: it is not a submittable answer, so "
                                "the case cannot serve as a measurement and is dropped")
                _stash(staged / f"{name}.json", out_dir / "rejected" / f"{name}.json")
                rejected[name] = base | {"reason": f"witness of {witness_bytes} bytes above the "
                                         f"{engine.MAX_SOLUTION_BYTES}-byte answer limit (not a submittable answer)",
                                         "witness_sha256": engine._file_digest(witness_file)}
                continue
            target = out_dir / f"{name}.json"
            shutil.copyfile(staged / f"{name}.json", target)
            expected, cost = None, {}
            if status.get("witness"):
                expected, problem_text, cost = _check_witness(problem, ctx, target, staged / f"{name}.witness.json",
                                                              out_dir, name, verifier, allowance)
                if cost.get("too_costly") or cost.get("unstable"):
                    shutil.move(str(target), str(_stashed(out_dir / "rejected" / f"{name}.json")))
                    if cost.get("unstable"):
                        why = (f"the published checker gave different verdicts on the planted witness in two runs "
                               f"({cost['unstable']}): a defective test, dropped")
                    else:
                        why = (f"the published checker could not judge the planted witness within its limits "
                               f"({cost['seconds']:.1f} s and {_mb(cost['peak_mb'])} measured; allowance "
                               f"{allowance[0]:.0f} s and {allowance[1]:.0f} MB, the checker's {engine.CHECKER_TIMEOUT_S} s "
                               f"and {engine.MEMORY_MB} MB): the case cannot serve as a measurement and is dropped "
                               "(a test-validity rule, not a size limit)")
                    problems.append(f"{call}: {why}")
                    rejected[name] = base | {"reason": why[:400], "checker_seconds": cost.get("seconds"),
                                             "checker_mb": cost.get("peak_mb"), "rechecked": cost.get("rechecked"),
                                             "witness_sha256": engine._file_digest(witness_file)}
                    continue
                if problem_text:
                    problems.append(f"{call}: {problem_text}")
                    rejected[name] = base | {"reason": f"witness refused: {problem_text[:300]}", "kept": True,
                                             "checker_seconds": cost.get("seconds"), "checker_mb": cost.get("peak_mb"),
                                             "witness_sha256": engine._file_digest(witness_file)}
            cases.append(Case(name=name, path=str(target.resolve()), time_limit=limit, kind=kind, expected=expected))
            records[name] = {"seed": job["seed"], "levels": job.get("levels"), "scale": job.get("scale"),
                             "knobs": status.get("knobs"), "size_max": status.get("size_max"),
                             "measures": status.get("measures"), "seconds": status.get("seconds"),
                             "bytes": status.get("bytes"), "witness": bool(expected and expected.get("feasible")),
                             "witness_objective": (expected or {}).get("witness_objective"),
                             "checker_seconds": cost.get("seconds"), "checker_mb": cost.get("peak_mb"),
                             "dims": dims, "witness_bytes": witness_bytes, "generator": version, "generator_sha256": full,
                             "generator_mb": _rounded(status.get("peak_mb")), "declared": status.get("dimensions")}
            if cost.get("rechecked"):
                records[name]["rechecked"] = cost["rechecked"]
            if cost.get("memory") == "unknown":
                records[name]["checker_memory"] = "unknown"
        return True

    with tempfile.TemporaryDirectory(prefix="fora-gen-") as scratch:
        work = Path(scratch)
        (work / "generator.py").write_text(code)
        if not batch(work, jobs, ""):
            return [], problems[-1:]
    if records:
        _merge_records(out_dir, records)
    if rejected:
        _merge_records(out_dir / "rejected", rejected)
    return cases, problems


def make(problem: Problem, ctx: Context, *, role: str, purpose: str, kind: str, scales: list[float] | None = None,
         out_dir: Path, seed: int, repairs: int = 2, per_scale: int = 1,
         verifier: Callable[[str, str], dict] | None = None, knobs: list[dict] | None = None,
         features: str = "", guidance: str = "", assess: Callable[[list[Case]], list[str]] | None = None,
         prefix: str | None = None, construction: str = "") -> list[Case]:
    """write_generator + generate with up to `repairs` model repairs on failures. Raises GeneratorFailed.

    Each repair sends the previous generator and its problems back to the model. The attempt with the most
    cases (then the most witnesses, then the fewest problems) wins; its files are moved into out_dir. Stops
    early (keeping the best attempt so far) when the role's call budget or the deadline runs out.
    `knobs` selects contract 2 (with `features` and `guidance` for the prompt); `assess(cases)` may add
    problems (e.g. coverage gaps) that also trigger a repair."""
    out_dir = Path(out_dir)
    attempts = out_dir / ".attempts"
    best: tuple[int, list[Case], list[str], str] | None = None
    history: list[dict] = []
    feedback = ""
    for attempt in range(repairs + 1):
        try:
            code = write_generator(problem, ctx, role=role, purpose=purpose, feedback=feedback, knobs=knobs is not None,
                                   features=features, guidance=guidance, construction=construction)
        except GeneratorFailed as error:
            history.append({"attempt": attempt, "cases": 0, "problems": [str(error)]})
            feedback = _feedback(error.code, [str(error)])
            continue
        except (BudgetExceeded, llm.LLMError) as error:
            ctx.log(f"instances: {kind} generation stopped: {error}")
            break
        cases, problems = generate(problem, code, ctx, kind=kind, scales=scales, out_dir=attempts / str(attempt),
                                   seed=seed, per_scale=per_scale, verifier=verifier, knobs=knobs, prefix=prefix)
        if cases and assess is not None:
            try:
                problems = problems + list(assess(cases))
            except Exception as error:  # an assessment failure is not the generator's fault
                ctx.log(f"instances: {kind} assessment failed: {type(error).__name__}: {error}")
        witnessed = sum(1 for c in cases if (c.expected or {}).get("feasible") is True)
        history.append({"attempt": attempt, "cases": len(cases), "witnessed": witnessed, "problems": problems})
        ctx.log(f"instances: {kind} generator attempt {attempt + 1}: {len(cases)} case(s), {witnessed} witnessed, "
                f"{len(problems)} problem(s)")
        rank = (len(cases), witnessed, -len(problems))
        if cases and (best is None or rank > best[4]):
            best = (attempt, cases, problems, code, rank)
        if cases and not problems:
            break
        feedback = _feedback(code, problems)

    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"kind": kind, "purpose": purpose, "scales": list(scales or []), "knobs": knobs, "seed": seed,
              "construction": construction or "planted witness (default)", "history": history}
    if best is None:
        shutil.rmtree(attempts, ignore_errors=True)
        (out_dir / "generator.json").write_text(json.dumps(record | {"chosen": None}, indent=2))
        last = history[-1]["problems"][:3] if history else ["no generator was written"]
        raise GeneratorFailed(f"no usable {kind} instances after {len(history)} attempt(s): " + " | ".join(last))
    chosen, cases, problems, code, _rank = best
    final = [_move(case, out_dir) for case in cases]
    chosen_records = records(attempts / str(chosen))
    if chosen_records:
        _merge_records(out_dir, {c.name: chosen_records[c.name] for c in final if c.name in chosen_records})
    dropped = rejections(attempts / str(chosen))
    if dropped:  # the diagnostics of the chosen generator's dropped draws stay with its dataset
        _merge_records(out_dir / "rejected", dropped)
    shutil.rmtree(attempts, ignore_errors=True)
    (out_dir / "generator.py").write_text(code)
    (out_dir / "generator.json").write_text(json.dumps(
        record | {"chosen": chosen, "problems": problems, "cases": [c.name for c in final]}, indent=2))
    return final


def signature(value) -> object:
    """Structural signature of a JSON value (keys, types, nesting; list lengths ignored).

    Scalars give "null", "bool", "int", "float" or "str"; a list gives ("list", element signature or None
    when empty); an object gives ("dict", ((key, signature), ...)) or, when its keys are data (ids such as
    "3" or "N3", or more than 12 keys over values of one type), ("map", value signature). Element
    signatures that differ are merged: int with float gives "float", anything else ("union", (...))."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (list, tuple)):
        return ("list", _merge([signature(v) for v in value]))
    if isinstance(value, dict):
        if _is_map(value):
            return ("map", _merge([signature(v) for v in value.values()]))
        return ("dict", tuple(sorted((str(k), signature(v)) for k, v in value.items())))
    return type(value).__name__


# ------------------------------------------------------------------------------------------ prompts


def _prompt(problem: Problem, purpose: str, feedback: str) -> str:
    stats, largest = _public_blocks(problem)
    packages = ", ".join(sorted(safety.ALLOWED_PACKAGES))
    repair = f"\n## Repair\n{feedback.strip()}\n" if feedback.strip() else ""
    return f"""{problem.spec_text()}
## Public instances: structure only
You do not see the public instances' data, only their structure and value ranges:

{stats}

## Task
Write a Python module that defines

    def generate(seed: int, scale: float) -> dict:
        ...
        return {{"instance": instance, "witness": witness}}

Purpose of the generated instances: {purpose}.

Requirements:
1. Format. `instance` is a dict in the instance schema above with exactly the structure of the public instances:
   the same keys, value types (an int stays an int, a float stays a float) and nesting. Only sizes (list
   lengths, numbers of id-keyed entries) and values change. Keep every count or dimension field consistent
   with the data, identifiers unique and every cross-reference valid.
2. Scale. `scale` is a multiple of the size of the LARGEST public instance ({largest.name}): 1.0 means about as
   many entities (list lengths, id-keyed entries) as that instance, 2.0 about twice as many, 0.5 about half,
   never fewer than the smallest public instance has. Callers use scales between about 0.1 and 3.
3. Values. Keep numeric values within the public ranges above; quantities that must grow with the instance to
   keep it comparably constrained (capacities, budgets, horizons and the like) may grow with it. Every
   instance must be feasible: a valid solution must exist, as for the public instances.
4. Determinism. All randomness comes from random.Random(seed) and/or numpy.random.default_rng(seed): the same
   (seed, scale) gives exactly the same output. Never use the global random state, the clock or hash().
5. Witness. When a feasible solution can be built cheaply and with certainty (for example one planted while
   building the instance, or a simple rule that always yields a valid solution), return it as `witness`: a
   dict in the solution schema whose objective_value is recomputed exactly from its decisions. The official
   checker verifies it. Otherwise return "witness": None. Never return a witness that might be infeasible.
6. Sandbox. No file, network or process access, no large printing, no `if __name__ == "__main__":` block.
   Imports: the standard library (math, random, itertools, collections, heapq, json, ...) and {packages}
   (never both highspy and ortools).
7. Speed. One call must finish within about {GEN_TIMEOUT_S // 2} seconds even at scale 3 and use well under 2 GB of
   memory: build instances directly, do not optimise to create them.
8. Plain JSON values only: dicts with string keys, lists, str, int, float, bool, None (no NaN or infinity).
{repair}"""


def _public_blocks(problem: Problem) -> tuple[str, Case]:
    public = list(problem.public)  # smallest first
    largest = max(public, key=lambda c: Path(c.path).stat().st_size)
    shown = public if len(public) <= MAX_PUBLIC_IN_PROMPT else [public[0]] + public[-(MAX_PUBLIC_IN_PROMPT - 1):]
    blocks = []
    for case in shown:
        tag = " - the LARGEST public instance" if case is largest else ""
        fields = _profile(json.loads(Path(case.path).read_text()))
        blocks.append(f"### {case.name} (time limit {case.time_limit} s){tag}\n{instance_stats(case.path)}\n"
                      f"Fields (lists and id-keyed objects collapsed):\n{fields}")
    if len(shown) < len(public):
        blocks.append(f"({len(public) - len(shown)} more public instances of intermediate size are not shown.)")
    return "\n\n".join(blocks), largest


PLANTED = """Build a feasible solution FIRST (plant it) and construct the instance around it, so that every
   instance is feasible at every knob setting, including tightness 1 and every feature. Return it as `witness`:
   a dict in the solution schema whose objective_value is recomputed exactly from its decisions. The official
   checker verifies it; an instance without an accepted witness counts as feasibility-unknown and is of little
   use. Never return a witness that might be infeasible. Hide it: shuffle the order of elements and options
   (renumbering ids consistently, in the instance and the witness) so that neither its position in the lists
   nor its ids reveal it, and do not make it the cheapest choice for every element."""


def _witness_rule(construction: str) -> str:
    if not construction.strip():
        return PLANTED
    return (construction.strip() + "\n   Every instance must be feasible at every knob setting, including tightness 1 and "
            "every feature. Return the feasible\n   solution as `witness`: a dict in the solution schema whose "
            "objective_value is recomputed exactly from its\n   decisions. The official checker verifies it; an "
            "instance without an accepted witness counts as feasibility-unknown\n   and is of little use. Never "
            "return a witness that might be infeasible.")


def _knob_prompt(problem: Problem, purpose: str, feedback: str, features: str, guidance: str,
                 construction: str = "") -> str:
    stats, largest = _public_blocks(problem)
    packages = ", ".join(sorted(safety.ALLOWED_PACKAGES))
    repair = f"\n## Repair\n{feedback.strip()}\n" if feedback.strip() else ""
    guide = f"\n## How the axes read for this problem\n{guidance.strip()}\n" if guidance.strip() else ""
    return f"""{problem.spec_text()}
## Public instances: structure only
You do not see the public instances' data, only their structure and value ranges:

{stats}

## Optional features (ids)
These are legal parts of the input that the public instances leave unused or always set one way. The private
test instances may use them, so the generator must be able to exercise each one:
{features.strip() or "(none listed)"}
Also exercise, under "all", every optional constraint family or structural variation the statement allows.
{guide}
## Task
Write a Python module that defines

    SIZE_MAX = <float>

    def generate(seed: int, knobs: dict) -> dict:
        ...
        return {{"instance": instance, "witness": witness, "measures": measures}}

Purpose of the generated instances: {purpose}.

`knobs` sets four INDEPENDENT difficulty axes plus the optional features. Each axis must change the instance on
its own, with the others held fixed:
- knobs["size"] (float, 1.0 or more, NO upper limit): the problem's main dimensions (list lengths, id-keyed
  entries) as a multiple of the LARGEST public instance ({largest.name}): 1.0 = about as many entities as that
  instance, 10.0 = about ten times as many. Grow every main dimension consistently (e.g. elements and the options
  covering them).
- knobs["density"] (0 to 1): alternatives per element at the same size: choices per element, nonzeros per
  row or column, arcs per node, options per request, candidates per slot. 0 = sparse (few options, many forced
  decisions), 0.5 = like the public instances, 1 = dense (many competing options per element).
- knobs["tightness"] (0 to 1): how close the binding limits (capacities, budgets, lower and upper bounds,
  time windows, deadlines, fleet sizes, counts) are to what the witness uses. 0 = loose, 0.5 = like the public
  instances, 1 = barely feasible: set limits at, or just beyond, the witness's own usage (and lower bounds just
  below it) so that few alternatives remain feasible.
- knobs["hardness"] (0 to 1): structural difficulty at the same size, density and tightness. 0 = an obvious
  greedy rule finds a good solution; 1 = adversarial: the planted witness must NOT be easy to find. No forced
  decisions (every element keeps several options); several competing feasible solutions with different costs;
  cheap-looking decoy options that are locally attractive but cannot be completed feasibly or break a side
  constraint; many near-equal costs and symmetric alternatives; costs that do not reveal the witness (it is not
  simply the cheapest option per element); weak LP relaxations.
- knobs["features"]: "all" (exercise every optional feature listed above and every optional constraint family
  the statement allows, with those constraints ACTIVE: present, non-trivial and close to binding as tightness
  says), "none" (leave the optional parts absent or off, as in the public instances), or a list of feature ids
  (exercise exactly those).
- knobs.get("dimensions") (optional dict, usually absent): exact counts for named DIMENSIONS, which then do not
  follow knobs["size"]: {{"<path>": count}}. Paths name collections of the instance: "x[]" is the length of the
  list x, "x[].y[]" the common length of the list y inside every element of x, "x{{}}" the number of entries of an
  id-keyed object. The public instances have these dimensions: {_dimension_text(problem)}.
  Real instances do not keep every dimension proportional (e.g. many options but few requests, or the reverse):
  set every named dimension to its count on its own, keep the others following knobs["size"], and keep the
  instance feasible, the witness small enough to submit (well under 16 MB) and the data consistent.

SIZE_MAX: the size of the largest REALISTIC instance of this problem class (as large as the largest instances in
the published benchmark literature). It calibrates the size axis (size level 1 = SIZE_MAX); it is NOT a limit:
callers may ask for any size of 1 or more, larger than SIZE_MAX too, and generate() must honour it (never clamp,
reject or shrink a requested size). Build instances directly, in time and memory linear in the size, so that one
call takes at most about {GEN_TIMEOUT_S // 2} seconds at size = SIZE_MAX with density 1.
DIMENSIONS (optional): {{"<path>": "<what it counts>"}}, the dimension paths generate() sets from
knobs["dimensions"]; declare only those it honours.

Requirements:
1. Format. `instance` is a dict in the instance schema above with the structure of the public instances: the
   same keys, value types (an int stays an int, a float stays a float) and nesting. Sizes and values change, and
   optional fields that are null, empty or false in the public instances are filled exactly as the instance
   schema describes them when a feature asks for them. Keep every count or dimension field consistent with the
   data, identifiers unique and every cross-reference valid.
2. Values. Keep numeric values in realistic ranges (the public ranges, unless an axis asks otherwise);
   capacities, budgets, horizons and similar limits scale with the instance and follow `tightness`.
3. Witness. {_witness_rule(construction)}
   The published checker judges the witness within its own limits ({engine.CHECKER_TIMEOUT_S} s, {engine.MEMORY_MB} MB);
   a case whose witness it cannot judge is not a valid measurement and is dropped.
4. Measures. `measures` is a small dict of numbers describing the realized difficulty, for example
   {{"choices_per_element": 12.5, "slack": 0.03, "forced_fraction": 0.1, "active_constraints": 4}}.
5. Determinism. All randomness comes from random.Random(seed) and/or numpy.random.default_rng(seed): the same
   (seed, knobs) gives exactly the same output. Never use the global random state, the clock or hash().
6. Sandbox. No file, network or process access, no large printing, no `if __name__ == "__main__":` block.
   Imports: the standard library (math, random, itertools, collections, heapq, json, ...) and {packages}
   (never both highspy and ortools). Use at most 2 GB of memory; build instances directly, do not optimise to
   create them.
7. Plain JSON values only: dicts with string keys, lists, str, int, float, bool, None (no NaN or infinity).
{repair}"""


def _dimension_text(problem: Problem) -> str:
    """The dimension paths of the public instances with their largest counts, e.g. "routes[] (4), x[].y[] (2)"."""
    found: dict[str, int] = {}
    for case in problem.public:
        for path, count in (case_shape(case.path) or {}).items():
            found[path] = max(found.get(path, 0), count)
    return ", ".join(f"{path} ({count})" for path, count in list(found.items())[:12]) or "(none found)"


def _feedback(code: str | None, problems: list[str]) -> str:
    parts = []
    if code:
        parts.append("Your previous generator was:\n```python\n" + code.rstrip() + "\n```")
    parts.append("It had these problems:\n" + "\n".join(f"- {p}" for p in problems[:12]))
    parts.append("Fix every problem and return the complete corrected module.")
    return "\n\n".join(parts)


def _profile(value, limit: int = 60) -> str:
    """Per-field types, list lengths, numeric ranges and small string vocabularies of one instance."""
    fields: dict[str, dict] = {}

    def walk(v, path: str) -> None:
        f = fields.setdefault(path, {"types": [], "lo": None, "hi": None, "nmin": None, "nmax": None, "words": set()})
        kind = ("map" if _is_map(v) else "object") if isinstance(v, dict) else \
            "list" if isinstance(v, list) else "null" if v is None else type(v).__name__
        if kind not in f["types"]:
            f["types"].append(kind)
        if isinstance(v, (dict, list)):
            n = len(v)
            f["nmin"] = n if f["nmin"] is None else min(f["nmin"], n)
            f["nmax"] = n if f["nmax"] is None else max(f["nmax"], n)
        if isinstance(v, dict):
            for k, child in v.items():
                walk(child, f"{path}{{}}" if kind == "map" else (f"{path}.{k}" if path else str(k)))
        elif isinstance(v, list):
            for child in v:
                walk(child, f"{path}[]")
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            f["lo"] = v if f["lo"] is None else min(f["lo"], v)
            f["hi"] = v if f["hi"] is None else max(f["hi"], v)
        elif isinstance(v, str) and len(f["words"]) <= 5:
            f["words"].add(v[:30])

    walk(value, "")
    lines = []
    for path, f in fields.items():
        text = f"{path or '(root)'}: {'/'.join(f['types'])}"
        if f["nmin"] is not None:
            text += f", size {f['nmin']}" + (f"..{f['nmax']}" if f["nmax"] != f["nmin"] else "")
        if f["lo"] is not None:
            text += f", range [{f['lo']:.6g}, {f['hi']:.6g}]"
        if f["words"]:
            text += f", values {sorted(f['words'])}" if len(f["words"]) <= 5 else ", many distinct strings"
        lines.append(text)
    return "\n".join(lines[:limit]) + (f"\n({len(lines) - limit} more fields)" if len(lines) > limit else "")


# ---------------------------------------------------------------------------------------- structure


def _is_map(d: dict) -> bool:
    """An object whose keys are data (ids) rather than field names."""
    if not d:
        return False
    keys = [str(k) for k in d]
    return all(_ID_KEY.fullmatch(k) for k in keys) or (len(d) > 12 and len({type(v) for v in d.values()}) == 1)


def _merge(sigs: list) -> object:
    unique = sorted(set(sigs), key=repr)
    if "int" in unique and "float" in unique:
        unique.remove("int")
    if not unique:
        return None
    return unique[0] if len(unique) == 1 else ("union", tuple(unique))


def _combine(a, b) -> object:
    """One signature accepting both: keys present in only one object become optional (merged with null)."""
    if a == b or b is None:
        return a
    if a is None:
        return b
    ta, tb = _tag(a), _tag(b)
    if ta == tb == "dict":
        x, y = dict(a[1]), dict(b[1])
        keys = sorted(x.keys() | y.keys())
        return ("dict", tuple((k, _combine(x[k], y[k]) if k in x and k in y else _merge([x.get(k, y.get(k)), "null"]))
                              for k in keys))
    if ta == tb and ta in ("list", "map"):
        return (ta, _combine(a[1], b[1]))
    return _merge([a, b])


def _optional(sig) -> bool:
    return sig == "null" or (_tag(sig) == "union" and any(_optional(m) for m in sig[1]))


def _tag(sig) -> str:
    return sig[0] if isinstance(sig, tuple) else "scalar"


def _values(sig) -> object:
    """The value signature of a map, or the merged value signature of an object."""
    return sig[1] if sig[0] == "map" else _merge([v for _, v in sig[1]])


def _describe(sig) -> str:
    names = {"int": "an integer", "float": "a number", "str": "a string", "bool": "a boolean", "null": "null"}
    if isinstance(sig, str):
        return names.get(sig, sig)
    return {"list": "a list", "dict": "an object with fixed keys", "map": "an object keyed by ids",
            "union": "mixed types"}.get(sig[0], str(sig[0]))


def _nested_values(fields: dict) -> bool:
    """All values share one list/object signature: such an object is probably keyed by data."""
    kinds = set(fields.values())
    return len(kinds) == 1 and isinstance(next(iter(kinds)), tuple)


def _key(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _diff(public, generated, where: str) -> list[str]:
    """Differences that make `generated` structurally incompatible with `public` (both signatures).
    null and empty lists are compatible with anything; an int may stand where the public has floats."""
    if public == generated or public in (None, "null") or generated in (None, "null"):
        return []
    if _tag(generated) == "union":
        return list(dict.fromkeys(d for g in generated[1] for d in _diff(public, g, where)))
    if _tag(public) == "union":  # null members only say "may be absent or null": compare with the others
        members = [m for m in public[1] if m != "null"] or list(public[1])
        return min((_diff(p, generated, where) for p in members), key=len)
    if public == "float" and generated == "int":
        return []
    tp, tg = _tag(public), _tag(generated)
    if tp == tg == "list":
        return _diff(public[1], generated[1], f"{where}[]")
    if tp in ("dict", "map") and tg in ("dict", "map"):
        if tp == tg == "dict":
            p, g = dict(public[1]), dict(generated[1])
            if p.keys() != g.keys() and _nested_values(p) and _nested_values(g):  # keys that are data after all
                return _diff(_values(public), _values(generated), f"{where}{{}}")
            out = [f"{_key(where, k)}: missing (present in the public instances)" for k in p
                   if k not in g and not _optional(p[k])]
            out += [f"{_key(where, k)}: unexpected key (not in the public instances)" for k in g if k not in p]
            for k in p:
                if k in g:
                    out += _diff(p[k], g[k], _key(where, k))
            return out
        return _diff(_values(public), _values(generated), f"{where}{{}}")
    return [f"{where or 'the instance'}: {_describe(public)} in the public instances but {_describe(generated)} here"]


# ------------------------------------------------------------------------------------------- helpers


def _name(kind: str, scale: float, seed: int) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"{kind}-{scale:g}-{seed}")


def _knob_name(prefix: str, index: int, seed: int) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"{prefix}-k{index}-{seed}")


def _levels(knob: dict) -> dict:
    """A knob request in levels: the size level at least 0 (no upper bound), the three other axes in [0, 1];
    features kept."""
    out = {}
    for axis in AXES:
        try:
            value = float(knob.get(axis, 0.0 if axis == "size" else 0.5))
        except (TypeError, ValueError):
            value = 0.5
        top = math.inf if axis == "size" else 1.0  # no size cap: a size level above 1 asks for more than SIZE_MAX
        out[axis] = round(min(top, max(0.0, value)), 4) if math.isfinite(value) else 0.5
    features = knob.get("features", "all")
    out["features"] = features if isinstance(features, (str, list)) else "all"
    try:  # an explicit multiplier of the largest public instance (no upper bound; at least 1)
        multiple = float(knob["multiple"]) if knob.get("multiple") is not None else None
    except (TypeError, ValueError):
        multiple = None
    if multiple is not None and math.isfinite(multiple):
        out["multiple"] = round(max(1.0, multiple), 4)
    dims = _dimension_request(knob.get("dimensions"))
    if dims:
        out["dimensions"] = dims
    return out


def _dimension_request(value) -> dict[str, int]:
    """knobs["dimensions"] as {path: count >= 1} (unusable entries dropped)."""
    out = {}
    for path, count in (value.items() if isinstance(value, dict) else ()):
        try:
            number = float(count)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number >= 1 and str(path).strip():
            out[str(path).strip()[:120]] = int(round(number))
    return dict(list(out.items())[:MAX_DIMENSIONS])


def _show(knobs: dict) -> str:
    parts = [f"{a}={knobs[a]:g}" for a in AXES if isinstance(knobs.get(a), (int, float))]
    if isinstance(knobs.get("multiple"), (int, float)):
        parts = [f"size={knobs['multiple']:g}x"] + [x for x in parts if not x.startswith("size=")]
    features = knobs.get("features")
    if features is not None:
        parts.append(f"features={features if isinstance(features, str) else ','.join(map(str, features))}")
    if isinstance(knobs.get("dimensions"), dict) and knobs["dimensions"]:
        parts.append("dimensions={" + ", ".join(f"{p}: {n}" for p, n in knobs["dimensions"].items()) + "}")
    return "{" + ", ".join(parts) + "}"


def records(out_dir: Path) -> dict[str, dict]:
    """Per-case generation records of a folder (see the module docstring)."""
    try:
        return json.loads((Path(out_dir) / "records.json").read_text())
    except (OSError, ValueError):
        return {}


def _merge_records(out_dir: Path, new: dict[str, dict]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = records(out_dir) | new
    (out_dir / "records.json").write_text(json.dumps(merged, indent=2))


def _compact(value) -> str:
    return json.dumps(value, separators=(",", ":"))


def _public_limit(problem: Problem) -> int:
    """The time limit of the largest public instance (60 s if there is none)."""
    if not problem.public:
        return 60
    return max(problem.public, key=lambda c: Path(c.path).stat().st_size).time_limit


def _stash(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def checker_allowance(ctx: Context) -> tuple[float, float]:
    """(seconds, MB) within which the published checker must judge a generated witness: CHECKER_SHARE of the
    checker's time limit and of the checker container's memory ([data] checker_share sets both shares,
    checker_time_share / checker_memory_share each one)."""
    data = getattr(ctx.settings, "data", None) or {}

    def share(key: str) -> float:
        try:
            value = float(data.get(key, data.get("checker_share", CHECKER_SHARE)))
        except (TypeError, ValueError):
            value = CHECKER_SHARE
        return min(1.0, max(1e-4, value))

    return share("checker_time_share") * engine.CHECKER_TIMEOUT_S, share("checker_memory_share") * engine.MEMORY_MB


def timed_check(python: str, checker: str, instance: str | Path, solution: str | Path, *,
                timeout: float = engine.CHECKER_TIMEOUT_S, memory_mb: float | None = None) -> dict:
    """The published checker run as engine.check runs it, measured: {"status", "message", "objective",
    "seconds", "peak_mb", "timed_out", "memory_killed", "monitored"}. Stopped after `timeout` seconds and, with
    `memory_mb`, past that resident memory (both: status checker_error, no verdict). peak_mb None: no reading."""
    with tempfile.TemporaryDirectory(prefix="fora-check-") as scratch:
        root = Path(scratch)
        (root / "in").mkdir()
        (root / "out").mkdir()
        shutil.copyfile(instance, root / "in" / "instance.json")
        shutil.copyfile(solution, root / "in" / "solution.json")
        command = [python, str(Path(checker).resolve()), "--instance_path", "in/instance.json",
                   "--solution_path", "in/solution.json", "--result_path", "out/result.json"]
        env = {"HOME": str(root), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
        with engine.heavy_check(instance):  # large instances: one checker at a time in this process
            run = engine.run_process(command, cwd=root, env=env, limit=max(1.0, float(timeout)),
                                     log=root / "log.txt", memory_mb=memory_mb)
        out = {"seconds": round(run["seconds"], 3), "peak_mb": _rounded(run.get("peak_mb")),
               "timed_out": run["timed_out"], "objective": None, "memory_killed": bool(run.get("memory_killed")),
               "monitored": run.get("monitored")}
        if run.get("memory_killed"):
            why = "" if run.get("memory_reason") in (None, "cap") else f" (stopped early: {run['memory_reason']})"
            return out | {"status": CHECKER_ERROR,
                          "message": f"The checker was stopped past {memory_mb:.0f} MB of memory{why}."}
        if run["timed_out"]:
            return out | {"status": CHECKER_ERROR, "message": f"The checker did not finish within {timeout:.0f} s."}
        if run.get("signal"):  # killed from outside (no verdict): a defective test, never a rejection
            return out | {"status": CHECKER_ERROR, "message": f"The checker was killed by signal {run['signal']}."}
        if run["code"] != 0:
            last = next((line.strip() for line in reversed(engine._tail(root / "log.txt").splitlines()) if line.strip()), "")
            return out | {"status": INFEASIBLE, "message": f"Checker exited with code {run['code']}"
                          + (f": {last[:200]}" if last else "")}
        try:
            result = json.loads((root / "out" / "result.json").read_text())
        except (OSError, ValueError):
            return out | {"status": CHECKER_ERROR, "message": "The checker wrote no readable result."}
    if not result.get("feasible"):
        violations = [str(v)[:200] for v in (result.get("violations") or [])][:20]
        return out | {"status": INFEASIBLE, "message": "Infeasible: " + ("; ".join(violations) or "no violations listed")}
    value = result.get("computed_objective_value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return out | {"status": CHECKER_ERROR, "message": "The checker returned no numeric objective."}
    return out | {"status": OK, "message": "feasible", "objective": float(value)}


def _check_witness(problem: Problem, ctx: Context, instance: Path, witness: Path, out_dir: Path, name: str,
                   verifier, allowance: tuple[float, float] | None = None) -> tuple[dict | None, str | None, dict]:
    """(expected, problem, cost): the published checker (else `verifier`) must accept the witness, and the
    published checker must judge it within `allowance` (seconds, MB); cost = {"seconds", "peak_mb",
    "too_costly"} of the checker's run (empty without a published checker), plus "rechecked" (both readings) when
    the check was expensive (expensive()) and ran twice, "unstable" when the two verdicts differ (a defective test),
    and "memory": "unknown" when no memory reading could be taken (never read as 0)."""
    kept = out_dir / "witness" / f"{name}.json"
    _stash(witness, kept)
    cost: dict = {}
    if problem.checker:
        seconds, megabytes = allowance or checker_allowance(ctx)

        def judge() -> tuple[dict, bool]:
            # Stopped just past the allowance (time and memory): a case above it is dropped anyway, so waiting or
            # growing longer tells nothing, and a runaway checker cannot exhaust the host.
            run = timed_check(ctx.python, problem.checker, str(instance), kept, timeout=seconds + 1.0,
                              memory_mb=megabytes + 1.0)
            peak = run["peak_mb"]
            over = run["timed_out"] or run["memory_killed"] or run["seconds"] > seconds or \
                (peak is not None and peak > megabytes)
            return run, over

        measured, over = judge()
        readings = [{"seconds": measured["seconds"], "peak_mb": measured["peak_mb"], "status": measured["status"]}]
        if not over and expensive({"seconds": measured["seconds"], "peak_mb": measured["peak_mb"]}, (seconds, megabytes)):
            again, over_again = judge()  # an unusually expensive (or unmeasured) check is confirmed once more
            readings.append({"seconds": again["seconds"], "peak_mb": again["peak_mb"], "status": again["status"]})
            if again["status"] != measured["status"] and not over_again:
                cost = {"seconds": max(measured["seconds"], again["seconds"]),
                        "peak_mb": _max_known(measured["peak_mb"], again["peak_mb"]), "too_costly": False,
                        "unstable": f"{measured['status']} then {again['status']}", "rechecked": readings}
                shutil.move(str(kept), str(_stashed(out_dir / "rejected" / f"{name}.witness.json")))
                return None, None, cost
            over = over or over_again
            measured = dict(measured, seconds=max(measured["seconds"], again["seconds"]),
                            peak_mb=_max_known(measured["peak_mb"], again["peak_mb"]))
        cost = {"seconds": measured["seconds"], "peak_mb": measured["peak_mb"], "too_costly": over}
        if len(readings) > 1:
            cost["rechecked"] = readings
        if measured["peak_mb"] is None:
            cost["memory"] = "unknown"
        if cost["too_costly"]:
            shutil.move(str(kept), str(_stashed(out_dir / "rejected" / f"{name}.witness.json")))
            return None, None, cost
        status, message, objective = measured["status"], measured["message"], measured["objective"]
        ok, by = status == OK, "the published checker"
    elif (verifier := verifier or recompute.witness_verifier(ctx)) is not None:
        try:
            verdict = verifier(str(instance), str(kept))
        except Exception as error:  # a broken verifier is not the generator's fault
            ctx.log(f"instances: witness verifier failed on {name}: {error}")
            return None, None, cost
        ok, by, objective = bool(verdict.get("feasible")), "the independent verifier", verdict.get("objective")
        message = "; ".join(map(str, verdict.get("violations") or [])) or str(verdict.get("error") or "")
    else:
        return None, None, cost  # unverified: kept, but no feasibility claim
    if not ok:
        shutil.move(str(kept), str(_stashed(out_dir / "rejected" / f"{name}.witness.json")))
        return None, f"the witness was rejected by {by}: {message[:400]}", cost
    value = f" (objective {objective:.10g})" if isinstance(objective, (int, float)) else ""
    expected = {"feasible": True, "objective": None, "witness": str(kept.resolve()), "witness_objective": objective,
                "why": f"the generator's witness was accepted by {by}{value}"}
    if cost:
        expected |= {"checker_seconds": cost["seconds"], "checker_mb": cost["peak_mb"]}
    return expected, None, cost


def expensive(cost: dict, allowance: tuple[float, float]) -> bool:
    """A witness check worth confirming: above RECHECK_SHARE of the allowance in time or memory, or of unknown
    memory (a missing reading is never cheap). `cost` = {"seconds", "peak_mb"} (or a record's checker_seconds and
    checker_mb)."""
    seconds = cost.get("seconds", cost.get("checker_seconds"))
    peak = cost.get("peak_mb", cost.get("checker_mb"))
    if not isinstance(peak, (int, float)) or isinstance(peak, bool):
        return True
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return True
    return seconds > RECHECK_SHARE * allowance[0] or peak > RECHECK_SHARE * allowance[1]


def _max_known(a, b):
    known = [v for v in (a, b) if isinstance(v, (int, float))]
    return max(known) if known else None


def _rounded(value, digits: int = 1):
    return round(float(value), digits) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mb(value) -> str:
    return f"{value:.0f} MB" if isinstance(value, (int, float)) else "an unknown amount of memory"


def _digest(code: str) -> str:
    from fora.types import digest
    return digest(code)


# -------------------------------------------------------------------------------------- dimensions


def dimensions(value) -> dict[str, dict]:
    """The structural profile of an instance: for every collection path ("x[]" for list elements, "x{}" for the
    entries of an id-keyed object, nested "a[].b[]"), how many collections sit there ("n") and their smallest,
    largest and total lengths ("min", "max", "total"). Iterative: safe on deep or large instances."""
    out: dict[str, dict] = {}
    stack = [(value, "")]
    while stack:
        item, path = stack.pop()
        if isinstance(item, list):
            key = f"{path}[]"
            children = item
        elif isinstance(item, dict) and _is_map(item):
            key = f"{path}{{}}"
            children = list(item.values())
        elif isinstance(item, dict):
            stack.extend((v, f"{path}.{k}" if path else str(k)) for k, v in item.items() if isinstance(v, (list, dict)))
            continue
        else:
            continue
        row = out.setdefault(key, {"n": 0, "min": None, "max": 0, "total": 0})
        row["n"] += 1
        row["total"] += len(children)
        row["max"] = max(row["max"], len(children))
        row["min"] = len(children) if row["min"] is None else min(row["min"], len(children))
        stack.extend((v, key) for v in children if isinstance(v, (list, dict)))
    return out


def shape(profile: dict[str, dict]) -> dict[str, int]:
    """The instance's DIMENSIONS from its profile (dimensions()): the length of every collection that occurs once
    (a top-level list or map) and the common length of every nested collection whose lengths are all equal (a matrix
    width, a count per record). Nested collections of varying length (stops per route, items per bin) are
    structure, not dimensions: indicators() reports them. At most MAX_DIMENSIONS paths, the largest first."""
    dims = {}
    for path, row in profile.items():
        if row["n"] == 1 or (row["n"] > 1 and row["min"] == row["max"]):
            dims[path] = int(row["max"])
    return dict(sorted(dims.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_DIMENSIONS])


def indicators(profile: dict[str, dict]) -> dict[str, float]:
    """Mean length of the nested collections of varying length (density and workload indicators: options per
    element, stops per route), by path."""
    return {path: round(row["total"] / row["n"], 2) for path, row in sorted(profile.items())
            if row["n"] > 1 and row["min"] != row["max"]}


def case_shape(path: str | Path) -> dict[str, int] | None:
    """shape(dimensions()) of an instance file; None when it cannot be read."""
    try:
        return shape(dimensions(json.loads(Path(path).read_text())))
    except (OSError, ValueError, RecursionError):
        return None


def rejections(out_dir: Path) -> dict[str, dict]:
    """The diagnostics of the draws generate() dropped in out_dir (rejected/records.json): name -> {"reason",
    "seed", "levels", "knobs", "dims", "bytes", "witness_bytes", "witness_sha256", "checker_seconds", "checker_mb",
    "generator", "generator_mb", ...}."""
    return records(Path(out_dir) / "rejected")


def _stashed(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _move(case: Case, out_dir: Path) -> Case:
    """Move an attempt's instance (and witness) into out_dir; returns the case with updated paths."""
    target = out_dir / Path(case.path).name
    shutil.move(case.path, target)
    expected = case.expected
    if expected and expected.get("witness"):
        witness = out_dir / "witness" / Path(expected["witness"]).name
        shutil.move(expected["witness"], _stashed(witness))
        expected = dict(expected, witness=str(witness.resolve()))
    return dataclasses.replace(case, path=str(target.resolve()), expected=expected)
