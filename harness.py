"""Competition entry point. No submission client and no pilot fallback."""

import json
import os
import secrets
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from frontieror.config import Project
from frontieror.data import Problem
from frontieror.tools import Tools

from codex_budget import BudgetStop, guard
from policy import (
    MODULES,
    Rejected,
    context_hash,
    digest,
    executable,
    model_source,
    rank,
    require_environment,
    verified_results,
)

ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def ask(model, prompt):
    """Explicit chat-completions endpoint, separate from competition authentication."""
    url = os.environ.get("FRONTIEROR_MODEL_URL", "")
    parsed = urlsplit(url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not (parsed.scheme == "https" or local and parsed.scheme == "http")
    ):
        raise Rejected("Configure an HTTPS model endpoint or a local HTTP endpoint")
    key = os.environ.get("FRONTIEROR_MODEL_KEY")
    if key and (key.startswith("fo_") or key == os.environ.get("FRONTIEROR_TOKEN")):
        raise Rejected("Use separate model credentials")
    require_clean_text(model, prompt)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if model == "gpt-6.3-astra":
        effort = os.environ.get("FRONTIEROR_REASONING", "medium")
        if effort not in {"low", "medium", "high"}:
            raise Rejected("Invalid FRONTIEROR_REASONING")
        payload["reasoning_effort"] = effort
    with (
        guard(parsed),
        httpx.Client(
            timeout=httpx.Timeout(600, connect=15),
            trust_env=False,
            follow_redirects=False,
        ) as client,
    ):
        response = client.post(
            url,
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        reply = response.json()["choices"][0]["message"]["content"]
    if not isinstance(reply, str) or len(reply.encode()) > 256_000:
        raise Rejected("Missing or excessive model response")
    require_clean_text(reply)
    return reply


def require_clean_text(*texts):
    for name in ("FRONTIEROR_TOKEN", "FRONTIEROR_MODEL_KEY"):
        secret = os.environ.get(name)
        if secret and any(secret in text for text in texts):
            raise Rejected("Credential found in model content")


def parent_for(population, islands, iteration):
    """Only program text and training fitness cross into the Python 3.12 process."""
    request = {
        "population": list(population.values()),
        "island_count": islands,
        "iteration": iteration,
    }
    result = subprocess.run(
        [ROOT / ".venv/bin/python", "-I", ROOT / "population.py"],
        env={"PATH": os.defpath},
        input=json.dumps(request),
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    return population[result.stdout.strip()]


# Guidance for the testing round. Unknown slugs retain the schema-based prompt.
ROUND_GUIDANCE = {
    "hoffman1993": (
        "Find a cheap exact partition with a verified incumbent early. Use "
        "zero-based indices, the declared dimensions and unique in-range legs "
        "per column. Preserve base constraints, including fractional weights. "
        "Deduplicate only equivalent coverage and base profiles. Handle tens "
        "of thousands of rotations with sparse data. Try forced columns, "
        "cheap singleton completion when available, and a time-bounded "
        "exact-cover search for an early feasible incumbent. Improve by "
        "cost-aware exchanges and restricted optimization retaining the "
        "incumbent's columns. Consider LP guidance or independent components. "
        "Do not rely on singleton availability. Avoid large unrestricted MIP "
        "presolve or late fallback model construction. Bound every phase "
        "against one monotonic deadline, including preprocessing, imports, "
        "model construction and output. Native solver limits can overrun. "
        "For a 60 s budget aim to finish search by 43 s and exit by 50 s. "
        "Choose one native optimization backend. The pinned Linux wheels for "
        "highspy and OR-Tools conflict when imported together in either order. "
        "Verify exact coverage and base bounds before replacing a solution. "
        "Output both selected_rotations and consistent variable_values."
    ),
    "cordeau2006": (
        "Use efficient multi-start constrained pickup and dropoff insertion with "
        "regret, restarts, destroy/reinsert and local improvement or OR-Tools "
        "routing if appropriate. Check time windows, max ride, waiting, depot "
        "starts, max duration, signed load, unused vehicles and service times "
        "accurately. Consider exact continuous temporal propagation with "
        "difference constraints for every route. Find feasibility very reliably "
        "before improvements. Handle 36+ pairs."
    ),
    "bodur2017": (
        "Large scale 50 x 50 x 1500 scenarios or larger. Sparse shipment outputs "
        "with only positive quantities and all scenarios. Avoid giant MILP and "
        "huge Python loops. Select a low-cost subset of facilities using fixed and "
        "shipping costs, satisfy worst scenario, optimize transportation per "
        "scenario efficiently with reusable LP or min cost flow, use fast feasible "
        "greedy fallback on time pressure. Return within output size limit and "
        "meet floating tolerances."
    ),
    "barnhart2000": (
        "Solve integral path packing with rejection fallback. Consider shortest "
        "and multiple alternative paths and sparse scipy.optimize.milp with "
        "feasible fallback on large cases, maximize saved penalty. Check direction "
        "and artificial arc convention. For both optimization and reporting, "
        "a rejected commodity costs artificial_arc_cost * demand regardless of "
        "the revenue field. Multiply physical arc costs by demand as well."
    ),
    "nagy2015": (
        "Consider simultaneous delivery then pickup at same location where "
        "feasible, route savings, multistart, local search or OR-Tools to improve. "
        "Respect load at every step and required visits of expanded nodes. Include "
        "accurate detailed output. Up to 200+ customers."
    ),
    "stocksim2026": (
        "Implement precise integer simulation including warehouse, FIFO and "
        "expiration, supplier and pack limits and arrival timing. Use an efficient "
        "adaptive stochastic inventory optimization approach with attainable "
        "feasible baseline, optimize expected cost, compute exact reported cost. "
        "Handle larger cases efficiently."
    ),
    "wang2019_lmts": (
        "Consider bounded-time OR-Tools CP-SAT or integer optimization for "
        "dispatch and assignment with fleet availability. Prioritize feasibility, "
        "then improve, handle much larger cases with a constructive fallback."
    ),
}


def task(problem, *, extended=False):
    if problem.slug == "fischetti1998":
        from orienteering import task as route_task

        return route_task(problem, extended=extended)
    # Show the serialization of nested dictionary keys, without sending case values.
    sample = min(problem.instances, key=lambda i: i.path.stat().st_size)
    data = json.loads(sample.path.read_bytes())
    keys = (
        {
            name: next(iter(field))
            for name, field in data.items()
            if isinstance(field, dict) and field
        }
        if isinstance(data, dict)
        else {}
    )
    prompt = f"""Design an original, general solver for {problem.slug}. Direction {problem.objective}.
Statement
{problem.description}
Input schema
{problem.instance_schema}
Input comes from json.load. Dictionary keys are strings, including numeric and tuple-like
keys. Parse them explicitly without eval. Examples of one key per dictionary: {json.dumps(keys)}.
Output schema
{problem.solution_schema}
JSON schema
{problem.solution_json_schema}

Write complete Python 3.14 source with solve(instance, time_limit_s) returning a JSON-compatible
dict including the exact numeric objective_value. A fixed loader handles the CLI and files.
Return only code. No hardcoded cases, network, system calls, file access, private data,
evaluation interference, commercial dependencies, input/output code or main block.
Use at most two threads and 4 GB. Limits in seconds {sorted({i.time_limit_s for i in problem.instances})}.
Keep a feasible solution and return several seconds early including startup and serialization.
Prioritize a simple valid solution before optimization. Check required decisions are present,
consistent and satisfy the minimum sizes and constraints even when time is short.
Prefer short functions. Verify the syntax and all dictionary lookups before responding.
Allowed imports {", ".join(sorted(MODULES))}.
"""
    if extended and problem.slug in ROUND_GUIDANCE:
        prompt += "\n" + ROUND_GUIDANCE[problem.slug] + "\n"
        prompt += (
            "The provided Python environment includes SciPy 1.18.1, NumPy 2.5.3, "
            "OR-Tools 9.15.6755, HiGHS 1.15.1 and networkx 3.7. Use in-process solvers "
            "only, set solver thread limits to 1 or 2. Avoid names open, vars, eval, "
            "exec, compile, getattr, os, sys, any double underscore methods, "
            "attributes load/save. Avoid I/O, prints, comments about specific "
            "instances, try to be compact. Return only the complete new Python file."
        ) + "\n"
    return prompt


def search(problem, tools, settings, folder, model):
    runner = tools._runner
    direction = problem.objective
    extended = model == "gpt-6.3-astra"
    base = task(problem, extended=extended)
    attempts = 0
    population = {}
    training = {}
    seed = secrets.randbits(64)
    write_json(
        folder / "job.json", {"model": model, "settings": settings, "case_seed": seed}
    )
    if problem.slug == "fischetti1998":
        from orienteering import suites

        splits = suites(folder, seed, min(i.time_limit_s for i in problem.instances))
    elif problem.slug == "hoffman1993":
        from crew import suites

        splits = suites(folder, seed, min(i.time_limit_s for i in problem.instances))
        splits["train"] = [*problem.instances, *splits["train"]]
    else:
        # Published cases are development data. Never represent them as a blind suite.
        splits = {"train": problem.instances}

    def evaluate(code, split, label):
        subset = replace(problem, instances=splits[split])
        trial = Tools(Project(folder / label, [], {}), subset, runner)
        return verified_results(subset, trial.test(code), feedback=split == "train")

    def generate(index_in_phase, parent=None):
        nonlocal attempts
        if problem.slug == "fischetti1998":
            from orienteering import design

            instruction = design(
                index_in_phase, improving=parent is not None, extended=extended
            )
        elif parent:
            instruction = (
                "Improve the complete algorithm, including logic or parameters."
            )
        elif index_in_phase == 0:
            instruction = "Prioritize robust feasibility."
        else:
            instruction = (
                "Try an independent design using local improvement or decomposition."
            )
        goal = base + "\nDesign goal: " + instruction
        prompt = goal
        parent_hash = parent["id"] if parent else None
        if parent:
            prompt += (
                "\nPreserve the working checks and input parsing in this parent. "
                f"Training results {json.dumps(training[parent_hash])}.\n{parent['code']}"
                "\nReturn the complete improved solver as Python code only."
            )
        for _ in range(settings["repairs"] + 1):
            index = attempts
            attempts += 1
            reply = ask(model, prompt)
            event = {
                "model": model,
                "prompt": prompt,
                "reply": reply,
                "parent": parent_hash,
            }
            try:
                code = model_source(reply)
                key = digest(code.encode())
                event["source_sha256"] = key
                if key in population:
                    raise Rejected("Duplicate candidate")
                rows = evaluate(code, "train", f"train-{index}")
                event["training"] = rows
            except Rejected as error:
                event["rejection"] = str(error)
                prompt = (
                    goal
                    + "\nRepair this previous response and retain the design goal.\n"
                    + reply
                    + "\nFailure: "
                    + str(error)
                    + "\nReturn a complete replacement as Python code only."
                )
                parent_hash = event.get("source_sha256")
            else:
                training[key] = rows
                reference = next(iter(training.values()))
                fitness, _ = rank(rows, reference, direction)
                population[key] = {
                    "id": key,
                    "code": code,
                    "score": fitness,
                    "island": parent["island"] if parent else len(population),
                    "parent": parent["id"] if parent else None,
                }
                return
            finally:
                write_json(folder / f"attempt-{index}.json", event)

    try:
        for i in range(settings["seeds"]):
            generate(i)
        islands = len(population)
        if islands:
            for i in range(settings["iterations"]):
                parent = parent_for(population, islands, i)
                generate(i, parent)
    except BudgetStop as error:
        tools.log(str(error))
        write_json(folder / "budget-stop.json", {"reason": str(error)})
        if not population:
            raise
    if not population:
        raise Rejected("No feasible agent-generated seed")

    baseline = next(iter(population))
    reference = training[baseline]
    order = sorted(
        population, key=lambda k: rank(training[k], reference, direction), reverse=True
    )
    winner = order[0]
    if "select" in splits:
        shortlist = list(dict.fromkeys([baseline, *order[:3]]))
        selection = {}
        rejected = {}
        for key in shortlist:
            try:
                selection[key] = evaluate(
                    population[key]["code"], "select", "select-" + key
                )
            except Rejected as error:
                rejected[key] = str(error)
        write_json(folder / "selection.json", selection)
        if rejected:
            write_json(folder / "selection-rejections.json", rejected)
        if not selection:
            raise Rejected("No shortlisted candidate passed selection")
        reference = next(iter(selection.values()))
        winner = max(selection, key=lambda k: rank(selection[k], reference, direction))
        write_json(folder / "winner.json", {"source_sha256": winner})
        blind = evaluate(population[winner]["code"], "blind", "blind")
        write_json(folder / "blind.json", blind)
    return population[winner]["code"]


def find_algorithm(problem: Problem, tools: Tools, settings: dict) -> None:
    require_environment(problem, tools)
    model = os.environ.get("FRONTIEROR_MODEL", "").strip()
    if not model or not os.environ.get("FRONTIEROR_MODEL_URL"):
        raise Rejected("Set FRONTIEROR_MODEL and FRONTIEROR_MODEL_URL explicitly")
    require_clean_text(model)
    if set(settings) != {"seeds", "repairs", "iterations"} or not all(
        type(settings.get(k)) is int and settings[k] >= minimum
        for k, minimum in (("seeds", 1), ("repairs", 0), ("iterations", 0))
    ):
        raise Rejected("Invalid search budget")
    runner = tools._runner
    runner.setup()
    runner.setup_checker()
    fingerprint = context_hash(problem, runner.image)
    folder = tools.runs_dir / "generation" / str(time.time_ns())
    folder.mkdir(mode=0o700, parents=True)
    tools.log(f"Generation record {folder}")
    code = search(problem, tools, settings, folder, model)
    # Use a fresh project for the final test so old candidate files can't be included.
    stage = Tools(Project(folder / "final", [], {}), problem, runner)
    public = verified_results(problem, stage.test(code))
    saved = stage.save(code)
    source = executable(code)
    if saved.read_bytes() != source or fingerprint != context_hash(
        problem, runner.image
    ):
        raise Rejected("Inputs or loader changed during validation")
    destination = tools.algorithm_folder
    if destination.is_symlink() or destination.parent.is_symlink():
        raise Rejected("Unexpected link in algorithm directory")
    destination.mkdir(parents=True, exist_ok=True)
    if any(
        p.name != "solve.py"
        or p.is_symlink()
        or not p.is_file()
        or p.stat().st_nlink != 1
        for p in destination.iterdir()
    ):
        raise Rejected("Unexpected algorithm files")
    receipt = {
        "slug": problem.slug,
        "model": model,
        "context": fingerprint,
        "public": public,
        "source_sha256": digest(code.encode()),
        "file_sha256": digest(source),
        "run": folder.name,
    }
    write_json(folder / "verified.json", receipt)
    # Publish atomically. Keep the audit trail outside the algorithm folder.
    file = destination / "solve.py"
    saved.replace(file)
    write_json(tools.runs_dir / "verified.json", receipt)
    tools.log(f"Validated {len(public)} public cases. Saved {file}")
