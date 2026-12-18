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
    with httpx.Client(timeout=120, trust_env=False, follow_redirects=False) as client:
        response = client.post(
            url,
            headers=headers,
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            },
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


def task(problem):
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
    contract = ""
    if problem.slug == "fischetti1998":
        contract = """
Orienteering interface checks:
- Each travel_times key is ONE string like "(1,2)". Remove parentheses and split on
  comma before converting both identifiers to integers. Reverse links have the same cost.
  No self-link is present. The prizes mapping also has string keys.
- A valid tour has at least three distinct cities, starts at the depot, and repeats
  the depot at the end. List every visited node including the depot exactly once in
  visited_nodes. Include every consecutive pair in edges, including the return link.
- Compute prize from the distinct visited nodes. Count the return trip against t0.
"""
    return f"""Design an original, general solver for {problem.slug}. Direction {problem.objective}.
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
{contract}
"""


def search(problem, tools, settings, folder, model):
    runner = tools._runner
    direction = problem.objective
    base = task(problem)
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
    else:
        # Published cases are development data. Never represent them as a blind suite.
        splits = {"train": problem.instances}

    def evaluate(code, split, label):
        subset = replace(problem, instances=splits[split])
        trial = Tools(Project(folder / label, [], {}), subset, runner)
        return verified_results(subset, trial.test(code), feedback=split == "train")

    def generate(instruction, parent=None):
        nonlocal attempts
        prompt = base + instruction
        parent_hash = parent["id"] if parent else None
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
                    base
                    + "\nRepair this previous response. Return a complete replacement.\n"
                    + reply
                    + "\nFailure: "
                    + str(error)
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

    for i in range(settings["seeds"]):
        generate(
            f"\nIndependent design {i + 1}. "
            + (
                "Prioritize robust feasibility."
                if i == 0
                else "Use a different strategy from a simple constructive heuristic. Consider local improvement or decomposition."
            )
        )
    if not population:
        raise Rejected("No feasible agent-generated seed")
    islands = len(population)
    for i in range(settings["iterations"]):
        parent = parent_for(population, islands, i)
        generate(
            f"\nImprove the following complete algorithm, including logic or parameters. "
            f"Training results {json.dumps(training[parent['id']])}.\n{parent['code']}",
            parent,
        )

    baseline = next(iter(population))
    reference = training[baseline]
    order = sorted(
        population, key=lambda k: rank(training[k], reference, direction), reverse=True
    )
    winner = order[0]
    if "select" in splits:
        shortlist = list(dict.fromkeys([baseline, *order[:3]]))
        selection = {}
        for key in shortlist:
            try:
                selection[key] = evaluate(
                    population[key]["code"], "select", "select-" + key
                )
            except Rejected:
                if key == baseline:
                    raise
        write_json(folder / "selection.json", selection)
        winner = max(
            selection, key=lambda k: rank(selection[k], selection[baseline], direction)
        )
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
