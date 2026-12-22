"""Competition entry point. No submission client and no pilot fallback."""

import fcntl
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

import tournament
from adaptive import (
    SOURCE_RULES,
    ModelUnavailable,
    NoFinalist,
    ProblemLimit,
    Study,
    check_construction,
    construction_test,
    diagnosis,
    scale_notes,
    scoring_notes,
)
from codex_budget import MODELS, BudgetStop, guard
from docker_replay import previous_failures, regression_cases
from incumbents import choose, comparison_cases, measure
from policy import (
    MODULES,
    Rejected,
    TrainingFailure,
    VerificationUnavailable,
    context_hash,
    digest,
    executable,
    model_source,
    rank,
    require_environment,
    verified_results,
)
from release import checked_candidate

ROOT = Path(__file__).resolve().parent
DEFAULT_SHORTLIST = 3


class CandidateFailure(Rejected):
    """A checked candidate failed. A separate search may use the broad failure class."""

    def __init__(self, stage, error):
        super().__init__(f"{stage} verification failed: {error}")
        self.stage = stage
        self.category = diagnosis(error)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def reasoning_effort():
    effort = os.environ.get("FRONTIEROR_REASONING", "medium")
    if effort not in {"low", "medium", "high"}:
        raise Rejected("Invalid FRONTIEROR_REASONING")
    return effort


def ask(model, prompt):
    """Explicit chat-completions endpoint, separate from competition authentication."""
    url = os.environ.get("FRONTIEROR_MODEL_URL", "")
    parsed = urlsplit(url)
    if (
        model not in MODELS
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.port != 8317
    ):
        raise Rejected(
            "Use an approved model through the metered controller on loopback port 8317"
        )
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.scheme not in {"https", "http"}
    ):
        raise Rejected("Invalid metered controller endpoint")
    key = os.environ.get("FRONTIEROR_MODEL_KEY")
    if key and (key.startswith("fo_") or key == os.environ.get("FRONTIEROR_TOKEN")):
        raise Rejected("Use separate model credentials")
    require_clean_text(model, prompt)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    payload["reasoning_effort"] = reasoning_effort()
    with (
        guard(parsed, model),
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
        try:
            reply = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ModelUnavailable("Malformed model response") from None
        if isinstance(reply, str):
            require_clean_text(reply)
    if not isinstance(reply, str) or not reply.strip() or len(reply.encode()) > 256_000:
        raise ModelUnavailable("Missing or excessive model response")
    return reply


def request_proposal(model, prompt):
    """Classify transient errors without recording headers, URLs or response bodies."""
    try:
        return ask(model, prompt)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status == 429:
            raise ModelUnavailable("Model rate limit reached", retry=False) from None
        if status != 408 and not 500 <= status < 600:
            raise
        raise ModelUnavailable(f"Model request failed with HTTP {status}") from None
    except (
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
    ) as exc:
        raise ModelUnavailable(type(exc).__name__) from None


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
        "of thousands of rotations with sparse data. Before cost-based pruning, "
        "look for a feasible cover on the full column set. When two-leg "
        "rotations can cover the remaining legs, try time-bounded maximum "
        "cardinality matching on the full general graph, including odd cycles. "
        "An expensive rotation joining two groups may be essential. When "
        "choosing longer rotations before matching, check the parity of "
        "uncovered legs within each pair component lacking singletons. "
        "For mixed lengths or binding base limits, reserve time for a feasibility search "
        "that can still use costly rotations. Check every incumbent before "
        "retaining it and preserve it through later search failures. Try forced columns, "
        "cheap singleton completion when available, and a time-bounded "
        "exact-cover search for an early feasible incumbent. Improve by "
        "cost-aware exchanges. For moderate sparse models, keep all eligible "
        "rotations in the integer search when time permits. For large models, "
        "start with a restricted set guided by the LP relaxation, retain the "
        "best feasible schedule and widen the set if progress stalls. Matching "
        "the full LP bound does not mean a restricted set retains a good "
        "integer solution. Consider independent components where separable. "
        "Do not rely on singleton availability. Avoid large unrestricted MIP "
        "presolve or late fallback model construction. Bound every phase "
        "against one monotonic deadline, including preprocessing, imports, "
        "model construction and output. Native solver limits can overrun. "
        "For a 60 s budget aim to finish search by 43 s and exit by 50 s. "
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
        "Constraint 15 forbids the direct arc n+i -> i for every customer i, "
        "even when both visits fit in capacity and the distance is zero. "
        "Check every adjacent pair after route changes, before accepting an "
        "incumbent and again before returning it. For consecutive visits to "
        "the same customer, deliver first, then pick up. Retain a verified fallback. "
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


def specification(problem):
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
    return f"""Problem {problem.slug}. Direction {problem.objective}.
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
Time limits in seconds {sorted({i.time_limit_s for i in problem.instances})}. Two CPUs and 4 GB RAM.
"""


def adaptive_specification(problem, *, anonymous=False):
    if anonymous:
        problem = replace(problem, slug="optimization")
    return (
        specification(problem) + scale_notes(problem) + scoring_notes(problem.checker)
    )


def task(problem, *, extended=False, generic=False, anonymous=False):
    if not generic and problem.slug == "fischetti1998":
        from orienteering import task as route_task

        return route_task(problem, extended=extended)
    prompt = (
        (
            adaptive_specification(problem, anonymous=anonymous)
            if generic
            else specification(problem)
        )
        + f"""
Design an original, general solver. Write complete Python 3.14 source with solve(instance, time_limit_s) returning a JSON-compatible
dict including the exact numeric objective_value. A fixed loader handles the CLI and files.
Return only code. No hardcoded cases, network, system calls, file access, private data,
evaluation interference, commercial dependencies, input/output code or main block.
Use at most two threads and 4 GB. Limits in seconds {sorted({i.time_limit_s for i in problem.instances})}.
Keep a feasible solution and return several seconds early including startup and serialization.
Prioritize a simple valid solution before optimization. Check required decisions are present,
consistent and satisfy the minimum sizes and constraints even when time is short.
Prefer short functions. Verify the syntax and all dictionary lookups before responding.
Allowed imports {", ".join(sorted(MODULES))}.
The published image cannot load both highspy and OR-Tools. Use at most one of them,
including in fallback paths. Avoid double underscore names and identifiers such as
requests, open, input, vars and getattr even for ordinary variables. Keep JSON field names intact.
"""
    )
    if generic:
        prompt += SOURCE_RULES
    elif extended and problem.slug in ROUND_GUIDANCE:
        prompt += "\n" + ROUND_GUIDANCE[problem.slug] + "\n"
        prompt += (
            "The provided Python environment includes SciPy 1.18.1, NumPy 2.5.3, "
            "OR-Tools 9.15.6755, HiGHS 1.15.1 and networkx 3.7. Use in-process solvers "
            "only, set solver thread limits to 1 or 2. Avoid names eval, "
            "exec, compile, os, sys, "
            "attributes load/save. Avoid I/O, prints, comments about specific "
            "instances, try to be compact. Return only the complete new Python file."
        ) + "\n"
    return prompt


def design_prompt(
    slug, base, index_in_phase, *, extended=False, parent=None, training=None
):
    """Return the design goal and initial prompt. Repairs reuse the same goal."""
    if slug == "fischetti1998":
        from orienteering import design

        instruction = design(
            index_in_phase, improving=parent is not None, extended=extended
        )
    elif parent:
        instruction = "Improve the complete algorithm, including logic or parameters."
    elif index_in_phase == 0:
        instruction = "Prioritize robust feasibility."
    else:
        instruction = (
            "Try an independent design using local improvement or decomposition."
        )
    goal = base + "\nDesign goal: " + instruction
    prompt = goal
    if parent:
        prompt += (
            "\nPreserve the working checks and input parsing in this parent. "
            f"Training results {json.dumps(training[parent['id']])}.\n{parent['code']}"
            "\nReturn the complete improved solver as Python code only."
        )
    return goal, prompt


def repair_prompt(goal, reply, error):
    return (
        goal
        + "\nRepair this previous response and retain the design goal.\n"
        + reply
        + "\nFailure: "
        + str(error)
        + "\nReturn a complete replacement as Python code only."
    )


def shortlist(
    population, training, direction, size=DEFAULT_SHORTLIST, *, families=None
):
    """Keep the baseline first and include each of the top training IDs once."""
    if type(size) is not int or size < 1:
        raise Rejected("Shortlist size must be a positive integer")
    if not population:
        raise Rejected("No feasible agent-generated seed")
    if any(key not in training for key in population):
        raise Rejected("Missing training results for a candidate")
    baseline = next(iter(population))
    reference = training[baseline]
    scores = {k: rank(training[k], reference, direction) for k in population}
    order = sorted(population, key=scores.get, reverse=True)
    keys = list(dict.fromkeys([baseline, *order[:size]]))
    # A speed tie-break on easy instances must not eliminate an entire
    # equally scoring strategy before the harder paired comparison.
    if families is not None and len(order) > size:
        represented = {families[k] for k in keys}
        cutoff = scores[order[size - 1]][0]
        for k in order[size:]:
            if scores[k][0] < cutoff - 1e-9:
                break
            family = families[k]
            if family not in represented:
                keys.append(k)
                represented.add(family)
    return keys


def selection_winner(selection, direction):
    """Rank successful candidates against the first survivor in evaluation order."""
    if not selection:
        raise Rejected("No shortlisted candidate passed selection")
    reference = next(iter(selection.values()))
    return max(selection, key=lambda k: rank(selection[k], reference, direction))


def public_average(first, repeat):
    """Average measurements before converting objectives to bounded ratios."""
    if not first or first.keys() != repeat.keys():
        raise VerificationUnavailable("Different public cases on repeat")
    rows = {}
    for case, a in first.items():
        b = repeat[case]
        if a["limit"] != b["limit"]:
            raise VerificationUnavailable("Different public time limits on repeat")
        rows[case] = {
            "objective": a["objective"] / 2 + b["objective"] / 2,
            "seconds": (a["seconds"] + b["seconds"]) / 2,
            "limit": a["limit"],
        }
    return rows


def select_candidate(population, training, direction, size, folder, evaluate, holdout):
    """Compare finalists on held-out cases or check repeatability on public data."""
    candidates = shortlist(population, training, direction, size)
    mode = "holdout" if holdout else "public_repeat"
    if not holdout and len(candidates) == 1:
        # The mandatory final public test is already a second run for a sole finalist.
        mode = "single_finalist"
    write_json(
        folder / "shortlist.json",
        {
            "baseline": next(iter(population)),
            "size": size,
            "candidates": candidates,
            "mode": mode,
        },
    )
    if mode == "single_finalist":
        return candidates[0]

    selection = {}
    rejected = {}
    split = "select" if holdout else "public_repeat"
    for key in candidates:
        try:
            selection[key] = evaluate(population[key]["code"], split, split + "-" + key)
        except VerificationUnavailable:
            raise
        except Rejected as error:
            rejected[key] = str(error)
    write_json(folder / "selection.json", selection)
    if rejected:
        write_json(folder / "selection-rejections.json", rejected)
    if not holdout:
        # Only include candidates that passed both runs. Never mix training
        # data into held-out selection.
        selection = {
            key: public_average(training[key], repeat)
            for key, repeat in selection.items()
        }
    return selection_winner(selection, direction)


def search(
    problem, tools, settings, folder, model, incumbent=None, study=None, history=None
):
    runner = tools._runner
    direction = problem.objective
    extended = model in MODELS
    sealed = bool(study and study.sealed)
    base = task(problem, extended=extended, generic=study is not None, anonymous=sealed)
    attempts = 0
    population = {}
    training = {}
    seen = set()
    seed = (
        study.calibration.seed if study and study.calibration else secrets.randbits(64)
    )
    write_json(
        folder / "job.json",
        {
            "model": model,
            "reasoning_effort": reasoning_effort(),
            "settings": settings,
            "case_seed": seed,
        },
    )
    if study:
        splits = study.prepare(adaptive_specification(problem, anonymous=sealed), seed)
    elif problem.slug == "fischetti1998":
        from orienteering import suites

        splits = suites(folder, seed, min(i.time_limit_s for i in problem.instances))
    elif problem.slug == "hoffman1993":
        from crew import suites

        splits = suites(folder, seed, min(i.time_limit_s for i in problem.instances))
        splits["train"] = [*problem.instances, *splits["train"]]
    else:
        # Published cases are development data. Never represent them as a blind suite.
        splits = {"train": problem.instances, "public_repeat": problem.instances}

    quick_check = None
    if not study and problem.slug == "nagy2015":
        from routing import paired_demand_cases

        # Reject bad moves before running the two long public cases. Keep
        # synthetic costs out of the public-repeat ranking.
        quick_check = replace(
            problem, instances=[paired_demand_cases(folder, problem)[0]]
        )

    def evaluate(code, split, label):
        if split == "train" and quick_check is not None:
            probe = Tools(
                Project(folder / ("probe-" + label), [], {}), quick_check, runner
            )
            verified_results(quick_check, probe.test(code), feedback=True)
        subset = replace(problem, instances=splits[split])
        trial = Tools(Project(folder / label, [], {}), subset, runner)
        if study:
            study.check_inputs(subset.instances)
        report = (
            trial.test(construction_test(code), add_data_loader=False)
            if split == "construction"
            else trial.test(code)
        )
        if study:
            study.check_inputs(subset.instances)
        rows = verified_results(
            subset,
            report,
            feedback=split in ("construction", "train"),
            specialized=not study,
        )
        if study:
            study.validator.verify(folder / label / "independent", subset, report)
            if study.sealed and split != "select":
                tournament.require_reserve(rows)
        return rows

    def generate(index_in_phase, parent=None):
        nonlocal attempts
        if study:
            family, goal, prompt = study.design(base, index_in_phase, parent, training)
        else:
            goal, prompt = design_prompt(
                problem.slug,
                base,
                index_in_phase,
                extended=extended,
                parent=parent,
                training=training,
            )
        reference = study.repair_reference() if study and not population else None
        parent_hash = (
            parent["id"] if parent else (reference["id"] if reference else None)
        )
        for repair in range(settings["repairs"] + 1):
            if (
                repair
                and sealed
                and incumbent
                and not (parent and parent.get("incumbent"))
                and study.calls == settings["max_calls"] - 1
                and settings["seeds"] + settings["iterations"] > 1
            ):
                # Leave the final request available for the independent branch.
                return
            index = attempts
            attempts += 1
            path = folder / f"attempt-{index}.json"
            phase = "evolve" if parent else "seed"
            if not parent and index_in_phase >= settings["seeds"]:
                phase = "recovery"
            event = {
                "model": model,
                "phase": phase,
                "repair": repair,
                "parent": parent_hash,
            }
            if study:
                event["family"] = family
                event["phase"] = (
                    "improve" if parent else ("repair" if reference else "explore")
                )
                if parent and parent.get("incumbent"):
                    event["phase"] = "incumbent"
            try:
                reply = study.ask(prompt) if study else request_proposal(model, prompt)
            except ModelUnavailable as error:
                write_json(path, {**event, "request_error": str(error)})
                if not error.retry or repair == settings["repairs"]:
                    raise
                # Retry the same prompt within this slot's existing call cap.
                continue
            event.update(prompt=prompt, reply=reply)
            try:
                code = model_source(reply)
                if study:
                    check_construction(code)
                key = digest(code.encode())
                event["source_sha256"] = key
                if study and key in study.failed_sources:
                    raise Rejected("Duplicate of a failed finalist")
                if key in seen:
                    raise Rejected("Duplicate candidate")
                seen.add(key)
                if study and previous_failures(
                    history or tools.project.runs_dir, {problem.slug: executable(code)}
                ):
                    raise Rejected("Known portal failure for this solver")
                if study:
                    stage = "construction"
                    event[stage] = evaluate(code, stage, f"construction-{index}")
                stage = "train"
                rows = evaluate(code, stage, f"train-{index}")
                event["training"] = rows
            except VerificationUnavailable as error:
                event["verification_error"] = str(error)
                raise
            except Rejected as error:
                event["rejection"] = str(error)
                event["diagnosis"] = diagnosis(error)
                prompt = repair_prompt(goal, reply, error)
                if study:
                    if isinstance(error, TrainingFailure):
                        event["training_failures"] = study.remember_failures(
                            error.failures, stage, family, code, splits[stage]
                        )
                        prompt += "\nFailed checks by stage: " + json.dumps(
                            event["training_failures"]
                        )
                    prompt += "\nFocus this repair on " + event["diagnosis"] + "."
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
                if study:
                    population[key]["family"] = family
                    if event["phase"] == "incumbent":
                        population[key]["incumbent_branch"] = True
                return
            finally:
                write_json(path, event)

    try:
        if study:
            study.allocate(generate, population, parent_for, incumbent)
        else:
            for i in range(settings["seeds"]):
                generate(i)
            islands = len(population) or 1
            iteration = 0
            for slot in range(settings["iterations"]):
                if not population:
                    # A failed first generation leaves no parent to improve.
                    # Spend the next existing slot on an independent design.
                    generate(settings["seeds"] + slot)
                    continue
                parent = parent_for(population, islands, iteration)
                generate(iteration, parent)
                iteration += 1
    except (BudgetStop, ModelUnavailable) as error:
        tools.log(str(error))
        filename = (
            "budget-stop.json" if isinstance(error, BudgetStop) else "model-stop.json"
        )
        stop = {"reason": str(error)}
        if isinstance(error, ProblemLimit):
            stop["scope"] = "problem"
        write_json(folder / filename, stop)
        if not population:
            raise
    if not population:
        if study:
            raise CandidateFailure("training", "No feasible agent-generated seed")
        raise Rejected("No feasible agent-generated seed")

    if study:
        keys = shortlist(
            population,
            training,
            direction,
            settings["shortlist"],
            families={k: p["family"] for k, p in population.items()},
        )
        keys.extend(
            k
            for k, item in population.items()
            if item.get("incumbent_branch") and k not in keys
        )
        try:
            code = study.select(
                {k: population[k]["code"] for k in keys}, incumbent, evaluate
            )
        except NoFinalist as exc:
            raise CandidateFailure("selection", exc) from exc
    else:
        winner = select_candidate(
            population,
            training,
            direction,
            settings.get("shortlist", DEFAULT_SHORTLIST),
            folder,
            evaluate,
            "select" in splits,
        )
        code = population[winner]["code"]
        if incumbent is not None and executable(code) != incumbent[0]:
            original, attempt = incumbent
            earlier = model_source(json.loads(attempt.read_bytes())["reply"])
            if executable(earlier) != original:
                raise Rejected("Incumbent changed during generation")
            cases = comparison_cases(problem, folder, seed)
            results = {}
            for candidate in (original, executable(code)):
                key = digest(candidate)
                results[key] = measure(
                    problem,
                    runner,
                    folder / "comparison" / key,
                    cases,
                    candidate,
                    tools.project.runs_dir,
                )
            selected, quality = choose(results, cases, direction)
            write_json(
                folder / "comparison.json",
                {
                    "incumbent": digest(original),
                    "challenger": digest(executable(code)),
                    "quality": quality,
                    "winner": selected,
                },
            )
            if selected == digest(original):
                code = earlier
    write_json(folder / "winner.json", {"source_sha256": digest(code.encode())})
    if "blind" in splits:
        try:
            blind = evaluate(code, "blind", "blind")
        except VerificationUnavailable:
            raise
        except Rejected as exc:
            raise CandidateFailure("blind", exc) from exc
        write_json(folder / "blind.json", blind)
    return code


def search_settings(slug, configured):
    """Apply only the requested problem's budget, leaving other searches unchanged."""
    settings = {"shortlist": DEFAULT_SHORTLIST, **configured}
    overrides = settings.pop("overrides", {})
    minima = {"seeds": 1, "repairs": 0, "iterations": 0, "shortlist": 1}
    if not isinstance(overrides, dict) or settings.keys() != minima.keys():
        raise Rejected("Invalid search budget")
    for budget in (settings, *overrides.values()):
        if not isinstance(budget, dict) or any(
            k not in minima or type(value) is not int or value < minima[k]
            for k, value in budget.items()
        ):
            raise Rejected("Invalid search budget")
    return settings | overrides.get(slug, {})


def find_algorithm(
    problem: Problem,
    tools: Tools,
    settings: dict,
    *,
    execution_image=None,
    history=None,
    recovery=None,
    calibration=None,
) -> None:
    require_environment(problem, tools)
    model = os.environ.get("FRONTIEROR_MODEL", "").strip()
    if not model or not os.environ.get("FRONTIEROR_MODEL_URL"):
        raise Rejected("Set FRONTIEROR_MODEL and FRONTIEROR_MODEL_URL explicitly")
    require_clean_text(model)
    settings = dict(settings)
    controller = settings.pop("controller", "adaptive")
    if calibration and (controller == "legacy" or recovery):
        raise Rejected("Calibration replay requires an interrupted adaptive search")
    if controller not in ("legacy", "adaptive", "openevolve"):
        raise Rejected("Unknown search controller")
    if controller == "legacy":
        settings = search_settings(problem.slug, settings)
    else:
        cap = settings.pop("max_calls", 10)
        patience = settings.pop("patience", 3)
        selection = settings.pop("selection", "paired")
        if (
            "overrides" in settings
            or selection not in ("paired", "sealed")
            or type(cap) is not int
            or cap < (1 if calibration else 4 + (selection == "sealed"))
            or type(patience) is not int
            or patience < 1
        ):
            raise Rejected("Invalid adaptive budget")
        settings = search_settings(problem.slug, settings)
        settings.update(controller=controller, max_calls=cap, patience=patience)
        if selection == "sealed":
            settings["selection"] = selection
    runner = tools._runner
    runner.setup()
    runner.setup_checker()
    fingerprint = context_hash(problem, runner.image)
    incumbent = None
    if (tools.algorithm_folder / "solve.py").exists():
        incumbent = checked_candidate(tools.project, problem, runner.image)
    folder = tools.runs_dir / "generation" / str(time.time_ns())
    folder.mkdir(mode=0o700, parents=True)
    tools.log(f"Generation record {folder}")
    study = None
    if controller != "legacy":
        study = Study(
            problem,
            execution_image or runner.image,
            folder,
            settings,
            lambda prompt: request_proposal(model, prompt),
            recovery=recovery,
            calibration=calibration,
            history=history or tools.project.runs_dir,
        )
    code = search(problem, tools, settings, folder, model, incumbent, study, history)
    failures = previous_failures(
        history or tools.project.runs_dir, {problem.slug: executable(code)}
    )
    if failures:
        raise Rejected("\n".join(failures))
    if incumbent is not None or study:
        cases = regression_cases(folder, problem)
        if cases:
            subset = replace(problem, instances=cases)
            test = Tools(Project(folder / "regression", [], {}), subset, runner)
            require_environment(subset, test)
            report = test.test(code)
            try:
                rows = verified_results(subset, report)
                if study and study.sealed:
                    tournament.require_reserve(rows)
            except VerificationUnavailable:
                raise
            except Rejected as exc:
                failure = CandidateFailure("regression", exc)
                if any(
                    "no feasible" in result.log.lower() for result in report.failures
                ):
                    failure.category = "feasibility"
                write_json(
                    folder / "regression-failure.json",
                    {
                        "category": failure.category,
                        "results": {r.instance: r.status for r in report.results},
                    },
                )
                raise failure from exc
            write_json(folder / "regression.json", rows)
    if incumbent is not None:
        if checked_candidate(tools.project, problem, runner.image) != incumbent:
            raise Rejected("Incumbent changed during generation")
        if executable(code) == incumbent[0]:
            stage = Tools(Project(folder / "final", [], {}), problem, runner)
            report = stage.test(code)
            retained = verified_results(problem, report)
            if study:
                if study.sealed:
                    tournament.require_reserve(retained)
                study.validator.verify(
                    folder / "final" / "independent", problem, report
                )
            write_json(folder / "retained.json", retained)
            tools.log("Retained previously verified solver and its original receipt")
            return
    validate_and_save(
        problem,
        tools,
        model,
        folder,
        code,
        fingerprint,
        study.validator if study else None,
        reserve=bool(study and study.sealed),
        incumbent=incumbent,
    )


def validate_and_save(
    problem,
    tools,
    model,
    folder,
    code,
    fingerprint,
    validator=None,
    *,
    reserve=False,
    incumbent=None,
):
    """Test the selected model response again before publishing it locally."""
    require_environment(problem, tools)
    runner = tools._runner
    if model_source(code) != code:
        raise Rejected("Winner must be the validated, unmodified source")
    # Use a fresh project for the final test so old candidate files can't be included.
    stage = Tools(Project(folder / "final", [], {}), problem, runner)
    report = stage.test(code)
    public = verified_results(problem, report)
    if reserve:
        tournament.require_reserve(public)
    if validator:
        validator.verify(folder / "final" / "independent", problem, report)
    saved = stage.save(code)
    source = executable(code)
    if saved.read_bytes() != source or fingerprint != context_hash(
        problem, runner.image
    ):
        raise Rejected("Inputs or loader changed during validation")
    # A concurrent search may have installed a solver during the final replay.
    with (tools.runs_dir / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = None
        if (tools.algorithm_folder / "solve.py").exists():
            current = checked_candidate(tools.project, problem, runner.image)
        if current != incumbent:
            raise Rejected("Incumbent changed before publication")
        publish(
            problem, tools, model, folder, code, fingerprint, public, saved, reserve
        )


def publish(problem, tools, model, folder, code, fingerprint, public, saved, sealed):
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
        "file_sha256": digest(executable(code)),
        "run": folder.name,
    }
    if sealed:
        receipt["selection_evidence"] = tournament.evidence(
            folder, receipt["source_sha256"]
        )
    write_json(folder / "verified.json", receipt)
    # Publish atomically. Keep the audit trail outside the algorithm folder.
    file = destination / "solve.py"
    saved.replace(file)
    write_json(tools.runs_dir / "verified.json", receipt)
    tools.log(f"Validated {len(public)} public cases. Saved {file}")


if __name__ == "__main__":
    import argparse

    from release import replay_responses

    parser = argparse.ArgumentParser(
        description="Rebuild a reviewed ZIP from frozen model responses offline."
    )
    parser.add_argument(
        "--replay",
        required=True,
        type=Path,
        help="Directory containing review.json and responses.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional new ZIP path. Never overwrites an existing file.",
    )
    args = parser.parse_args()
    payload = replay_responses(args.replay)
    original = args.replay / "submission.zip"
    if original.exists() and original.read_bytes() != payload:
        parser.error("Reconstruction differs from the saved archive")
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(payload)
    print(f"Reconstructed {len(payload)} bytes, SHA-256 {digest(payload)}")
