"""Cold-start evaluation with metered Astra in an isolated project. Never uploads."""

import argparse
import fcntl
import json
import os
import time
from types import SimpleNamespace

from frontieror.api import api
from frontieror.config import Project, load_env, load_project
from frontieror.constants import DEFAULT_API_URL
from frontieror.data import download_data, load_image
from frontieror.tools import Tools

import harness
from adaptive import ProblemLimit
from docker_replay import docker_runner, previous_failures
from policy import Rejected, context_hash, digest
from release import benchmark_folder, checked_source


def checkpoint(path, summary):
    temp = path.with_suffix(".tmp")
    harness.write_json(temp, summary)
    temp.replace(path)


def benchmark(
    root,
    slug=None,
    *,
    pilot=False,
    resume=None,
    recover=False,
    until=None,
    keep_going=False,
):
    if (recover or until or keep_going) and (slug or pilot):
        raise Rejected(
            "Recovery, checkpoints and continued evaluation require a full benchmark"
        )
    if resume is not None and (pilot or slug):
        raise Rejected("Resume only a full benchmark")
    if pilot and not slug:
        raise Rejected("Choose one problem for the pilot")
    if root.requirements or api.base_url != DEFAULT_API_URL:
        raise Rejected("Expected the official API and no extra packages")
    if os.environ.get("FRONTIEROR_MODEL") != "gpt-6.3-astra" or not os.environ.get(
        "FRONTIEROR_MODEL_KEY"
    ):
        raise Rejected("Load the metered Astra controller environment")
    settings = dict(root.agent)
    if settings.pop("entry") != "harness:find_algorithm" or settings.get(
        "controller"
    ) not in ("adaptive", "openevolve"):
        raise Rejected("Use the generic generation entry point")
    if pilot:
        settings.update(seeds=2, iterations=1, max_calls=min(8, settings["max_calls"]))
    if resume is None:
        base = root.runs_dir / "benchmarks" / str(time.time_ns())
        base.mkdir(mode=0o700, parents=True)
    else:
        base = benchmark_folder(root, resume)
    with (base / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Rejected("Benchmark already running") from None
        run(
            root,
            base,
            settings,
            slug,
            pilot,
            resume is not None,
            recover,
            until,
            keep_going,
        )


def used_calls(tools):
    return sum(
        json.loads(record.read_bytes())["calls"]
        for record in (tools.runs_dir / "generation").glob("*/usage.json")
    )


def previous_failure(tools):
    """Only recover explicit solver failures, never a missing checker or interrupted run."""
    jobs = sorted((tools.runs_dir / "generation").glob("[0-9]*"))
    if not jobs:
        return None
    job = jobs[-1]
    if any(
        (job / name).exists()
        for name in ("model-stop.json", "budget-stop.json", "verified.json")
    ):
        return None
    failure = job / "candidate-failure.json"
    if failure.exists():
        return json.loads(failure.read_bytes())
    # Before structured failure records, completed regression batches kept one
    # checker result or explicit solver traceback per case. Reject incomplete evidence.
    if not all((job / name).is_file() for name in ("winner.json", "blind.json")):
        return None
    results = job / "regression" / "runs" / tools.problem.slug / "candidate-1"
    cases = list(job.glob("stress-*.json"))
    if (
        not cases
        or not results.is_dir()
        or {p.stem for p in cases}
        != {p.name for p in results.iterdir() if p.is_dir() and p.name != "algorithm"}
    ):
        return None
    failed = False
    for case in cases:
        directory = results / case.stem
        verdict = directory / "result.json"
        log = directory / "log.txt"
        if (
            verdict.is_file()
            and json.loads(verdict.read_bytes()).get("feasible") is True
        ):
            continue
        if not log.is_file() or "ValueError: No feasible" not in log.read_text():
            return None
        failed = True
    if failed:
        return {"stage": "regression", "category": "feasibility", "run": job.name}
    return None


def allowance(tools, settings):
    record = tools.runs_dir / "recovery.json"
    cap = settings.get("max_calls", 10)
    if not record.exists():
        return cap, None
    data = json.loads(record.read_bytes())
    before = data["prior_calls"]
    if (
        type(before) is not int
        or not 0 < before <= cap
        or before > used_calls(tools)
        or data["extra_cap"] != cap
        or data["category"]
        not in {
            "runtime",
            "execution",
            "feasibility",
            "objective",
            "serialization",
            "robustness",
            "source",
        }
    ):
        raise Rejected("Invalid recovery record")
    return before + cap, data["category"]


def request_stopped(job, keep_going):
    if (job / "model-stop.json").exists():
        return True
    stop = job / "budget-stop.json"
    return stop.exists() and (
        not keep_going or json.loads(stop.read_bytes()).get("scope") != "problem"
    )


def generate(tools, p, settings, pinned, history, recover):
    while True:
        cap, category = allowance(tools, settings)
        failure = previous_failure(tools)
        if failure:
            if not recover or category is not None:
                error = harness.CandidateFailure(
                    failure["stage"],
                    "Candidate failed. A fresh, bounded recovery is required or already spent.",
                )
                error.category = failure["category"]
                raise error
            checkpoint(
                tools.runs_dir / "recovery.json",
                {
                    **failure,
                    "prior_calls": used_calls(tools),
                    "extra_cap": settings.get("max_calls", 10),
                },
            )
            cap, category = allowance(tools, settings)
            print("Starting independent recovery", p.slug, category, flush=True)
        remaining = cap - used_calls(tools)
        if remaining < 4:
            raise ProblemLimit(
                "Insufficient remaining requests to restart this problem"
            )
        try:
            harness.find_algorithm(
                p,
                tools,
                settings | {"max_calls": remaining},
                execution_image=pinned.image,
                history=history,
                recovery=category,
            )
            return
        except harness.CandidateFailure as exc:
            job = max((tools.runs_dir / "generation").glob("[0-9]*"))
            if request_stopped(job, keep_going=True):
                raise Rejected("Request stop recorded during failed search") from exc
            checkpoint(
                job / "candidate-failure.json",
                {
                    "stage": exc.stage,
                    "run": job.name,
                    "category": exc.category
                    if exc.stage == "regression"
                    else "robustness",
                },
            )
            if not recover or category or not previous_failure(tools):
                raise


def run(
    root,
    base,
    settings,
    slug,
    pilot,
    resume,
    recover=False,
    until=None,
    keep_going=False,
):
    print("Benchmark", base, flush=True)
    project = Project(base, [], {})
    path = base / "report.json"
    if resume:
        prior = json.loads(path.read_bytes())
        if prior.get("passed") is not False or prior.get("scope") != "all":
            raise Rejected("Resume only an unfinished full benchmark")
    data = (
        Project(base / ("refresh-" + str(time.time_ns())), [], {})
        if resume
        else project
    )
    problems = download_data(data, log=lambda _: None)
    if slug:
        problems = [p for p in problems if p.slug == slug]
    if not problems:
        raise Rejected("No matching problems in this round")
    if until and until not in {p.slug for p in problems}:
        raise Rejected("Unknown stopping problem")
    image = load_image(data)
    pinned, env = docker_runner(project, image)
    # Receipts bind to the official image metadata. Use the probed immutable
    # image IDs for all execution, including both auxiliary programs.
    runner = SimpleNamespace(
        docker=True,
        image=image,
        setup=pinned.setup,
        setup_checker=pinned.setup_checker,
        run=pinned.run,
    )
    summary = {
        "scope": "problem" if slug else "all",
        "reasoning_effort": harness.reasoning_effort(),
        "settings": settings,
        "contexts": {p.slug: context_hash(p, image) for p in problems},
        "environment": env,
        "pilot": pilot,
        "requested": [p.slug for p in problems],
        "completed": {},
        "passed": False,
    }
    if resume:
        if any(prior.get(k) != v for k, v in summary.items() if k != "completed"):
            raise Rejected("Benchmark settings, data or environment changed")
        summary["completed"] = prior["completed"]
        if not summary["completed"].keys() <= set(summary["requested"]):
            raise Rejected("Unexpected completed problem")
    summary["failed"] = prior.get("failed", {}) if resume else {}
    if (
        not summary["failed"].keys()
        <= set(summary["requested"]) - summary["completed"].keys()
    ):
        raise Rejected("Inconsistent failed problem records")
    checkpoint(path, summary)
    for p in problems:
        tools = Tools(project, p, runner, print)
        completed = summary["completed"].get(p.slug)
        if completed is None:
            summary["active"] = p.slug
            checkpoint(path, summary)
            if tools.algorithm_folder.exists():
                raise Rejected("Unrecorded algorithm in isolated benchmark")
            try:
                generate(tools, p, settings, pinned, root.runs_dir, recover)
            except (harness.CandidateFailure, ProblemLimit) as exc:
                summary["failed"][p.slug] = (
                    {"stage": exc.stage, "category": exc.category}
                    if isinstance(exc, harness.CandidateFailure)
                    else {"stage": "requests", "category": "problem cap"}
                )
                summary.pop("active", None)
                checkpoint(path, summary)
                if not keep_going or p.slug == until:
                    raise
                print("Unresolved", p.slug, summary["failed"][p.slug], flush=True)
                continue
        source = checked_source(project, p, image)
        if previous_failures(root.runs_dir, {p.slug: source}):
            raise Rejected("Prior portal failure")
        receipt = json.loads((tools.runs_dir / "verified.json").read_bytes())
        job = tools.runs_dir / "generation" / receipt["run"]
        record = {
            "sha256": digest(source),
            "run": receipt["run"],
            "public": receipt["public"],
            "blind": json.loads((job / "blind.json").read_bytes()),
            "usage": {"calls": used_calls(tools), "cap": allowance(tools, settings)[0]},
        }
        if completed is not None:
            if record != completed:
                raise Rejected("Previously verified result changed")
            print("Verified checkpoint", p.slug, flush=True)
            if p.slug == until:
                return
            continue
        summary["completed"][p.slug] = record
        summary["failed"].pop(p.slug, None)
        summary.pop("active", None)
        checkpoint(path, summary)
        if p.slug == until and len(summary["completed"]) < len(problems):
            print("Stopped at verified checkpoint", p.slug, flush=True)
            return
        if request_stopped(job, keep_going):
            raise Rejected("Request stop recorded. No additional problem will start.")
    summary.pop("active", None)
    if summary["failed"] or len(summary["completed"]) != len(problems):
        raise Rejected(
            "Benchmark incomplete. Unresolved problems: " + ", ".join(summary["failed"])
        )
    summary["passed"] = True
    checkpoint(path, summary)
    print("Completed", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--problem")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--resume", help="Unfinished full benchmark ID")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Allow one new search after a confirmed failed finalist",
    )
    parser.add_argument("--until", help="Pause after verifying this problem")
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Development only. Continue other problems after a confirmed solver failure or local call cap.",
    )
    args = parser.parse_args()
    root = load_project()
    load_env(root.root)
    benchmark(
        root,
        args.problem,
        pilot=args.pilot,
        resume=args.resume,
        recover=args.recover,
        until=args.until,
        keep_going=args.keep_going,
    )
