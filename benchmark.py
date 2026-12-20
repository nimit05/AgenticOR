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
from docker_replay import docker_runner, previous_failures
from policy import Rejected, context_hash, digest
from release import benchmark_folder, checked_source


def checkpoint(path, summary):
    temp = path.with_suffix(".tmp")
    harness.write_json(temp, summary)
    temp.replace(path)


def benchmark(root, slug=None, *, pilot=False, resume=None):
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
        run(root, base, settings, slug, pilot, resume is not None)


def used_calls(tools):
    return sum(
        json.loads(record.read_bytes())["calls"]
        for record in (tools.runs_dir / "generation").glob("*/usage.json")
    )


def run(root, base, settings, slug, pilot, resume):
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
    checkpoint(path, summary)
    for p in problems:
        tools = Tools(project, p, runner, print)
        completed = summary["completed"].get(p.slug)
        if completed is None:
            summary["active"] = p.slug
            checkpoint(path, summary)
            if tools.algorithm_folder.exists():
                raise Rejected("Unrecorded algorithm in isolated benchmark")
            remaining = settings.get("max_calls", 10) - used_calls(tools)
            if remaining < 4:
                raise Rejected(
                    "Insufficient remaining requests to restart this problem"
                )
            harness.find_algorithm(
                p,
                tools,
                settings | {"max_calls": remaining},
                execution_image=pinned.image,
                history=root.runs_dir,
            )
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
            "usage": {"calls": used_calls(tools), "cap": settings.get("max_calls", 10)},
        }
        if completed is not None:
            if record != completed:
                raise Rejected("Previously verified result changed")
            print("Verified checkpoint", p.slug, flush=True)
            continue
        summary["completed"][p.slug] = record
        checkpoint(path, summary)
        if (job / "budget-stop.json").exists() or (job / "model-stop.json").exists():
            raise Rejected("Request stop recorded. No additional problem will start.")
    summary.pop("active", None)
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
    args = parser.parse_args()
    root = load_project()
    load_env(root.root)
    benchmark(root, args.problem, pilot=args.pilot, resume=args.resume)
