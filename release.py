"""Prepare a local Main-track archive. No upload operation is provided."""

import argparse
import io
import json
import math
import tempfile
import time
import zipfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
from frontieror.api import api
from frontieror.checks import is_objective
from frontieror.config import Project, load_env, load_project
from frontieror.constants import DEFAULT_API_URL, IMAGE, MAX_ARCHIVE_BYTES
from frontieror.data import download_data, load_image, load_problems
from frontieror.tools import Tools

import tournament
from docker_replay import (
    archive_sources,
    check_probe,
    docker_runner,
    previous_failures,
    regression_cases,
)
from policy import (
    Rejected,
    context_hash,
    digest,
    executable,
    model_source,
    require_environment,
    validate_slug,
    verified_results,
)


def round_status(me):
    team = me.get("team") or {}
    stage = me.get("stage") or {}
    current = me.get("round") or {}
    if (
        team.get("track") != "main"
        or stage.get("status") != "active"
        or current.get("status") != "open"
    ):
        raise Rejected("An active Main-track team and open round are required")
    now = datetime.now(UTC)
    if (
        not datetime.fromisoformat(current["start_date"])
        <= now
        < datetime.fromisoformat(current["end_date"])
    ):
        raise Rejected("Outside the submission window")
    remaining = me.get("submissions_left_today")
    if type(remaining) is not int or remaining < 1:
        raise Rejected("No confirmed team submissions remaining today")
    return team["id"], stage["id"], current["number"], current["end_date"]


def checked_source(project, problem, image):
    return checked_candidate(project, problem, image)[0]


def checked_candidate(project, problem, image):
    """Cross-check current bytes with the model reply, verification record and live problem."""
    slug = problem.slug
    validate_slug(slug)
    folder = project.algorithms_dir / slug
    path = folder / "solve.py"
    if (
        folder.is_symlink()
        or project.algorithms_dir.is_symlink()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_nlink != 1
        or list(folder.iterdir()) != [path]
    ):
        raise Rejected(f"{slug} must contain one regular solve.py")
    logs = project.runs_dir / slug
    receipt = json.loads((logs / "verified.json").read_bytes())
    run = receipt["run"]
    if not run.isdecimal():
        raise Rejected("Invalid generation record")
    records = logs / "generation" / run
    source = path.read_bytes()
    if (
        receipt != json.loads((records / "verified.json").read_bytes())
        or receipt["slug"] != slug
        or receipt["context"] != context_hash(problem, image)
        or set(receipt["public"]) != {case.name for case in problem.instances}
        or receipt["file_sha256"] != digest(source)
    ):
        raise Rejected(
            f"{slug} changed since validation. Regenerate through the workflow."
        )
    if "selection_evidence" in receipt and receipt[
        "selection_evidence"
    ] != tournament.evidence(records, receipt["source_sha256"]):
        raise Rejected(f"{slug} selection evidence changed")
    for attempt in records.glob("attempt-*.json"):
        event = json.loads(attempt.read_bytes())
        if (
            event.get("training")
            and event["source_sha256"] == receipt["source_sha256"]
            and event["model"] == receipt["model"]
        ):
            if "origin" in event:
                for entry in event["origin"].values():
                    path = (project.runs_dir / entry["path"]).resolve()
                    if (
                        not path.is_relative_to(project.runs_dir.resolve())
                        or digest(path.read_bytes()) != entry["sha256"]
                    ):
                        raise Rejected(f"{slug} source evidence changed")
            code = model_source(event["reply"])
            if (
                digest(code.encode()) == receipt["source_sha256"]
                and executable(code) == source
            ):
                return source, attempt
    raise Rejected(f"{slug} has no matching accepted model output")


def build_archive(sources):
    if (
        not sources
        or len(sources) > 10_000
        or sum(map(len, sources.values())) > 256 * 1024**2
    ):
        raise Rejected("Empty or oversized archive contents")
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for slug, source in sorted(sources.items()):
            validate_slug(slug)
            archive.writestr(
                zipfile.ZipInfo(f"{slug}/solve.py"),
                source,
                compress_type=zipfile.ZIP_DEFLATED,
            )
    payload = data.getvalue()
    # Bound the entire multipart body for the documented API fields as well as the ZIP.
    request = httpx.Request(
        "POST",
        DEFAULT_API_URL + "/api/v1/main/submissions",
        files={"file": ("submission.zip", payload, "application/zip")},
        data={"docker_image": IMAGE},
    )
    if len(request.read()) > MAX_ARCHIVE_BYTES:
        raise Rejected("Upload including multipart fields exceeds 4 MB")
    return payload


def replay_responses(folder):
    """Reconstruct the archive in memory, independently of algorithms/ and runs/."""
    review = json.loads((folder / "review.json").read_bytes())
    frozen = (folder / "responses.json").read_bytes()
    if digest(frozen) != review["responses_sha256"]:
        raise Rejected("Saved model response bundle changed")
    responses = json.loads(frozen)
    if responses.keys() != review["files"].keys():
        raise Rejected("Response bundle does not cover the reviewed solvers")
    sources = {}
    for slug, item in responses.items():
        validate_slug(slug)
        code = model_source(item["reply"])
        source = executable(code)
        if (
            digest(code.encode()) != item["source_sha256"]
            or digest(source) != review["files"][slug]
            or item["run"] != review["generation"][slug]
        ):
            raise Rejected(f"Reconstruction failed for {slug}")
        sources[slug] = source
    payload = build_archive(sources)
    if digest(payload) != review["sha256"]:
        raise Rejected("Reconstructed archive does not match review")
    return payload


def audit_case(replay, slug, case, source, before, after):
    """Check the saved result against the replayed input, executable and checker."""
    validate_slug(case.name)
    directory = Path(case.name) / "runs" / slug / "candidate-1" / case.name
    output = replay / directory
    if (
        after["status"] != "ok"
        or after["checked"] is not True
        or after["error"] is not None
        or after["input_sha256"] != digest(case.path.read_bytes())
        or after["log"] != str(directory / "log.txt")
        or not (output / "log.txt").is_file()
        or (output.parent / "algorithm/solve.py").read_bytes() != source
    ):
        raise Rejected(f"Replay evidence mismatch for {slug}/{case.name}")
    for row in (before, after):
        if (
            row["limit"] != case.time_limit_s
            or not is_objective(row["seconds"])
            or not 0 <= row["seconds"] < case.time_limit_s
            or not is_objective(row["objective"])
        ):
            raise Rejected(f"Invalid measurement for {slug}/{case.name}")
    verdict = json.loads((output / "result.json").read_bytes())
    solution = json.loads((output / "solution.json").read_bytes())
    if verdict.get("feasible") is not True or not all(
        is_objective(v)
        and math.isclose(v, after["objective"], rel_tol=1e-9, abs_tol=1e-8)
        for v in (
            verdict.get("computed_objective_value"),
            solution.get("objective_value"),
        )
    ):
        raise Rejected(f"Checker evidence mismatch for {slug}/{case.name}")


def audit_replay(root, folder, replay):
    """Return only the original bytes of a complete release with matching Docker evidence."""
    review = json.loads((folder / "review.json").read_bytes())
    report = json.loads((replay / "report.json").read_bytes())
    payload = (folder / "submission.zip").read_bytes()
    if (
        review["missing"] != []
        or review["image"] != IMAGE
        or report["passed"] is not True
        or report["previous_failures"] != []
        or report["archive_sha256"] != digest(payload)
        or replay_responses(folder) != payload
        or report["environment"] != review["environment"]
    ):
        raise Rejected("Incomplete release or mismatched Docker replay")
    project = root
    if review["benchmark"] is not None:
        project, completed = benchmark_project(root, review["benchmark"])
        if review["files"] != {slug: row["sha256"] for slug, row in completed.items()}:
            raise Rejected("Benchmark selection changed")
    snapshot = Project(replay, [], {})
    problems = load_problems(snapshot)
    image = load_image(snapshot)
    env = report["environment"]
    check_probe(env["solver"], "3.14", image.requirements_lock)
    check_probe(env["checker"], "3.12")
    sources = archive_sources(payload, problems)
    if (
        image.id != IMAGE
        or env["solver"]["ref"] != image.pull
        or env["checker"]["ref"] != image.checker_pull
        or report["problems"].keys() != sources.keys()
        or review["checks"].keys() != sources.keys()
        or previous_failures(root.runs_dir, sources)
    ):
        raise Rejected("Inconsistent problem coverage, image or prior failure")
    with tempfile.TemporaryDirectory() as scratch:
        for problem in problems:
            slug = problem.slug
            row = report["problems"][slug]
            source = sources[slug]
            if (
                row["sha256"] != digest(source)
                or row["context"] != context_hash(problem, image)
                or checked_source(project, problem, image) != source
            ):
                raise Rejected(f"Source or context changed for {slug}")
            extra = regression_cases(Path(scratch), problem)
            for group, cases, first in (
                ("public", problem.instances, review["checks"][slug]),
                ("stress", extra, review["stress"].get(slug, {})),
            ):
                names = {case.name for case in cases}
                if first.keys() != names or row[group].keys() != names:
                    raise Rejected(f"Incomplete {group} checks for {slug}")
                for case in cases:
                    audit_case(
                        replay,
                        slug,
                        case,
                        source,
                        first[case.name],
                        row[group][case.name],
                    )
    return payload


def benchmark_folder(root, run):
    if not run.isascii() or not run.isdecimal():
        raise Rejected("Use a numeric benchmark directory ID")
    folder = root.runs_dir / "benchmarks" / run
    if folder.is_symlink() or not folder.resolve().is_relative_to(
        root.runs_dir.resolve()
    ):
        raise Rejected("Unexpected benchmark location")
    return folder


def benchmark_project(root, run):
    """Resolve a complete isolated run without changing the working algorithms."""
    folder = benchmark_folder(root, run)
    summary = json.loads((folder / "report.json").read_bytes())
    if (
        summary.get("passed") is not True
        or summary.get("failed")
        or summary.get("scope") != "all"
        or summary.get("pilot") is not False
        or not summary.get("requested")
        or set(summary["requested"]) != summary["completed"].keys()
    ):
        raise Rejected("A complete non-pilot benchmark is required")
    return Project(folder, [], {}), summary["completed"]


def prepare(project, acknowledge_missing, *, benchmark=None):
    if project.requirements or api.base_url != DEFAULT_API_URL:
        raise Rejected("Use the official portal and image without extra dependencies")
    history = project.runs_dir
    expected = None
    if benchmark is not None:
        project, expected = benchmark_project(project, benchmark)
        acknowledge_missing = False
    if not project.algorithms_dir.is_dir() or not any(project.algorithms_dir.iterdir()):
        raise Rejected("No generated algorithms to review")
    first = round_status(api.me())
    # Colima shares the project's runs/ directory with the Docker VM.
    project.runs_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=project.runs_dir) as scratch:
        fresh = Project(Path(scratch), [], {})
        problems = download_data(fresh)
        image = load_image(fresh)
        present = {p.name for p in project.algorithms_dir.iterdir()}
        active = {p.slug for p in problems}
        missing = sorted(active - present)
        if present - active:
            raise Rejected(
                f"Unexpected entries outside this round: {sorted(present - active)}"
            )
        if missing and not acknowledge_missing:
            raise Rejected(
                f"Missing problems score zero: {missing}. Review before --acknowledge-missing."
            )
        sources = {
            p.slug: checked_source(project, p, image)
            for p in problems
            if p.slug in present
        }
        if expected is not None and {s: digest(v) for s, v in sources.items()} != {
            s: r["sha256"] for s, r in expected.items()
        }:
            raise Rejected("Benchmark solver selection changed")
        failures = previous_failures(history, sources)
        if failures:
            raise Rejected("\n".join(failures))
        runner, environment = docker_runner(fresh, image)
        checks = {}
        stress = {}
        responses = {}
        for problem in sorted(problems, key=lambda p: p.slug != "hoffman1993"):
            if problem.slug not in present:
                continue
            tools = Tools(fresh, problem, runner)
            require_environment(problem, tools)
            source = sources[problem.slug]
            report = tools.test(source.decode(), add_data_loader=False)
            checks[problem.slug] = verified_results(problem, report)
            cases = regression_cases(fresh.root, problem)
            if cases:
                extra = replace(problem, instances=cases)
                trial = Tools(Project(fresh.root / "stress", [], {}), extra, runner)
                require_environment(extra, trial)
                stress[problem.slug] = verified_results(
                    extra,
                    trial.test(source.decode(), add_data_loader=False),
                    feedback=True,
                )
            final, path = checked_candidate(project, problem, image)
            if final != source:
                raise Rejected("Candidate changed during release tests")
            event = json.loads(path.read_bytes())
            responses[problem.slug] = {
                "run": path.parent.name,
                "model": event["model"],
                "source_sha256": event["source_sha256"],
                "origin": event.get("origin", {}),
                "attempt": str(path.relative_to(history)),
                "reply": event["reply"],
            }
        archive = build_archive(sources)
    last = api.me()
    if round_status(last) != first:
        raise Rejected("Team or round changed during release tests")
    destination = history / "releases" / str(time.time_ns())
    destination.mkdir(mode=0o700, parents=True)
    frozen = json.dumps(responses, indent=2).encode()
    (destination / "responses.json").write_bytes(frozen)
    manifest = {
        "image": IMAGE,
        "environment": environment,
        "stress": stress,
        "round": first[2],
        "closes": first[3],
        "remaining": last["submissions_left_today"],
        "missing": missing,
        "sha256": digest(archive),
        "files": {k: digest(v) for k, v in sources.items()},
        "benchmark": benchmark,
        "generation": {slug: item["run"] for slug, item in responses.items()},
        "responses_sha256": digest(frozen),
        "checks": checks,
    }
    (destination / "review.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if replay_responses(destination) != archive:
        raise Rejected("Saved responses did not reproduce the reviewed archive")
    (destination / "submission.zip").write_bytes(archive)
    print(
        f"Local archive for team review only: {destination}. Missing problems: {missing}. No upload."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--acknowledge-missing", action="store_true")
    inputs.add_argument(
        "--benchmark", help="Complete non-pilot benchmark ID under runs/benchmarks"
    )
    args = parser.parse_args()
    project = load_project()
    load_env(project.root)
    try:
        prepare(project, args.acknowledge_missing, benchmark=args.benchmark)
    except (Rejected, FileNotFoundError) as error:
        parser.error(str(error))
