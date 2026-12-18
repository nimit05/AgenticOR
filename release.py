"""Prepare a local Main-track archive. No upload operation is provided."""

import argparse
import io
import json
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
from frontieror.api import api
from frontieror.config import Project, load_env, load_project
from frontieror.constants import DEFAULT_API_URL, IMAGE, MAX_ARCHIVE_BYTES
from frontieror.data import download_data, load_image
from frontieror.testing import Runner
from frontieror.tools import Tools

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
    for attempt in records.glob("attempt-*.json"):
        event = json.loads(attempt.read_bytes())
        if (
            event.get("training")
            and event["source_sha256"] == receipt["source_sha256"]
            and event["model"] == receipt["model"]
        ):
            code = model_source(event["reply"])
            if (
                digest(code.encode()) == receipt["source_sha256"]
                and executable(code) == source
            ):
                return source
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


def prepare(project, acknowledge_missing):
    if project.requirements or api.base_url != DEFAULT_API_URL:
        raise Rejected("Use the official portal and image without extra dependencies")
    if not project.algorithms_dir.is_dir() or not any(project.algorithms_dir.iterdir()):
        raise Rejected("No generated algorithms to review")
    first = round_status(api.me())
    with tempfile.TemporaryDirectory() as scratch:
        fresh = Project(Path(scratch), [], {})
        problems = download_data(fresh)
        image = load_image(fresh)
        runner = Runner(fresh, image, docker=True)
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
        sources = {}
        checks = {}
        for problem in problems:
            if problem.slug not in present:
                continue
            tools = Tools(fresh, problem, runner)
            require_environment(problem, tools)
            source = checked_source(project, problem, image)
            report = tools.test(source.decode(), add_data_loader=False)
            checks[problem.slug] = verified_results(problem, report)
            if checked_source(project, problem, image) != source:
                raise Rejected("Candidate changed during release tests")
            sources[problem.slug] = source
        archive = build_archive(sources)
    last = api.me()
    if round_status(last) != first:
        raise Rejected("Team or round changed during release tests")
    destination = project.runs_dir / "releases" / str(time.time_ns())
    destination.mkdir(mode=0o700, parents=True)
    manifest = {
        "image": IMAGE,
        "round": first[2],
        "closes": first[3],
        "remaining": last["submissions_left_today"],
        "missing": missing,
        "sha256": digest(archive),
        "files": {k: digest(v) for k, v in sources.items()},
        "checks": checks,
    }
    (destination / "review.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (destination / "submission.zip").write_bytes(archive)
    print(
        f"Local archive for team review only: {destination}. Missing problems: {missing}. No upload."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acknowledge-missing", action="store_true")
    args = parser.parse_args()
    project = load_project()
    load_env(project.root)
    try:
        prepare(project, args.acknowledge_missing)
    except (Rejected, FileNotFoundError) as error:
        parser.error(str(error))
