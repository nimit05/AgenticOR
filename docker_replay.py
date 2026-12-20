"""Replay an existing competition ZIP in Docker. Never uploads or generates a solver."""

import argparse
import io
import json
import shutil
import subprocess
import time
import zipfile
from dataclasses import replace
from pathlib import Path

from frontieror.api import api
from frontieror.config import Project, load_env, load_project
from frontieror.constants import DEFAULT_API_URL, MAX_ARCHIVE_BYTES
from frontieror.data import download_data, load_image, load_problems
from frontieror.environment import docker_run
from frontieror.run import SANDBOX_LIMITS
from frontieror.testing import Runner
from frontieror.tools import Tools

import crew
import routing
from policy import Rejected, context_hash, digest, require_environment, verified_results

# Run this probe in each image using the starter's actual restrictions. Check the
# installed distributions, not just the text of the requirements lock.
PROBE = """
import importlib.metadata as meta, json, os, platform, resource, sys
from pathlib import Path
cg = Path('/sys/fs/cgroup')
quota, period = (cg / 'cpu.max').read_text().split()
versions = {}
for line in Path('/opt/python-base/requirements.lock').read_text().splitlines():
    line = line.split('#')[0].strip()
    if line:
        key, expected = line.split('==')
        versions[key] = meta.version(key)
        if versions[key] != expected:
            sys.exit(f'{key} differs from image lock')
print(json.dumps(dict(
    python=platform.python_version(), machine=platform.machine(), uid=os.getuid(),
    cpus=int(quota)/int(period), memory=int((cg/'memory.max').read_text()),
    swap=int((cg/'memory.swap.max').read_text()), pids=int((cg/'pids.max').read_text()),
    nofile=resource.getrlimit(resource.RLIMIT_NOFILE)[0],
    interfaces=sorted(os.listdir('/sys/class/net')),
    read_only=bool(os.statvfs('/').f_flag & os.ST_RDONLY),
    tmp_bytes=os.statvfs('/tmp').f_blocks * os.statvfs('/tmp').f_frsize,
    packages=versions
)))
"""


def check_probe(info, version, lock=None):
    limits = {
        "machine": "x86_64",
        "cpus": 2,
        "memory": 4 * 1024**3,
        "swap": 0,
        "pids": 256,
        "nofile": 1024,
        "interfaces": ["lo"],
        "read_only": True,
        "tmp_bytes": 64 * 1024**2,
    }
    for key, expected in limits.items():
        if info[key] != expected:
            raise Rejected(f"Docker {key} is {info[key]!r}, expected {expected!r}")
    if info["uid"] == 0 or not info["python"].startswith(version + "."):
        raise Rejected("Expected an unprivileged user and Python " + version)
    if lock is not None:
        expected = dict(
            line.split("==")
            for line in lock.splitlines()
            if "==" in line and not line.lstrip().startswith("#")
        )
        if info["packages"] != expected or not expected:
            raise Rejected("Installed packages differ from the published solver lock")


def docker_runner(project, image):
    """Resolve both images once so a changed tag cannot affect a later test."""
    if (
        project.requirements
        or image.id != "python-3.14"
        or not image.pull
        or not image.checker_pull
    ):
        raise Rejected(
            "Both published images and an empty extra package list are required"
        )
    env = {}
    for role, ref, version in [
        ("solver", image.pull, "3.14"),
        ("checker", image.checker_pull, "3.12"),
    ]:
        subprocess.run(
            ["docker", "pull", "--quiet", "--platform", "linux/amd64", ref], check=True
        )
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", ref], text=True
        ).strip()
        command = docker_run(
            image_id,
            ["python", "-c", PROBE],
            options=["--pull", "never", *SANDBOX_LIMITS],
        )
        info = json.loads(subprocess.check_output(command, text=True, timeout=60))
        check_probe(
            info, version, image.requirements_lock if role == "solver" else None
        )
        env[role] = dict(ref=ref, id=image_id, **info)
        print(role, info["python"], info["machine"], image_id, flush=True)
    pinned = replace(image, pull=env["solver"]["id"], checker_pull=env["checker"]["id"])
    return Runner(project, pinned, docker=True), env


def archive_sources(payload, problems):
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise Rejected("Archive too large")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = sorted(p.slug + "/solve.py" for p in problems)
        if not names or len(set(names)) != len(names) or sorted(z.namelist()) != names:
            raise Rejected("Expected exactly one solve.py for every downloaded problem")
        if any(i.file_size > 256_000 for i in z.infolist()):
            raise Rejected("Oversized generated program")
        return {p.slug: z.read(p.slug + "/solve.py") for p in problems}


def previous_failures(runs, sources):
    """Match exact solver files against the team's saved, completed portal results."""
    hashes = {slug: digest(src) for slug, src in sources.items()}
    failures = []
    for path in runs.rglob("submission-result.json"):
        review = path.with_name("review.json")
        receipt = path.with_name("submission.json")
        if not review.is_file() or not receipt.is_file():
            continue
        result = json.loads(path.read_bytes())
        if result.get("status") != "completed":
            continue
        if result["id"] != json.loads(receipt.read_bytes())["id"]:
            raise Rejected(f"Mismatched submission receipt in {path.parent}")
        manifest = json.loads(review.read_bytes())
        files = manifest.get("files", {})
        for slug, item in manifest.get("problems", {}).items():
            files[slug] = item["file_sha256"]
        for problem in result["problems"]:
            slug = problem["slug"]
            if slug not in hashes or hashes[slug] != files.get(slug):
                continue
            for case in problem["instances"]:
                if case["error"]:
                    failures.append(
                        f"{slug}/{case['name']} failed in {result['id']}: {case['error']}"
                    )
    return failures


def regression_cases(folder, problem):
    """Use the same extra cases for release preparation and exact ZIP replay."""
    if problem.slug == "hoffman1993":
        cases = crew.regression_cases(
            folder, min(i.time_limit_s for i in problem.instances)
        )
        expected = 7
    elif problem.slug == "nagy2015":
        cases = routing.paired_demand_cases(folder, problem)
        expected = 6
    else:
        return []
    names = {case.name for case in cases}
    if (
        len(cases) != expected
        or len(names) != expected
        or names.intersection(case.name for case in problem.instances)
    ):
        raise Rejected(f"Incomplete or duplicate regression cases for {problem.slug}")
    return cases


def run_case(folder, runner, problem, case, src):
    subset = replace(problem, instances=[case])
    tools = Tools(Project(folder / case.name, [], {}), subset, runner)
    require_environment(subset, tools)
    report = tools.test(src.decode(), add_data_loader=False)
    r = report.results[0]
    if (r.output_dir.parent / "algorithm" / "solve.py").read_bytes() != src:
        raise Rejected("Runner changed solver bytes")
    try:
        verified_results(subset, report)
        error = None
    except Rejected as exc:
        error = str(exc)
    print(
        problem.slug,
        case.name,
        error or "ok",
        r.objective,
        round(r.wall_s, 2),
        flush=True,
    )
    return {
        "input_sha256": digest(case.path.read_bytes()),
        "status": r.status,
        "checked": r.checked,
        "seconds": r.wall_s,
        "limit": r.time_limit_s,
        "objective": r.objective,
        "error": error,
        "message": r.message,
        "log": str(r.output_dir.relative_to(folder) / "log.txt"),
    }


def replay(project, archive, snapshot):
    folder = project.runs_dir / "docker-replays" / str(time.time_ns())
    folder.mkdir(mode=0o700, parents=True)
    print("Local replay", folder, flush=True)
    work = Project(folder, [], {})
    if snapshot:
        # Keep the checker and all bind mounts inside Colima's shared tree.
        shutil.copytree(snapshot.resolve() / "data", work.data_dir)
        problems = load_problems(work)
    else:
        load_env(project.root)
        if api.base_url != DEFAULT_API_URL:
            raise Rejected("Use the official portal")
        problems = download_data(work, log=lambda _: None)
    image = load_image(work)
    payload = archive.read_bytes()
    sources = archive_sources(payload, problems)
    runner, env = docker_runner(work, image)
    failures = previous_failures(project.runs_dir, sources)
    result = {
        "archive_sha256": digest(payload),
        "environment": env,
        "problems": {},
        "previous_failures": failures,
        "passed": False,
    }
    path = folder / "report.json"
    errors = []
    for p in sorted(problems, key=lambda p: p.slug != "hoffman1993"):
        require_environment(p, Tools(work, p, runner))
        src = sources[p.slug]
        row = {
            "sha256": digest(src),
            "context": context_hash(p, image),
            "public": {},
            "stress": {},
        }
        result["problems"][p.slug] = row
        cases = [*p.instances, *regression_cases(folder, p)]
        for case in cases:
            group = "public" if case in p.instances else "stress"
            metrics = run_case(folder, runner, p, case, src)
            row[group][case.name] = metrics
            if metrics["error"]:
                errors.append(f"{p.slug}/{case.name}: {metrics['error']}")
            path.write_text(json.dumps(result, indent=2))
    if errors or failures:
        raise Rejected("\n".join(errors + failures))
    result["passed"] = True
    path.write_text(json.dumps(result, indent=2))
    print("All replay cases passed. This is a local diagnostic only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Existing project containing data/ instead of refreshing public data",
    )
    args = parser.parse_args()
    try:
        replay(load_project(), args.archive, args.snapshot)
    except Rejected as exc:
        parser.error(str(exc))
