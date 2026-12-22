"""Compare generated solvers without using private scores or blind-case results."""

import json
from pathlib import Path
from random import Random

from frontieror.checks import is_objective
from frontieror.data import Instance

from codex_budget import MODELS
from docker_replay import previous_failures, run_case
from policy import Rejected, digest, executable, model_source, rank


def comparison_cases(problem, folder, seed):
    if problem.slug != "hoffman1993":
        return problem.instances
    from crew import make_case

    rng = Random(seed)
    limit = min(60, *(i.time_limit_s for i in problem.instances))
    cases = []
    for shape in [(184, 13000, 4, False), (228, 45000, 0, True)]:
        data, _ = make_case(rng, *shape)
        path = folder / f"compare-crew-{shape[1]}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        cases.append(Instance(path.stem, path, limit))
    return cases


def read_candidate(record, fingerprint, expected_file):
    event = json.loads(Path(record).read_bytes())
    code = model_source(event["reply"])
    if (
        event["model"] not in MODELS
        or event.get("context", fingerprint) != fingerprint
        or event["source_sha256"] != digest(code.encode())
        or event.get("file_sha256", expected_file) != expected_file
        or digest(executable(code)) != expected_file
    ):
        raise Rejected("Generated response does not match the reviewed solver")
    return code


def measure(problem, runner, folder, cases, source, runs):
    failures = previous_failures(runs, {problem.slug: source})
    if failures:
        raise Rejected("\n".join(failures))
    folder.mkdir(mode=0o700, parents=True)
    rows = []
    for repeat in range(2):
        measurements = {}
        for case in cases:
            row = run_case(folder / str(repeat), runner, problem, case, source)
            if row["error"]:
                raise Rejected(f"{problem.slug}/{case.name}: {row['error']}")
            measurements[case.name] = row
        rows.append(measurements)
        (folder / "results.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False)
        )
    return rows


def choose(measurements, cases, direction):
    """Require a quality gain over the incumbent. Runtime alone cannot displace it."""
    expected = {i.name: (digest(i.path.read_bytes()), i.time_limit_s) for i in cases}
    if not measurements or not expected or len(expected) != len(cases):
        raise Rejected("Missing comparison data")
    for runs in measurements.values():
        if len(runs) != 2:
            raise Rejected("Incomplete comparison")
        for rows in runs:
            if rows.keys() != expected.keys() or any(
                (r["input_sha256"], r["limit"]) != expected[name]
                or r["status"] != "ok"
                or not r["checked"]
                or r["error"]
                or not 0 <= r["seconds"] < r["limit"]
                or not is_objective(r["objective"])
                for name, r in rows.items()
            ):
                raise Rejected("Unmatched or failed comparison")
    baseline = next(iter(measurements))
    quality = {
        key: [
            rank(row, ref, direction)[0]
            for row, ref in zip(runs, measurements[baseline], strict=True)
        ]
        for key, runs in measurements.items()
    }
    # Stable iteration order retains the incumbent on ties or conflicting repeats.
    winner = max(
        (k for k in quality if min(quality[k]) >= 1), key=lambda k: sum(quality[k])
    )
    return winner, quality


def restore(project, problem, image, response, archive, replay):
    """Seed an empty problem from an archived Astra response and its Docker replay."""
    import time
    import zipfile

    from policy import context_hash, validate_slug
    from release import checked_candidate

    slug = problem.slug
    validate_slug(slug)
    context = context_hash(problem, image)
    report = json.loads(replay.read_bytes())
    row = report["problems"][slug]
    code = read_candidate(response, context, row["sha256"])
    event = json.loads(response.read_bytes())
    source = executable(code)
    with zipfile.ZipFile(archive) as saved:
        name = f"{slug}/solve.py"
        if saved.namelist().count(name) != 1 or saved.read(name) != source:
            raise Rejected("Solver differs from original ZIP")
    if (
        report["passed"] is not True
        or report["previous_failures"]
        or digest(archive.read_bytes()) != report["archive_sha256"]
        or row["context"] != context
        or set(row["public"]) != {i.name for i in problem.instances}
        or not problem.instances
    ):
        raise Rejected("Prior Docker replay mismatch")
    public = {}
    for case in problem.instances:
        r = row["public"][case.name]
        if (
            r["input_sha256"] != digest(case.path.read_bytes())
            or r["status"] != "ok"
            or not r["checked"]
            or r["error"]
            or not 0 <= r["seconds"] < r["limit"] == case.time_limit_s
            or not is_objective(r["objective"])
        ):
            raise Rejected("Prior public check mismatch")
        public[case.name] = {key: r[key] for key in ("objective", "seconds", "limit")}
    failures = previous_failures(project.runs_dir, {slug: source})
    if failures:
        raise Rejected("\n".join(failures))
    destination = project.algorithms_dir / slug
    logs = project.runs_dir / slug
    if (
        destination.exists()
        or destination.is_symlink()
        or destination.parent.is_symlink()
        or (logs / "verified.json").exists()
    ):
        raise Rejected("Restore only into an empty problem")
    run = str(time.time_ns())
    folder = logs / "generation" / run
    folder.mkdir(mode=0o700, parents=True)
    receipt = {
        "slug": slug,
        "run": run,
        "context": context,
        "public": public,
        "source_sha256": event["source_sha256"],
        "file_sha256": digest(source),
        "model": event["model"],
    }
    origin = {
        key: {
            "path": str(path.relative_to(project.runs_dir)),
            "sha256": digest(path.read_bytes()),
        }
        for key, path in (
            ("response", response),
            ("archive", archive),
            ("replay", replay),
        )
    }
    # Preserve the original response and identify the historical public measurements.
    (folder / "attempt-restored.json").write_text(
        json.dumps(
            {
                "model": event["model"],
                "reply": event["reply"],
                "prompt": event["prompt"],
                "phase": "restore",
                "source_sha256": event["source_sha256"],
                "origin": origin,
                "training": event.get("training") or public,
            },
            indent=2,
        )
    )
    (folder / "winner.json").write_text(
        json.dumps(
            {"source_sha256": event["source_sha256"], "origin": origin}, indent=2
        )
    )
    (folder / "verified.json").write_text(json.dumps(receipt, indent=2))
    destination.mkdir(parents=True, mode=0o700)
    (destination / "solve.py").write_bytes(source)
    (logs / "verified.json").write_bytes((folder / "verified.json").read_bytes())
    return checked_candidate(project, problem, image)[0]
