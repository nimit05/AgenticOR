"""Offline diagnostics for crash_scan. Run helpers and solvers only in Mac Docker."""

import argparse
import secrets
import time
from dataclasses import replace

from frontieror.config import Project, load_project
from frontieror.data import Instance, load_image, load_problems
from frontieror.tools import Tools

import probes
import tournament
from adaptive import construction_test
from benchmark import checkpoint
from crash_scan import check_code, read
from docker_replay import docker_runner, previous_failures
from policy import (
    Rejected,
    VerificationUnavailable,
    context_hash,
    digest,
    executable,
    model_source,
    verified_results,
)
from release import benchmark_folder, build_archive, checked_candidate


def material(root, work, info, p, image):
    if context_hash(p, image) != info["contexts"][p.slug]:
        raise Rejected("Changed problem")
    if p.slug in info["retained"]:
        old = Project(benchmark_folder(root, info["run"]), [], {})
        source, path = checked_candidate(old, p, image)
        if digest(source) != info["retained"][p.slug]:
            raise Rejected("Changed retained solver")
        return model_source(read(path)["reply"]), source
    folder = work / p.slug
    job = folder / ("repair" if (folder / "repair").exists() else "proposal")
    ready = read(job / "ready.json")
    code = check_code(read(job / "response.json")["reply"], p.slug, root.runs_dir)
    source = executable(code)
    if (
        digest(source) != ready["file_sha256"]
        or digest(code.encode()) != ready["source_sha256"]
    ):
        raise Rejected("Solver response changed")
    return code, source


def helpers(base, p, image):
    if read(base / "report.json")["contexts"][p.slug] != context_hash(p, image):
        raise VerificationUnavailable("Incompatible calibration")
    path = max(
        (base / "runs" / p.slug / "generation").glob("*/validator-*/calibration.json")
    )
    job = path.parents[1]
    case = "synthetic-blind-stress"
    generator = next(job.glob("generator-*/" + case + "/instance.json")).parents[1]
    validator = path.parent
    for directory, sub in [(generator, case), (validator, case + "/valid")]:
        code = model_source(read(directory / "response.json")["reply"])
        if executable(code) != (directory / sub / "algorithm/solve.py").read_bytes():
            raise VerificationUnavailable("Helper bytes changed")
    return generator, validator, list(read(job / "plan.json")["constraints"])


def probes_for(root, p, runner, folder, helper):
    generator, validator, ids = helper
    code = model_source(read(generator / "response.json")["reply"])
    val = probes.Validator(
        read(validator / "response.json")["reply"], runner.image, ids
    )
    seen = {tournament.identity(i.path) for i in p.instances}
    for rec in (root.runs_dir / "validation" / p.slug).glob("*.json"):
        seen.update(read(rec)["exposures"].values())
    for rec in root.runs_dir.glob(
        f"benchmarks/*/runs/{p.slug}/generation/*/inputs.json"
    ):
        seen.update(read(rec).values())
    for rec in root.runs_dir.glob(
        f"crash-scans/*/{p.slug}/check-*/synthetic-*/instance.json"
    ):
        seen.add(tournament.identity(rec))
    cases = []
    for kind in ("boundary", "stress"):
        name = "synthetic-blind-" + kind
        request = read(generator / name / "request.json") | {
            "seed": secrets.randbits(63)
        }
        dst = folder / name
        result = probes.auxiliary(dst, code, request, runner.image)
        instance = result["instance"]
        if not instance or probes.entry_count(instance) < request.get("min_entries", 0):
            raise Rejected("Insufficient stress data")
        path = dst / "instance.json"
        probes.save(path, instance)
        key = tournament.identity(path)
        if key in seen or digest(path.read_bytes()) in seen:
            raise Rejected("Repeated diagnostic input")
        seen.add(key)
        case = Instance(name, path, min(c.time_limit_s for c in p.instances))
        probes.official(p, runner.image, dst, case, result["witness"], True)
        probes.official(p, runner.image, dst, case, result["invalid"], False)
        cases.append(case)
    val.calibrate(folder, {"blind": cases})
    return val, cases


def test_one(root, work, p, code, source, runner, helper):
    folder = work / p.slug / ("check-" + str(time.time_ns()))
    folder.mkdir(parents=True)
    record = {"file_sha256": digest(source), "passed": False, "stage": "calibration"}
    try:
        val, cases = probes_for(root, p, runner, folder, helper)
        for stage, items in (("construction", cases[:1]), ("blind", cases)):
            record["stage"] = stage
            subset = replace(p, instances=items)
            test = Tools(Project(folder / stage, [], {}), subset, runner)
            report = test.test(
                construction_test(code) if stage == "construction" else source.decode(),
                add_data_loader=False,
            )
            record[stage] = verified_results(subset, report, specialized=False)
            tournament.require_reserve(record[stage])
            record["stage"] = stage + " independent validator"
            val.verify(folder / stage / "independent", subset, report)
        record.update(passed=True, stage="complete")
    except Rejected as exc:
        record["error"] = str(exc)[:500]
    checkpoint(folder / "result.json", record)
    print(p.slug, record["stage"], record.get("error", "ok"), flush=True)
    return record


def main(args):
    root = load_project()
    work = root.runs_dir / "crash-scans" / args.scan
    project = Project(work, [], {})
    info = read(work / "scan.json")
    image = load_image(project)
    problems = load_problems(project)
    if set(info["contexts"]) != {p.slug for p in problems}:
        raise Rejected("Incomplete data")
    base = benchmark_folder(root, args.helpers)
    if args.archive:
        sources = {p.slug: material(root, work, info, p, image)[1] for p in problems}
        if previous_failures(root.runs_dir, sources):
            raise Rejected("Previous failure")
        payload = build_archive(sources)
        out = work / (digest(payload) + ".zip")
        with out.open("xb") as stream:
            stream.write(payload)
        print(out)
        return
    runner, env = docker_runner(project, image)
    if env != info["environment"]:
        raise VerificationUnavailable("Environment changed")
    failed = []
    for p in problems:
        if p.slug in info["retained"]:
            continue
        folder = work / p.slug
        deadline = time.monotonic() + 900
        while (
            not list(folder.glob("*/ready.json"))
            and not (work / "generation-done.json").exists()
            and not list(folder.glob("*/rejected.json"))
            and time.monotonic() < deadline
        ):
            time.sleep(3)
        if not list(folder.glob("*/ready.json")):
            failed.append(p.slug)
            print(p.slug, "no source", flush=True)
            continue
        code, source = material(root, work, info, p, image)
        records = [
            row
            for path in folder.glob("*/result.json")
            if (row := read(path))["file_sha256"] == digest(source)
        ]
        if not records:
            records = [
                test_one(root, work, p, code, source, runner, helpers(base, p, image))
            ]
        if not all(row["passed"] for row in records):
            failed.append(p.slug)
    if failed:
        raise Rejected("Diagnostic blocked: " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=int)
    parser.add_argument("helpers")
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    args.scan = str(args.scan)
    main(args)
