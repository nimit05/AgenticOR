"""Release replay in the official Docker image (C5), through the official starter toolkit.
Framework Python only (imports `frontieror`). Owner: INFRA agent.

On Apple Silicon the amd64 image runs under emulation: it checks correctness (imports, crashes,
feasibility, output format), not speed.

Before a release (C5) the coordinator replays, on the single frozen winner, every public case, every required
(known-feasible) regression case and the whole fresh final suite (`c5_cases`; `[run] docker_stress` and
`docker_regressions` may cap the last two with a number, `pick` then chooses: cases that passed natively first,
so the replay judges the image and the package, not the solver's search; then those exercising the most
optional features; then the fastest native runs). Each case keeps its own time limit: the solver's internal
deadline is wall-clock, so emulation mostly slows imports and output. `verdict` applies the gate: every public
case must pass; a regression or final case fails the gate on a crash, memory kill, missing, invalid or
infeasible output; a TIMEOUT of a non-public case under emulation is reported but does not block (on a native
amd64 host it blocks). A row the published checker could not judge (checker_error, also after `recheck`) is a
missing measurement of a defective test, never a solver failure: the verdict is "incomplete" (C5 holds). The checker
container has the sandbox's memory cap too and, under emulation, can be killed on a large generated instance
("Checker exited with code 137"): `recheck` then judges the solution the image produced with the published
checker run natively, so a checker-container failure is never mistaken for a solver failure.

The starter's working files (its project runs/ folder, candidate copies, workspaces) go to a scratch
project root: a fresh folder under `keep` when given, else a temporary folder; it is removed afterwards.
Only the image description is read from <root>/data/image/. Kept per case: keep/<case>.json (the
solution) and keep/<case>.log (the run's output), as fora.engine keeps them.
"""

from __future__ import annotations

import dataclasses
import json
import math
import platform
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Sequence

from fora import engine
from fora.types import (CHECKER_ERROR, CRASH, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK, TIMEOUT, TOO_LARGE,
                        Case, Problem, Report, RunResult)

# The starter's statuses -> ours. It has no "memory" status (an OOM kill is a crash with exit code 137)
# and reports schema errors as "invalid_format", which we file under invalid_json.
_STATUS = {"ok": OK, "crash": CRASH, "timeout": TIMEOUT, "no_output": NO_OUTPUT, "too_large": TOO_LARGE,
           "invalid_json": INVALID_JSON, "invalid_format": INVALID_JSON, "infeasible": INFEASIBLE,
           "checker_error": CHECKER_ERROR}
EMULATED = platform.machine().lower() in ("arm64", "aarch64")


class GateError(RuntimeError):
    """Docker or the official image is not usable."""


def available(root: Path) -> bool:
    """Docker answers and the official solver and checker images are present."""
    try:
        image = json.loads((Path(root) / "data" / "image" / "image.json").read_text())
        refs = [image.get("pull"), image.get("checker_pull")]
        if not all(isinstance(r, str) and r for r in refs):
            return False
        if subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True,
                          timeout=30).returncode != 0:
            return False
        return all(subprocess.run(["docker", "image", "inspect", ref], capture_output=True, timeout=30).returncode == 0
                   for ref in refs)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def replay(problem: Problem, source: str, cases: Sequence[Case] | None = None, *, root: Path,
           keep: Path | None = None, log=print) -> Report:
    """Run the exact composed solve.py text (no loader added) in the official python-3.14 image with the
    sandbox limits, then the published checker in its image, on `cases` (default: the public cases).
    Uses frontieror.testing.Runner(docker=True) and frontieror.tools.Tools.test(..., add_data_loader=False).
    Converts each InstanceResult to a RunResult (same statuses)."""
    from frontieror import ConfigError, EnvironmentBuildError, Instance, Project, Runner, Tools, load_image
    from frontieror.data import Problem as OfficialProblem

    cases = list(problem.public if cases is None else cases)
    if not cases:
        return Report([])
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise ValueError(f"case names must be unique: {names}")

    try:
        image = load_image(Project(root=Path(root).resolve(), requirements=[], agent={}))
    except ConfigError as error:
        raise GateError(str(error)) from error

    if keep is not None:
        keep = Path(keep)
        keep.mkdir(parents=True, exist_ok=True)
        scratch = keep / f".starter-{uuid.uuid4().hex[:8]}"
        scratch.mkdir()
    else:
        scratch = Path(tempfile.mkdtemp(prefix="fora-docker-"))
    try:
        project = Project(root=scratch, requirements=[], agent={})
        official = OfficialProblem(
            slug=problem.slug, name=problem.name, objective=problem.direction, description=problem.statement,
            instance_schema=problem.instance_schema, solution_schema=problem.solution_schema,
            solution_json_schema=problem.solution_json_schema or '{"type": "object"}',
            instances=[Instance(c.name, Path(c.path).resolve(), int(c.time_limit)) for c in cases],
            checker=Path(problem.checker) if problem.checker else None,
        )
        runner = Runner(project, image, docker=True, log=log)
        tools = Tools(project, official, runner, log=log)
        try:
            outcome = tools.test(source, add_data_loader=False)
        except (ConfigError, EnvironmentBuildError) as error:
            raise GateError(str(error)) from error
        by_name = {r.instance: r for r in outcome.results}
        if len(outcome.results) != len(names) or set(by_name) != set(names):
            raise GateError("Docker returned missing, duplicate or unexpected case results")
        return Report([convert(by_name[c.name], c, keep) for c in cases])
    finally:
        _remove(scratch)


def convert(result, case: Case, keep: Path | None = None) -> RunResult:
    """One frontieror.testing.InstanceResult -> RunResult; copies the solution and log to `keep`."""
    status = _STATUS.get(result.status, CRASH)
    lines = [line.strip() for line in (result.message or "").splitlines() if line.strip()]
    message = "; ".join(lines).replace(":;", ":")  # one line, as fora.engine writes them
    if result.status == "crash" and "137" in message:
        status = MEMORY
    elif result.status == "invalid_format":
        message = "Invalid solution format: " + message
    elif result.status == "timeout" and EMULATED:
        message += " (the amd64 image runs under emulation here, so timings are slower than the sandbox's)"

    solution_file = result.solution  # output_dir/solution.json, if written
    claimed = _claimed(solution_file)
    kept = None
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        (keep / f"{case.name}.log").write_text(result.log or "")
        if solution_file is not None:
            kept = keep / f"{case.name}.json"
            shutil.copyfile(solution_file, kept)
    ok = status == OK
    written = solution_file is not None and Path(solution_file).is_file()  # the exact output (issues 04/19/20)
    return RunResult(case=case.name, kind=case.kind, status=status, message=message,
                     objective=result.objective if ok else None, claimed=claimed,
                     seconds=round(float(result.wall_s), 3), limit=int(result.time_limit_s),
                     solution=str(kept) if kept else None, log=(result.log or "")[-4000:], peak_mb=None,
                     checked=bool(result.checked), output_bytes=Path(solution_file).stat().st_size if written else None,
                     output_sha256=engine._file_digest(Path(solution_file)) if written else None)


def pick(cases: Sequence[Case], native: Report | None, k: int, features: dict[str, int] | None = None) -> list[Case]:
    """Up to `k` sealed stress cases for the Docker replay (see the module docstring). `features` maps case
    names to the number of optional features they exercise."""
    if k <= 0 or not cases:
        return []
    rows = {r.case: r for r in (native.results if native else [])}
    features = features or {}

    def rank(case: Case):
        row = rows.get(case.name)
        passed = bool(row and row.ok)
        return (not passed, not (case.expected or {}).get("feasible"), -features.get(case.name, 0),
                row.seconds if row else float(case.time_limit), case.name)

    return sorted(cases, key=rank)[:k]


def _cap(value, default: int | None = None) -> int | None:
    """`[run]` docker_stress / docker_regressions: "all" (or absent) -> None (no cap), a number -> that cap."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "all"):
        return default
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def c5_cases(public: Sequence[Case], final: Sequence[Case], regression: Sequence[Case], native: Report | None = None,
             *, final_cap=None, regression_cap=None, features: dict[str, int] | None = None) -> list[Case]:
    """The cases C5 replays in the official image: every public case, the fresh final suite and every required
    regression case (known feasible: a planted or enumerated witness, a disclosed witnessed case). A numeric
    cap keeps the `pick` order. Names stay unique."""
    required = [c for c in regression if (c.expected or {}).get("feasible") is True]
    caps = (_cap(final_cap), _cap(regression_cap))
    chosen = [*public,
              *(pick(final, native, caps[0], features) if caps[0] is not None else list(final)),
              *(pick(required, native, caps[1], features) if caps[1] is not None else required)]
    seen, out = set(), []
    for case in chosen:
        if case.name not in seen:
            seen.add(case.name)
            out.append(case)
    return out


def recheck(report: Report, cases: Sequence[Case], *, python: str, checker) -> Report:
    """Rows whose CHECKER failed in its container (a non-zero checker exit or a checker error) while the solver
    wrote a solution: the published checker judges that solution natively instead. Without a published
    checker every answer the image accepted is judged the same way (engine.judge): the starter then reports the
    objective the solver claims, which counts for nothing."""
    if not isinstance(checker, (str, Path)):
        return _judged(report, cases, python=python, checker=checker)
    paths = {c.name: c.path for c in cases}
    rows = []
    for row in report.results:
        failed_checker = row.status == CHECKER_ERROR or (row.status == INFEASIBLE and "Checker exited with code" in row.message)
        if failed_checker and row.solution and Path(row.solution).is_file() and row.case in paths:
            status, message, objective = engine.check(python, checker, paths[row.case], Path(row.solution))
            note = f" (the checker container failed: {row.message[:120]}; the published checker judged the image's solution natively)"
            row = dataclasses.replace(row, status=status, objective=objective if status == OK else None,
                                      message=(message + note)[:600], checked=True)
        rows.append(row)
    return Report(rows)


def _judged(report: Report, cases: Sequence[Case], *, python: str, checker) -> Report:
    """recheck() without a published checker: the independent verdict of every unchecked "ok" row."""
    paths = {c.name: c.path for c in cases}
    rows = []
    for row in report.results:
        if row.ok and not row.checked:
            if row.solution and Path(row.solution).is_file() and row.case in paths:
                found = engine.judge(python, checker, paths[row.case], Path(row.solution), row.claimed)
            else:
                found = {"status": CHECKER_ERROR, "objective": None,
                         "message": "The image's answer was not kept: its reported objective is unchecked."}
            row = dataclasses.replace(row, verifier_count=found.get("verifier_count", 0),
                                      **{k: found[k] for k in ("status", "message", "objective")})
        rows.append(row)
    return Report(rows)


def verdict(report: Report, *, emulated: bool | None = None, advisory=frozenset()) -> tuple[str, list[str], dict]:
    """("pass" | "fail" | "incomplete", gate problems, summary) for a C5 replay of public, regression and final
    cases. "fail": a blocking solver failure (problems lists them; sealed final cases by count only).
    "incomplete": no solver failure, but the published checker could not judge some rows (a defective test, a
    missing measurement: C5 holds; summary["unjudged"]). `advisory`: names of cases whose failure only advises
    (summary["advisory"] counts them)."""
    emulated = EMULATED if emulated is None else emulated
    problems = []
    unjudged = [r for r in report.results if r.status == CHECKER_ERROR]
    judged = [r for r in report.results if r.status != CHECKER_ERROR]
    public = [r for r in judged if r.kind == "public"]
    if public and not all(r.ok for r in public):
        problems.append("public case failed in Docker: " + Report([r for r in public if not r.ok]).summary()[:400])
    advised = [r for r in judged if r.case in advisory and not r.ok]
    others = [r for r in judged if r.kind != "public" and r.case not in advisory]
    blocking = [r for r in others if not r.ok and not (r.status == TIMEOUT and emulated)]
    slow = [r for r in others if r.status == TIMEOUT and emulated]
    regression = [r for r in blocking if r.kind == "regression"]
    sealed = [r for r in blocking if r.kind != "regression"]
    if regression:
        problems.append(f"regression case(s) failed in Docker: " + "; ".join(
            f"{r.case} {r.status}: {r.message[:120]}" for r in regression[:3]))
    if sealed:
        problems.append(f"{len(sealed)} sealed stress case(s) failed in Docker: "
                        + "; ".join(f"{r.status}: {r.message[:160]}" for r in sealed[:3]))
    stress = [r for r in report.results if r.kind not in ("public", "regression")]
    summary = {"cases": len(stress), "ok": sum(r.ok for r in stress), "blocking": len(blocking),
               "regression": {"cases": sum(1 for r in report.results if r.kind == "regression"),
                              "ok": sum(1 for r in report.results if r.kind == "regression" and r.ok)},
               **({"advisory": len(advised)} if advisory else {}), "emulated_timeouts": len(slow), "unjudged": len(unjudged)}
    status = "fail" if problems else ("incomplete" if unjudged else "pass")
    return status, problems, summary


def _claimed(path: Path | None) -> float | None:
    """The objective_value the solution reports, if it is a finite number."""
    if path is None:
        return None
    try:
        value = json.loads(Path(path).read_bytes()).get("objective_value")
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


CONTAINER_PREFIX = "frontieror-"  # the starter names its solver and checker containers frontieror-<hex>


def _under(path: str, folder: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(folder)
    except (OSError, ValueError):
        return False


def cleanup(folder: Path) -> list[str]:
    """Kill the starter's running containers that bind-mount anything under `folder` (a run directory whose
    coordinator was killed mid-replay: `docker kill` of the CLI process does not stop its container).
    Containers of other problems are left alone. Returns the killed container ids."""
    folder = Path(folder).resolve()
    listed = subprocess.run(["docker", "ps", "-q", "--filter", f"name={CONTAINER_PREFIX}"], capture_output=True,
                            text=True, timeout=30, check=False)
    ids = listed.stdout.split() if listed.returncode == 0 else []
    if not ids:
        return []
    inspected = subprocess.run(["docker", "inspect", *ids], capture_output=True, text=True, timeout=60, check=False)
    try:
        containers = json.loads(inspected.stdout or "[]")
    except ValueError:
        return []
    victims = [c["Id"] for c in containers if isinstance(c, dict) and c.get("Id")
               and any(_under(m.get("Source") or "", folder) for m in c.get("Mounts") or [])]
    if victims:
        subprocess.run(["docker", "kill", *victims], capture_output=True, timeout=120, check=False)
    return victims


def _remove(folder: Path) -> None:
    """rmtree that also removes the read-only folders the starter's workspaces leave behind."""
    def unlock(function, path, _error):
        try:
            Path(path).parent.chmod(0o755)
            Path(path).chmod(0o755)
            function(path)
        except OSError:
            pass

    if folder.exists():
        shutil.rmtree(folder, onexc=unlock)
