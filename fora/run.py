"""Run the workflow over problems. Owner: COORD agent.

    starter/.venv/bin/python -m fora.run [SLUG ...] [--phase baseline|improve|all] [--concurrency N]
        [--data DIR] [--no-docker] [--python ALGO_PY] [--run-id ID] [--set section.key=value ...]

Each problem runs as one pipeline, its baseline phase then its improve phase (one coordinator process per
phase), and up to `--concurrency` problems run at once: a problem starts its improve phase as soon as its own
baseline phase ends, and a free slot goes to the next waiting problem, so a slow or failed problem never
delays another. Prints a summary table: per problem the released candidate, the published release (ledger
version), its public objectives, held-out results, Docker verdict, model calls and tokens (from the run
records), minutes. The summary is saved as runs/summary-<time>-<n>.json (never overwriting another one), and
each problem's run folder is reserved exclusively (a second invocation in the same second gets "<time>-2").
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fora import config
from fora import problem as problem_loader
from fora.coordinator import STATE, algorithm_python, latest_run, parse_sets

_print_lock = threading.Lock()
WATCHDOG_SLACK_S = 900.0  # beyond budget + release reserve before a coordinator counts as hung
_live: dict[int, tuple[subprocess.Popen, Path]] = {}  # running coordinators (their own sessions: Ctrl+C misses them)
_live_lock = threading.Lock()


def stop_all() -> None:
    """Kill every running coordinator and what it started (fora.run was interrupted)."""
    with _live_lock:
        running = list(_live.values())
    for process, run_dir in running:
        if process.poll() is None:
            _kill_coordinator(process, run_dir)


def ensure_environment(root: Path, data_dir: Path, log=print) -> str:
    """The algorithm environment, built by the starter toolkit from the image lock (reused when ready)."""
    from frontieror.config import Project
    from frontieror.data import load_image
    from frontieror.environment import ensure_local

    image_root = data_dir.parent if (data_dir / "image" / "image.json").is_file() else root
    image = load_image(Project(image_root, [], {}))
    env = ensure_local(Project(root, [], {}), image, log)
    return str(env.python)


def _say(line: str) -> None:
    with _print_lock:
        print(line, flush=True)


def phase_timeout(settings, run_dir: Path) -> float:
    """Hard wall-clock limit for one coordinator phase: the problem's unspent compute budget, plus the
    release reserve (a C5 that starts late may extend past the deadline by that much), plus WATCHDOG_SLACK_S
    for an in-flight model call or Docker replay. The coordinator stops itself well before this; the
    watchdog only catches a hang."""
    budget_s = 60.0 * float(settings.budget.get("compute_minutes", 100))
    spent = 0.0
    try:
        spent = float(((json.loads((run_dir / STATE).read_text()).get("clock") or {}).get("spent_s")) or 0.0)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    reserve = 60.0 * float(settings.budget.get("final_testing_minutes", 0))
    return max(0.0, budget_s - spent) + reserve + WATCHDOG_SLACK_S


def _kill_coordinator(process: subprocess.Popen, run_dir: Path) -> None:
    """SIGKILL the coordinator and every process below it (solver runs, A5 helpers and OpenEvolve workers
    start their own sessions, so the tree is collected before the kill), then stop Docker containers still
    working on this run's files."""
    from fora.evolve_run import kill_tree

    kill_tree(process.pid)
    try:
        from fora import docker_gate

        docker_gate.cleanup(run_dir)
    except Exception as error:  # noqa: BLE001 - best effort; the containers also stop at their own time limits
        _say(f"Docker cleanup for {run_dir} failed: {type(error).__name__}: {error}")


RESCUE_PENDING = "rescue-pending"  # a killed phase left no solver in place: fora.run starts the rescue phase


def _mark_killed(run_dir: Path, phase: str, seconds: float) -> None:
    """Record a watchdog kill in the run's state (the coordinator could not). Never "unresolved" (decision 3): a
    problem left without a released solver is marked rescue-pending, and run_phase starts the guaranteed chain
    (python -m fora.coordinator SLUG --phase rescue) in a fresh process."""
    path = run_dir / STATE
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    reason = f"{phase} phase killed by the watchdog after {seconds / 60:.1f} min (hung)"
    state.setdefault("kills", []).append({"time": round(time.time(), 3), "phase": phase, "why": reason})
    state.setdefault("unresolved", []).append(reason)  # an open issue, carried with whatever is submitted
    clock = state.setdefault("clock", {})
    if clock.get("phase_started"):
        clock["spent_s"] = round(float(clock.get("spent_s") or 0.0) + time.time() - float(clock["phase_started"]), 1)
        clock["phase_started"] = None
    incumbent = state.get("incumbent") or {}
    designated = (state.get("fallback") or {}).get("tier")
    state["status"] = ("released" if incumbent.get("released") and incumbent.get("published", True)
                       else designated if designated == "fallback" else RESCUE_PENDING)
    state.setdefault("history", []).append({"time": round(time.time(), 3), "phase": phase, "stage": "watchdog",
                                            "event": "killed", "why": reason})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    os.replace(tmp, path)


def run_coordinator(slug: str, phase: str, *, root: Path, run_id: str, python: str, data: str | None,
                    sets: list[str], out: Path, timeout: float | None = None) -> int:
    """One coordinator process; its output is shown with a [slug] prefix and saved to `out`. After `timeout`
    seconds the process and everything it started are killed (a hang never blocks the other problems)."""
    command = [sys.executable, "-m", "fora.coordinator", slug, "--phase", phase, "--run-id", run_id,
               "--python", python]
    if data:
        command += ["--data", data]
    for item in sets:
        command += ["--set", item]
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    prefix = f"[{slug}]"
    killed = threading.Event()
    start = time.time()
    with out.open("a") as saved:
        with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1, start_new_session=True) as process:
            def watchdog() -> None:
                killed.set()
                _say(f"{prefix} {phase} phase still running after {timeout / 60:.1f} min: killing it")
                _kill_coordinator(process, out.parent)

            timer = threading.Timer(timeout, watchdog) if timeout else None
            if timer:
                timer.daemon = True
                timer.start()
            with _live_lock:
                _live[process.pid] = (process, out.parent)
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    line = line.rstrip("\n")
                    shown = line if line.startswith(prefix) else f"{prefix} {line}"
                    _say(shown)
                    saved.write(shown + "\n")
                    saved.flush()
                code = process.wait()
            finally:
                if timer:
                    timer.cancel()
                with _live_lock:
                    _live.pop(process.pid, None)
    if killed.is_set():
        _mark_killed(out.parent, phase, time.time() - start)
    _say(f"{prefix} {phase} phase exited with code {code}" + (" (killed by the watchdog)" if killed.is_set() else ""))
    return code


def rescue_timeout(settings) -> float:
    """The rescue phase's watchdog: its [fallback] reserve plus the slack for an in-flight call or replay."""
    try:
        minutes = float(((settings.extra.get("sections") or {}).get("fallback") or {}).get("reserve_minutes", 10))
    except (AttributeError, TypeError, ValueError):
        minutes = 10.0
    return 60.0 * max(1.0, minutes) + WATCHDOG_SLACK_S


def run_phase(slug: str, phase: str, *, root: Path, runs_dir: Path, run_id: str, python: str, data: str | None,
              sets: list[str], settings=None) -> int:
    """One phase of one problem (its own coordinator process, under the watchdog). A phase killed by the watchdog
    that left no solver in place (state "rescue-pending") is followed at once by the rescue phase (decision 3)."""
    try:
        run_dir = runs_dir / slug / run_id
        timeout = phase_timeout(settings, run_dir) if settings is not None else None
        code = run_coordinator(slug, phase, root=root, run_id=run_id, python=python, data=data, sets=sets,
                               out=run_dir / f"{phase}.out", timeout=timeout)
        try:
            pending = json.loads((run_dir / STATE).read_text()).get("status") == RESCUE_PENDING
        except (OSError, ValueError):
            pending = False
        if pending:
            _say(f"[{slug}] the {phase} phase left no solver in place: starting the rescue phase")
            run_coordinator(slug, "rescue", root=root, run_id=run_id, python=python, data=data, sets=sets,
                            out=run_dir / "rescue.out",
                            timeout=rescue_timeout(settings) if settings is not None else None)
        return code
    except Exception as error:  # a launcher failure for one problem never stops the others
        _say(f"[{slug}] could not run the {phase} phase: {type(error).__name__}: {error}")
        return -1


def pipeline(units: list, phases: list[str], step, *, concurrency: int, group=None, finish=None) -> tuple[dict, dict]:
    """Every unit's phases in order as one job (`step(unit, phase) -> exit code`), up to `concurrency` jobs at
    once, with no barrier between units. With `group` (unit -> key) and `finish` (key -> exit code),
    finish(key) runs once, in the same pool, as soon as every unit of that key has ended its phases (the
    cross-track step of a problem after its tracks). Returns ({unit: {phase: code}}, {key: code})."""
    codes: dict = {unit: {} for unit in units}
    finished: dict = {}
    remaining: dict = {}
    for unit in units if group and finish else []:
        remaining[group(unit)] = remaining.get(group(unit), 0) + 1
    lock = threading.Lock()
    later: list = []
    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))

    def last(key) -> None:
        finished[key] = finish(key)

    def job(unit) -> None:
        for phase in phases:
            codes[unit][phase] = step(unit, phase)
        if group and finish:
            key = group(unit)
            with lock:
                remaining[key] -= 1
                if remaining[key] == 0:
                    later.append(pool.submit(last, key))

    futures = [pool.submit(job, unit) for unit in units]
    try:
        for future in futures:
            future.result()
        for future in list(later):  # complete once every job has ended
            future.result()
    except KeyboardInterrupt:
        _say("Interrupted: stopping every coordinator")
        for future in futures + later:
            future.cancel()
        stop_all()
        raise
    finally:
        pool.shutdown(wait=True)
    return codes, finished


def run_pipeline(phases: list[str], slugs: list[str], *, root: Path, runs_dir: Path, run_ids: dict[str, str],
                 python: str, data: str | None, sets: list[str], concurrency: int, settings=None,
                 phase_runner=None) -> dict[str, dict[str, int]]:
    """Every problem's phases in order (baseline, then improve) as one job; up to `concurrency` jobs at once.
    No barrier between problems: each one moves to its next phase when its own previous phase ends."""
    runner = phase_runner or run_phase

    def step(slug: str, phase: str) -> int:
        code = runner(slug, phase, root=root, runs_dir=runs_dir, run_id=run_ids[slug], python=python, data=data,
                      sets=sets, settings=settings)
        _say(f"[{slug}] {phase} phase done (exit {code})"
             + (f"; next: {phases[phases.index(phase) + 1]}" if phase != phases[-1] else ""))
        return code

    codes, _ = pipeline(slugs, phases, step, concurrency=concurrency)
    return codes


def reserve_run_ids(runs_dir: Path, slugs: list[str], stamp: str) -> dict[str, str]:
    """A fresh run folder per problem, created exclusively: "<stamp>", else "<stamp>-2", "<stamp>-3", ..."""
    ids = {}
    for slug in slugs:
        (runs_dir / slug).mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            run_id = stamp if n == 1 else f"{stamp}-{n}"
            try:
                (runs_dir / slug / run_id).mkdir()
                ids[slug] = run_id
                break
            except FileExistsError:
                n += 1
    return ids


def unique_path(folder: Path, stem: str, suffix: str = ".json") -> Path:
    """folder/<stem><suffix>, or <stem>-2, -3, ...: created exclusively, so concurrent runs never collide."""
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        path = folder / (f"{stem}{suffix}" if n == 1 else f"{stem}-{n}{suffix}")
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return path
        except FileExistsError:
            n += 1


# ------------------------------------------------------------------------------------------- summary


def usage(run_dir: Path) -> dict[str, dict]:
    """Model calls and tokens per role from every calls*.jsonl record of a run (the coordinator's and the
    OpenEvolve workers'); duplicate rows are counted once."""
    roles: dict[str, dict] = {}
    seen: set = set()
    for path in sorted(run_dir.rglob("calls*.jsonl")):
        with path.open(errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                key = (row.get("time"), row.get("role"), row.get("model"), "error" in row)
                if key in seen:
                    continue
                seen.add(key)
                role = str(row.get("role") or "?").split(":")[0]
                entry = roles.setdefault(role, {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                "total_tokens": 0})
                if "error" in row:
                    entry["errors"] += 1
                    continue
                entry["calls"] += 1
                for name, value in (row.get("usage") or {}).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        entry[name] = entry.get(name, 0) + value
    for entry in roles.values():
        if not entry["total_tokens"]:
            entry["total_tokens"] = entry.get("prompt_tokens", 0) + entry.get("completion_tokens", 0) \
                or entry.get("input_tokens", 0) + entry.get("output_tokens", 0)
    return roles


def summarize_problem(runs_dir: Path, slug: str, run_id: str | None, exits: dict | None = None) -> dict:
    run_id = run_id or latest_run(runs_dir, slug)
    row: dict = {"slug": slug, "run_id": run_id, "status": "missing", "released": None, "public": {},
                 "held_out": {}, "docker": None, "calls": {}, "tokens": 0, "minutes": None, "unresolved": [],
                 "exit": exits or {}}
    if not run_id:
        row["unresolved"] = ["no run found"]
        return row
    run_dir = runs_dir / slug / run_id
    state_path = run_dir / STATE
    if not state_path.is_file():
        row["unresolved"] = [f"no {STATE} in {run_dir}"]
        return row
    state = json.loads(state_path.read_text())
    release = state.get("release")
    incumbent = state.get("incumbent") or {}
    row["status"] = state.get("status")
    if release:
        if release.get("published", True):  # a verified version kept out of the ledger's pointer is not released
            row["released"] = {"candidate": release.get("candidate"), "origin": release.get("origin"),
                               "method": release.get("method"), "phase": release.get("phase"),
                               "sha256": release.get("sha256"), "version": release.get("version")}
        row["public"] = release.get("public", {})
        row["held_out"] = {"stress": release.get("stress"), "regression": release.get("regression")}
        row["docker"] = (release.get("docker") or {}).get("status")
    elif state.get("releases"):
        row["docker"] = (state["releases"][-1].get("docker") or {}).get("status")
    comparison_path = run_dir / "comparison.json"
    if comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text())
        released_id = (release or {}).get("candidate") or incumbent.get("id")
        for r in comparison.get("rows", []):
            if r.get("candidate") == released_id and r.get("validation"):
                row["held_out"]["validation"] = r["validation"]
                break
        row["selection"] = {"winner": comparison.get("winner"), "why": comparison.get("why"),
                            "skipped": {r["variant"]: r["skipped"] for r in comparison.get("rows", []) if r.get("skipped")}}
    row["incumbent"] = {k: incumbent.get(k) for k in ("id", "origin", "method", "released", "published",
                                                      "version")} if incumbent else None
    row["published"] = _published(runs_dir, slug)
    row["calls"] = usage(run_dir)
    row["tokens"] = sum(r.get("total_tokens", 0) for r in row["calls"].values())
    spent = (state.get("clock") or {}).get("spent_s")
    row["minutes"] = round(spent / 60, 1) if isinstance(spent, (int, float)) else None
    row["unresolved"] = list(state.get("unresolved") or [])
    return row


def _published(runs_dir: Path, slug: str) -> dict | None:
    """The problem's published version from the release ledger (state/releases, beside runs/)."""
    try:
        ledger = json.loads((runs_dir.parent / "state" / "releases" / slug / "ledger.json").read_text())
    except (OSError, ValueError):
        return None
    entry = next((v for v in ledger.get("versions", []) if v.get("version") == ledger.get("current")), None)
    return {k: entry.get(k) for k in ("version", "candidate", "origin", "run", "sha256")} if entry else None


def summarize(runs_dir: Path, slugs: list[str], run_ids: dict[str, str | None] | str | None = None,
              exits: dict[str, dict] | None = None) -> dict:
    if not isinstance(run_ids, dict):
        run_ids = {slug: run_ids for slug in slugs}
    problems = [summarize_problem(runs_dir, slug, run_ids.get(slug), (exits or {}).get(slug)) for slug in slugs]
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "problems": problems,
            "released": sum(1 for p in problems if p["released"]), "total": len(problems)}


def table(summary: dict) -> str:
    head = ("problem", "status", "released", "published", "public", "held-out", "docker", "calls", "tokens", "min",
            "unresolved")
    lines = [head]
    for p in summary["problems"]:
        rel = p["released"]
        public = ", ".join(f"{k}={v:.6g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in p["public"].items())
        held = []
        for kind in ("stress", "regression"):
            c = (p.get("held_out") or {}).get(kind)
            if c and c.get("total"):
                held.append(f"{kind} {c['ok']}/{c['total']}")
        val = (p.get("held_out") or {}).get("validation")
        if val and val.get("total"):
            held.append(f"validation {val['ok']}/{val['total']}")
        calls = sum(r.get("calls", 0) for r in p["calls"].values())
        pub = p.get("published")
        lines.append((p["slug"], str(p["status"]), f"{rel['candidate']} ({rel['origin']})" if rel else "-",
                      f"{pub['version']} {pub.get('candidate') or ''} ({pub.get('run') or pub.get('origin')})" if pub else "-",
                      public or "-", ", ".join(held) or "-", str(p["docker"] or "-"), str(calls), str(p["tokens"]),
                      "-" if p["minutes"] is None else f"{p['minutes']:.1f}", "; ".join(p["unresolved"])[:80] or "-"))
    widths = [max(len(row[i]) for row in lines) for i in range(len(head))]
    out = [" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in lines]
    out.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(out) + f"\n{summary['released']}/{summary['total']} problems released"


# ----------------------------------------------------------------------------------------------- CLI


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.run", description="Run the five-agent workflow over problems.")
    parser.add_argument("slugs", nargs="*", help="problems to run (default: every problem in the data folder)")
    parser.add_argument("--phase", choices=("baseline", "improve", "all"), default="all")
    parser.add_argument("--concurrency", type=int, help="problems at once (default: fora.toml [run] concurrency)")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    parser.add_argument("--no-docker", action="store_true", help="skip the Docker replay at C5")
    parser.add_argument("--python", help="the algorithm environment's interpreter (default: build or reuse .envs/)")
    parser.add_argument("--run-id", help="run id (default: a new one; for --phase improve, each problem's latest)")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--tracks", action="store_true",
                        help="run every fora.toml [tracks] track per problem, then the cross-track step (fora/tracks.py)")
    parser.add_argument("--paired", action="store_true",
                        help="a paired run (amendment section 2, fora/paired.py): both [paired] tracks improve the "
                             "pinned incumbent copy and a fresh solver; one common comparison; C5 on the one winner")
    args = parser.parse_args(argv)

    sets = list(args.set) + (["run.docker=false"] if args.no_docker else [])
    settings = config.load(overrides=parse_sets(sets))
    root = settings.root
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    known = [p.slug for p in problem_loader.load_all(data_dir)]
    slugs = args.slugs or known
    unknown = sorted(set(slugs) - set(known))
    if unknown:
        raise SystemExit(f"Unknown problems {unknown}; available: {known}")

    python = args.python or (ensure_environment(root, data_dir) if (data_dir / "image").is_dir()
                             or (root / "data" / "image").is_dir() else algorithm_python(root))
    if not python:
        raise SystemExit("No algorithm environment: download the image (frontieror init) or pass --python")
    phases = ["baseline", "improve"] if args.phase == "all" else [args.phase]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.paired:
        from fora import paired

        if phases != ["baseline", "improve"]:
            raise SystemExit("--paired runs both phases of both tracks, then the common comparison (no --phase)")
        paired.run_all(slugs, root=root, settings=settings, python=python, data=args.data, sets=sets,
                       concurrency=args.concurrency or int(settings.run.get("concurrency", 4)), stamp=stamp,
                       run_id=args.run_id)
        return
    if args.tracks or settings.tracks.get("enabled"):
        from fora import tracks

        tracks.run_all(slugs, phases=phases, root=root, settings=settings, python=python, data=args.data, sets=sets,
                       concurrency=args.concurrency or int(settings.run.get("concurrency", 4)), stamp=stamp,
                       run_id=args.run_id)
        return
    if args.run_id:
        run_ids = {slug: args.run_id for slug in slugs}
    elif phases == ["improve"]:
        run_ids = {slug: latest_run(settings.runs_dir, slug) for slug in slugs}
        missing = [s for s, r in run_ids.items() if r is None]
        if missing:
            _say(f"No baseline run for {missing}; they are skipped")
            slugs = [s for s in slugs if run_ids[s]]
    else:
        run_ids = reserve_run_ids(settings.runs_dir, slugs, stamp)
    concurrency = args.concurrency or int(settings.run.get("concurrency", 4))
    _say(f"Run {stamp}: {len(slugs)} problems, phases {phases} per problem (pipelined), concurrency {concurrency}, "
         f"python {python}")
    exits = run_pipeline(phases, slugs, root=root, runs_dir=settings.runs_dir, run_ids=run_ids, python=python,
                         data=args.data, sets=sets, concurrency=concurrency, settings=settings)
    summary = summarize(settings.runs_dir, slugs, run_ids, exits)
    summary["run_ids"] = run_ids
    summary["phases"] = phases
    path = unique_path(settings.runs_dir, f"summary-{stamp}")
    path.write_text(json.dumps(summary, indent=2, default=str))
    _say(table(summary))
    _say(f"Summary saved to {path}")


if __name__ == "__main__":
    main()
