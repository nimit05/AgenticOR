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

Ctrl+C (SIGINT, or SIGTERM) stops the whole run: every running coordinator is killed with its process tree and
Docker containers, queued work is dropped, no further phase, rescue, cross step or paired finalize is launched,
each stopped run records the interruption in its state.json (status "interrupted"), and fora.run exits with
code 130. The watchdog's kill of a HUNG phase is different: the rescue phase still follows it (decision 3).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from fora import combined, config
from fora import problem as problem_loader
from fora.coordinator import STATE, algorithm_python, latest_run, parse_sets

_print_lock = threading.Lock()
WATCHDOG_SLACK_S = 900.0  # beyond budget + release reserve before a coordinator counts as hung
INTERRUPTED = "interrupted"  # state.json status of a run whose phase a user interrupt stopped
INTERRUPTED_EXIT = 130  # fora.run's exit code after Ctrl+C / SIGINT (128 + SIGINT)


class Interrupted(BaseException):
    """fora.run was interrupted: nothing further is launched. A BaseException, like KeyboardInterrupt, so the
    launchers' `except Exception` ("one problem's failure never stops the others") let it through."""


class _Child:
    """A running child of fora.run (coordinator phase, cross step, paired finalize). `stopped`: killed by
    stop_all (an interrupt), as opposed to the watchdog or its own exit."""

    __slots__ = ("process", "run_dir", "stopped")

    def __init__(self, process: subprocess.Popen, run_dir: Path):
        self.process, self.run_dir, self.stopped = process, run_dir, False


_live: dict[int, _Child] = {}  # running children (their own sessions: Ctrl+C at the terminal misses them)
_live_lock = threading.Lock()
_stopping = threading.Event()  # set by interrupt(): from then on nothing is launched


def stop_all() -> None:
    """Kill every running child and what it started (fora.run was interrupted): every process tree first, then
    the Docker containers working on their run folders."""
    with _live_lock:
        running = [child for child in _live.values() if child.process.poll() is None]
        for child in running:
            child.stopped = True
    for child in running:
        _kill_tree(child.process)
    for child in running:
        _cleanup_docker(child.run_dir)


def interrupt() -> None:
    """Ctrl+C / SIGINT: from now on nothing is launched (no phase, rescue, cross step or finalize: launch() raises
    Interrupted), then every running child is killed with its tree and containers. Idempotent."""
    with _live_lock:  # atomic with launch()'s check-and-register: no child starts unseen
        _stopping.set()
    stop_all()


def interrupted() -> bool:
    return _stopping.is_set()


def reset_interrupt() -> None:
    """Allow launches again (tests, and library callers that run another pipeline in the same process)."""
    _stopping.clear()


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


def _kill_tree(process: subprocess.Popen) -> None:
    """SIGKILL the process and every process below it (solver runs, A5 helpers and OpenEvolve workers start their
    own sessions, so the tree is collected before the kill)."""
    from fora.evolve_run import kill_tree

    kill_tree(process.pid)


def _cleanup_docker(run_dir: Path) -> None:
    """Stop the Docker containers still working on this run's files."""
    try:
        from fora import docker_gate

        docker_gate.cleanup(run_dir)
    except Exception as error:  # noqa: BLE001 - best effort; the containers also stop at their own time limits
        _say(f"Docker cleanup for {run_dir} failed: {type(error).__name__}: {error}")


def _kill_coordinator(process: subprocess.Popen, run_dir: Path) -> None:
    """SIGKILL the coordinator and its process tree, then stop Docker containers still working on this run's files."""
    _kill_tree(process)
    _cleanup_docker(run_dir)


RESCUE_PENDING = "rescue-pending"  # a killed phase left no solver in place: fora.run starts the rescue phase


def _update_state(run_dir: Path, change) -> None:
    """Apply `change(state)` to the run's state.json (atomically), with the phase clock closed: for a coordinator
    that was killed and so could not record it. No state.json: nothing to record."""
    path = run_dir / STATE
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(state, dict):
        return
    clock = state.setdefault("clock", {})
    if clock.get("phase_started"):
        clock["spent_s"] = round(float(clock.get("spent_s") or 0.0) + time.time() - float(clock["phase_started"]), 1)
        clock["phase_started"] = None
    change(state)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    os.replace(tmp, path)


def _mark_killed(run_dir: Path, phase: str, seconds: float) -> None:
    """Record a watchdog kill in the run's state (the coordinator could not). Never "unresolved" (decision 3): a
    problem left without a released solver is marked rescue-pending, and run_phase starts the guaranteed chain
    (python -m fora.coordinator SLUG --phase rescue) in a fresh process."""
    reason = f"{phase} phase killed by the watchdog after {seconds / 60:.1f} min (hung)"

    def change(state: dict) -> None:
        state.setdefault("kills", []).append({"time": round(time.time(), 3), "phase": phase, "why": reason})
        state.setdefault("unresolved", []).append(reason)  # an open issue, carried with whatever is submitted
        incumbent = state.get("incumbent") or {}
        designated = (state.get("fallback") or {}).get("tier")
        state["status"] = ("released" if incumbent.get("released") and incumbent.get("published", True)
                           else designated if designated == "fallback" else RESCUE_PENDING)
        state.setdefault("history", []).append({"time": round(time.time(), 3), "phase": phase, "stage": "watchdog",
                                                "event": "killed", "why": reason})

    _update_state(run_dir, change)


def _mark_interrupted(run_dir: Path, phase: str, seconds: float | None) -> None:
    """Record a user interrupt in the run's state: the phase it stopped after `seconds` (None: the phase was about
    to start and never did). Status "interrupted", the status before kept in the record; no rescue follows (the
    user stopped the run; a watchdog kill is the hung-phase case). Releases and the registry are untouched."""
    done = f"stopped after {seconds / 60:.1f} min" if seconds is not None else "not started"
    reason = (f"{phase} phase {done}: fora.run was interrupted (Ctrl+C / SIGINT); no further phase, rescue, cross step "
              f"or finalize was launched")

    def change(state: dict) -> None:
        state.setdefault("interruptions", []).append({"time": round(time.time(), 3), "phase": phase,
                                                      "started": seconds is not None,
                                                      "status_before": state.get("status"), "why": reason})
        state["status"] = INTERRUPTED
        state.setdefault("history", []).append({"time": round(time.time(), 3), "phase": phase, "stage": "interrupt",
                                                "event": "stopped" if seconds is not None else "not started",
                                                "why": reason})

    _update_state(run_dir, change)


def launch(command: list[str], *, root: Path, out: Path, prefix: str, what: str,
           timeout: float | None = None) -> tuple[int, str | None]:
    """Run one child of fora.run (a coordinator phase, a cross step, a paired finalize) in its own session: its
    output shown with `prefix` and appended to `out`. The watchdog kills it with its process tree and Docker
    containers after `timeout` seconds (a hang never blocks the other problems); interrupt() kills it likewise.
    Returns (exit code, None | "watchdog" | "interrupt"). Once fora.run is interrupted nothing starts: Interrupted
    is raised instead (the check and the registration are atomic with interrupt(), so no child escapes it)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    fired = threading.Event()
    with out.open("a") as saved:
        with _live_lock:
            if _stopping.is_set():
                raise Interrupted(f"{prefix} {what} not started: fora.run was interrupted")
            process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace", bufsize=1, start_new_session=True)
            child = _live[process.pid] = _Child(process, out.parent)
        with process:
            def watchdog() -> None:
                fired.set()
                _say(f"{prefix} {what} still running after {timeout / 60:.1f} min: killing it")
                _kill_coordinator(process, out.parent)

            timer = threading.Timer(timeout, watchdog) if timeout else None
            if timer:
                timer.daemon = True
                timer.start()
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
    return code, "interrupt" if child.stopped else "watchdog" if fired.is_set() else None


def run_coordinator(slug: str, phase: str, *, root: Path, run_id: str, python: str, data: str | None,
                    sets: list[str], out: Path, timeout: float | None = None) -> int:
    """One coordinator process; its output is shown with a [slug] prefix and saved to `out`. After `timeout`
    seconds the process and everything it started are killed (a hang never blocks the other problems). After
    an interrupt it starts nothing, and a phase it stopped is recorded: both raise Interrupted."""
    command = [sys.executable, "-m", "fora.coordinator", slug, "--phase", phase, "--run-id", run_id,
               "--python", python]
    if data:
        command += ["--data", data]
    for item in sets:
        command += ["--set", item]
    prefix = f"[{slug}]"
    start = time.time()
    try:
        code, how = launch(command, root=root, out=out, prefix=prefix, what=f"{phase} phase", timeout=timeout)
    except Interrupted:
        _mark_interrupted(out.parent, phase, None)
        raise
    if how == "interrupt":
        _mark_interrupted(out.parent, phase, time.time() - start)
        _say(f"{prefix} {phase} phase stopped (exit {code}): fora.run was interrupted")
        if _stopping.is_set():
            raise Interrupted(f"{prefix} {phase} phase stopped")
        return code
    if how == "watchdog":
        _mark_killed(out.parent, phase, time.time() - start)
    _say(f"{prefix} {phase} phase exited with code {code}" + (" (killed by the watchdog)" if how == "watchdog" else ""))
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
    that left no solver in place (state "rescue-pending") is followed at once by the rescue phase (decision 3).
    An interrupt is not a watchdog kill: Interrupted passes through, and no rescue phase starts."""
    try:
        run_dir = runs_dir / slug / run_id
        timeout = phase_timeout(settings, run_dir) if settings is not None else None
        code = run_coordinator(slug, phase, root=root, run_id=run_id, python=python, data=data, sets=sets,
                               out=run_dir / f"{phase}.out", timeout=timeout)
        try:
            pending = json.loads((run_dir / STATE).read_text()).get("status") == RESCUE_PENDING
        except (OSError, ValueError):
            pending = False
        if pending and not _stopping.is_set():
            _say(f"[{slug}] the {phase} phase left no solver in place: starting the rescue phase")
            run_coordinator(slug, "rescue", root=root, run_id=run_id, python=python, data=data, sets=sets,
                            out=run_dir / "rescue.out",
                            timeout=rescue_timeout(settings) if settings is not None else None)
        return code
    except Exception as error:  # a launcher failure for one problem never stops the others
        _say(f"[{slug}] could not run the {phase} phase: {type(error).__name__}: {error}")
        return -1


INTERRUPT_JOIN_S = 120.0  # after an interrupt: how long the stopped jobs get to record it before fora.run exits


def pipeline(units: list, phases: list[str], step, *, concurrency: int, group=None, finish=None,
             start=None) -> tuple[dict, dict]:
    """Every unit's phases in order as one job (`step(unit, phase) -> exit code`), with at most `concurrency`
    jobs running at once and no barrier between units: a free slot goes to the next waiting unit.

    With `group` (unit -> key), the units of a key are a gang (a problem's tracks): it starts only when a slot is
    free for EACH of its units, and they all start together, so a problem's tracks always run side by side from
    the same moment (a paired run's one budget is fair to both). `start(key)`, when given, runs just before them
    (a paired problem's budget clock starts there, never earlier); it returns False (or raises) to skip the
    gang. Each unit frees its slot when its phases end, except the last one of its key, whose slot then runs
    `finish(key)` at once (the cross step or the paired finalize: never queued behind other problems' tracks).
    Gangs start in order (no overtaking: a wide gang is never starved). A gang wider than `concurrency` raises it
    to its width. `start` and `finish` apply only with `group`.

    Ctrl+C (KeyboardInterrupt in the main thread) calls interrupt(): no gang, phase, rescue or finish starts any
    more, every running child is killed with its tree and containers (each stopped coordinator records the
    interruption in its state.json), then KeyboardInterrupt is re-raised. Returns ({unit: {phase: code}},
    {key: code})."""
    gangs: list[tuple] = []
    if group is None:
        gangs = [(unit, [unit]) for unit in units]
    else:
        where: dict = {}
        for unit in units:
            key = group(unit)
            if key not in where:
                where[key] = len(gangs)
                gangs.append((key, []))
            gangs[where[key]][1].append(unit)
    widest = max((len(members) for _, members in gangs), default=1)
    slots = max(1, concurrency, widest)
    if slots > max(1, concurrency):
        _say(f"Concurrency {concurrency} raised to {slots}: the {widest} tracks of a problem run side by side")
    codes: dict = {unit: {} for unit in units}
    finished: dict = {}
    errors: list = []
    cv = threading.Condition()
    free = [slots]
    threads: list[threading.Thread] = []

    def job(key, unit, left: list) -> None:
        try:
            for phase in phases:
                if _stopping.is_set():
                    break
                codes[unit][phase] = step(unit, phase)
        except Interrupted:
            pass
        except BaseException as error:  # noqa: BLE001 - re-raised by pipeline once every job has ended
            errors.append(error)
        try:
            with cv:
                left[0] -= 1
                last = left[0] == 0
            if last and group is not None and finish is not None and not _stopping.is_set():
                finished[key] = finish(key)
        except Interrupted:
            pass
        except BaseException as error:  # noqa: BLE001
            errors.append(error)
        finally:
            with cv:
                free[0] += 1
                cv.notify_all()

    try:
        for key, members in gangs:
            with cv:
                while free[0] < len(members) and not _stopping.is_set():
                    cv.wait(0.25)  # timed: Ctrl+C is seen at once on every platform
                if _stopping.is_set():
                    break
                free[0] -= len(members)
            if group is not None and start is not None:
                try:
                    begun = start(key) is not False
                except Exception as error:  # noqa: BLE001 - one problem's failure never stops the others
                    _say(f"[{key}] could not start: {type(error).__name__}: {error}")
                    begun = False
                if not begun:
                    with cv:
                        free[0] += len(members)
                        cv.notify_all()
                    continue
            left = [len(members)]
            for unit in members:
                thread = threading.Thread(target=job, args=(key, unit, left), daemon=True, name=f"fora-job-{unit}")
                threads.append(thread)
                thread.start()
        for thread in threads:
            while thread.is_alive():
                thread.join(0.25)
    except KeyboardInterrupt:
        _say("Interrupted: stopping every coordinator; no further phase, rescue, cross step or finalize")
        interrupt()
        until = time.time() + INTERRUPT_JOIN_S
        for thread in threads:  # each stopped job records the interruption in its run's state.json
            thread.join(max(0.0, until - time.time()))
        raise
    except BaseException:
        for thread in threads:  # an unexpected scheduler error: the running jobs end as usual, never orphaned
            thread.join()
        raise
    if _stopping.is_set():
        raise Interrupted("fora.run was interrupted")
    if errors:
        raise errors[0]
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
    OpenEvolve workers'); duplicate rows are counted once. "calls" counts answers; a rejected response (a row with
    "error" and "rejected", fora.llm) counts in "errors" and "rejected", and its tokens count with the others (the
    token totals are what was SPENT) and apart in "rejected_tokens" (plan task 7)."""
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
                    if "rejected" not in row:
                        continue
                    entry["rejected"] = entry.get("rejected", 0) + 1  # not an answer, but its tokens were spent
                    entry["rejected_tokens"] = entry.get("rejected_tokens", 0) + _tokens(row.get("usage") or {})
                else:
                    entry["calls"] += 1
                for name, value in (row.get("usage") or {}).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        entry[name] = entry.get(name, 0) + value
    for entry in roles.values():
        if not entry["total_tokens"]:
            entry["total_tokens"] = entry.get("prompt_tokens", 0) + entry.get("completion_tokens", 0) \
                or entry.get("input_tokens", 0) + entry.get("output_tokens", 0)
    return roles


def _tokens(usage: dict) -> int:
    """The total tokens of one response's usage (total_tokens, else prompt + completion, else input + output)."""
    def number(name):
        value = usage.get(name)
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0
    return number("total_tokens") or number("prompt_tokens") + number("completion_tokens") \
        or number("input_tokens") + number("output_tokens")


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
    row["tokens"] = sum(r.get("total_tokens", 0) for r in row["calls"].values())  # spent, rejected responses too
    row["rejected_tokens"] = sum(r.get("rejected_tokens", 0) for r in row["calls"].values())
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


def launch_line(settings, concurrency: int) -> str:
    """What a combined launch switches on. The advanced strategies are opt-in: without them the team has no ALNS,
    relaxation or hybrid, so a launch that leaves them out says so."""
    from fora import strategy

    found = strategy.settings(settings)
    off = [name for name in ("alns", "relaxation", "hybrid") if not found[name]]
    return (f"This command: {float(settings.paired.get('compute_minutes', 0)):.0f} min per problem, {concurrency} "
            f"problem(s) at once, advanced strategies " + (
                f"OFF: {', '.join(off)} (python -m fora.preflight --combined prints the full launch)" if off else "on")
            + "; a resumed run keeps the settings it froze at launch")


def _terminated(signum, frame) -> None:
    raise KeyboardInterrupt  # SIGTERM stops fora.run as Ctrl+C does (its children are in their own sessions)


def main(argv=None) -> None:
    """The command line. Ctrl+C / SIGINT (or SIGTERM): every coordinator stopped, nothing further launched, exit 130."""
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _terminated)
    try:
        _main(argv)
    except (KeyboardInterrupt, Interrupted):
        interrupt()  # idempotent: also covers an interrupt outside the pipeline (pinning, the summary)
        _say("fora.run interrupted: every coordinator stopped; no further phase, rescue, cross step or finalize "
             "launched; the interruption is recorded in each stopped run's state.json")
        raise SystemExit(INTERRUPTED_EXIT) from None


def research_mode(settings, problem, mode, run_id):
    """Choose a mode once, before the launch protocol is frozen. A resume uses its original decision."""
    from fora import history, registry
    if run_id:
        record = history.read(settings.runs_dir / problem.slug / run_id / "protocol.json")
        frozen = (record.get("configuration") or {}).get("combined", {}).get("independent")
        if isinstance(frozen, bool):
            return "discovery" if frozen else "improvement"
    if mode != "auto":
        return mode
    if not combined.policy(settings).continuity:
        return "discovery"
    key = registry.key_of(problem, settings)
    if (registry.view(settings, key).get("incumbent")
            or history.projection(settings, problem.slug, registry.key_id(key), run_id)
            or any(history.read(path).get("key_id") == registry.key_id(key)
                   for path in (settings.runs_dir / problem.slug).glob("*/pin.json")
                   if path.parent.name != run_id)):
        return "improvement"
    return "discovery"


def _main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.run", description="Run the five-agent workflow over problems.")
    parser.add_argument("slugs", nargs="*", help="problems to run (default: every problem in the data folder)")
    parser.add_argument("--phase", choices=("baseline", "improve", "all"), default="all")
    parser.add_argument("--concurrency", type=int, help="coordinators at once: problems, or (problem, track) jobs with --tracks/--paired, where a problem starts when all its tracks can, or problems with --combined (default: fora.toml [run] concurrency, half of it with --combined)")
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
    parser.add_argument("--combined", action="store_true",
                        help="one coordinator per problem, both models on one portfolio (docs/COMBINED.md)")
    parser.add_argument("--mode", choices=("auto", "discovery", "improvement"),
                        help="combined workflow, default auto. Standalone search uses python -m fora.evolution")
    parser.add_argument("--round-minutes", type=float, metavar="N",
                        help="with --combined: no problem's budget goes beyond N minutes from now (a resume keeps the "
                             "end declared at launch)")
    args = parser.parse_args(argv)
    explicit = any(k.split("=")[0].strip() == "combined.independent" for k in args.set)
    if args.mode and (not args.combined or explicit):
        parser.error("--mode needs --combined and cannot be mixed with --set combined.independent")
    if args.combined:
        args.paired = True
        args.set.append("combined.enabled=true")
    if args.round_minutes is not None:
        if not args.combined or args.round_minutes <= 0:
            raise SystemExit("--round-minutes takes a positive number of minutes and needs --combined")
        # a run that already launched keeps the end its frozen protocol names, whatever is asked now
        args.set.append(f"combined.round_ends_at={time.time() + 60.0 * args.round_minutes:.0f}")

    sets = list(args.set) + (["run.docker=false"] if args.no_docker else [])
    settings = config.load(overrides=parse_sets(sets))
    root = settings.root
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    problems = {p.slug: p for p in problem_loader.load_all(data_dir)}
    known = list(problems)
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
        jobs = int(settings.run.get("concurrency", 4))
        if combined.enabled(settings):  # one job is a whole problem: two jobs of a paired run
            jobs = max(1, jobs // 2)
            _say(launch_line(settings, args.concurrency or jobs))
        groups = {}
        for slug in slugs:
            mode = (research_mode(settings, problems[slug], args.mode or "auto", args.run_id)
                    if args.combined and not explicit else None)
            groups.setdefault(mode, []).append(slug)
        for mode, group in groups.items():
            options, resolved = sets, settings
            if mode:
                options = [*sets, "combined.independent=" + str(mode == "discovery").lower()]
                if not any(x.startswith("strategy.") for x in sets):
                    options += ["strategy.alns=true", "strategy.relaxation=true", "strategy.hybrid=true"]
                resolved = config.load(overrides=parse_sets(options))
                _say(f"Combined {mode} — {', '.join(group)}")
            paired.run_all(group, root=root, settings=resolved, python=python, data=args.data, sets=options,
                           concurrency=args.concurrency or jobs, stamp=stamp, run_id=args.run_id)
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
