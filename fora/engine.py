"""Evaluation engine: run a candidate solve.py on cases the way the sandbox does, check it with the
published checker, and record measurements. Standard library only (the OpenEvolve workers on Python 3.12
import it too). Owner: lead.

Native runs approximate the official sandbox (2 vCPU, 4 GB, no network, time limit per instance):
thread counts are capped through the environment, memory is limited with an rlimit where the OS honours
it and peak memory is measured, open files are limited to 1024, and a run still going at its time limit is
killed and scores 0 even if it already wrote a solution (TIMEOUT), whatever the instance's size. The time is
the whole process (start-up, imports, reading the instance, solve(), writing the answer, exit). The release
check (C5) replays the exact package in the official Docker image (fora.docker_gate: read-only file system,
/tmp of 64 MB, 256 processes). time_budget() is the generated-solver contract's internal deadline.

Host sleep: the engine's timers are monotonic, which on macOS stops while the host is suspended, but a solver
that reads the wall clock sees the sleep as elapsed time and stops early (and a lock timeout measured on the
wall clock can fire on wake). A run whose wall-clock duration exceeds its monotonic duration by more than
HOST_SLEEP_S is therefore repeated (at most HOST_SLEEP_RERUNS times); a run the host slept through every time
is returned with status HOST_SLEPT, which is never a timeout or a defect and never enters a score.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from fora import memwatch
from fora.types import (CHECKER_ERROR, CRASH, HOST_SLEPT, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK,
                        TIMEOUT, TOO_LARGE, BudgetExceeded, Case, Report, RunResult)

MEMORY_MB = 4096
MEMORY_POLL_S = 0.25  # how often a capped run's memory footprint is sampled (in-process and cheap: fora.memwatch)
# The host guard (23 December 2026, fora.memwatch: three checker runs on oversized instances grew to 235 GB of
# compressed footprint and the kernel panicked): while the host's free memory share is at or below
# HOST_DANGER_PERCENT, a capped run holding at least HOST_GUARD_MIN_MB is killed as a memory failure (reason "host"),
# whatever its own cap, before the machine stops responding.
HOST_DANGER_PERCENT = 10.0
HOST_GUARD_MIN_MB = 512.0
# Checks of large instances run one at a time per process (heavy_check): a checker's memory grows with its instance,
# and several at once were what filled the host.
HEAVY_CHECK_BYTES = 8 * 1024 * 1024
HEAVY_CHECKS = 1
_heavy = threading.BoundedSemaphore(HEAVY_CHECKS)
MAX_SOLUTION_BYTES = 16 * 1024 * 1024  # the competition's 16 MiB answer limit (16,777,216 bytes; the official toolkit's
#   frontieror.constants.MAX_SOLUTION_BYTES): a larger solution file is a measured failure (TOO_LARGE), never checked
PROGRESS_MARK = "FORA_PROGRESS"  # optional solver progress line: "FORA_PROGRESS feasible <seconds> [<objective>]"
PROGRESS_LINES = 10000  # lines of a run's log scanned for the first progress line
MAX_OPEN_FILES = 1024  # the sandbox's --ulimit nofile=1024 (256 processes and threads: Docker's --pids-limit at C5)
EXIT_ALLOWANCE_S = 1.0  # after the contract deadline: returning, writing the answer and exiting (fora.agents.a2)


def time_budget(limit_s: float) -> float:
    """The GENERATED-SOLVER CONTRACT's internal deadline (CONTRACTS.md), in seconds from PROCESS START: the solver
    stops improving and returns its best feasible answer by then; the rest of the limit is for writing it and
    exiting. The official sandbox stops a program still running at --time-limit and scores the instance 0 even if
    it already wrote a solution, and advises "a time budget a few seconds under --time-limit".

        time_budget(L) = max(0.5 L, 0.9 L - 1)      10 s -> 8 s, 60 s -> 53 s, 300 s -> 269 s

    Why: 5% of L is the comparison's runtime-margin gate ([selection] min_margin, the amendment's "at least 5% time
    remaining on each timed run"); 1 s covers what no deadline check inside solve() controls (interpreter start
    before the module's first line, writing an answer of up to 16 MB, interpreter exit); another 5% of L covers the
    overrun of the last step, which grows with the limit (a MIP or CP-SAT call given the remaining time returns a
    little late, a move or repair pass started just before the deadline, timer noise on 2 shared vCPUs). For the
    10 s class that is 2 s, "a few seconds"; the floor of half the limit keeps very short limits (a screen at a
    reduced limit) positive."""
    limit = float(limit_s)
    return max(0.5 * limit, 0.9 * limit - 1.0)
CHECKER_TIMEOUT_S = 120
CHECKER_MEMORY_MB = 4096  # the checker container's memory: a checker past it gives no verdict (a defective test)
CHECK_RUNNER = Path(__file__).resolve().parent / "infra_checkrun.py"  # runs the checker under its own memory watch
LOG_TAIL = 4000
MAX_VIOLATIONS, MAX_VIOLATION_CHARS = 20, 200
HOST_SLEEP_S = 2.0  # wall-clock minus monotonic seconds over one run above this: the host slept during it
HOST_SLEEP_RERUNS = 2  # extra attempts for a run the host slept through

# Hooks every composed program starts with. A strengthening module appended after the solver overrides
# them (Python resolves module globals at call time).
DEFAULT_HOOKS = '''def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

'''

# Issue 15: an admitted A4 module ends with the framework's line `_FORA_ADMITTED_FAMILIES = (<family>, ...)`
# (fora.agents.a4_research.restrict, at admission). compose() then appends FAMILY_GUARD after the module: separate()
# returns only the cuts tagged with one of those families, so a cut of any other family never reaches the solver's
# model, also on instances the validator never saw. A module without that line is composed as before.
ADMITTED_FAMILIES = "_FORA_ADMITTED_FAMILIES"
FAMILY_GUARD = f'''

def _fora_admitted_only(module_separate, families):
    families = frozenset(families)

    def separate(instance, point, round_index):
        """Issue 15: only cuts of the module's admitted families reach the model; every other cut is dropped."""
        cuts = module_separate(instance, point, round_index)
        return [cut for cut in (cuts or []) if isinstance(cut, (tuple, list)) and len(cut) == 4
                and isinstance(cut[3], str) and cut[3] in families]

    return separate


separate = _fora_admitted_only(separate, {ADMITTED_FAMILIES})
'''

# The fixed command-line wrapper, the same for every problem: official sandbox invocation
#   python solve.py --problem <slug> --instance <path> --output <path> --time-limit <seconds>
# Its names are local to one function: a loader that bound module globals (it once looped `for _name in ...`)
# silently replaced solver helpers of the same name (a `_name()` variable-naming function became a string).
# The answer is written COMPACTLY (separators "," and ":", no indentation, no spaces): the competition rejects an
# answer file over MAX_SOLUTION_BYTES (status TOO_LARGE, a failure), and the default separators ", " and ": " add a
# byte after every list element and two after every key. Measured (reviewer P0): the StockSim incumbent 14e906614129
# wrote 20,709,117 bytes on a large adversarial case (too_large) with the default separators; the same answer
# written compactly is 13,893,474 bytes (67.1%, under the 16,777,216-byte limit). The text is built in one call
# (json.dumps, the C encoder) and written once: json.dump encodes chunk by chunk in pure Python (1.5 s for that
# answer on the development machine, against 0.11 s), and the time limit counts the writing; a value that cannot be
# serialized raises before the output file is opened, so no partial answer is ever left behind. Still allow_nan=False
# (NaN and infinity are not JSON) and the numpy `plain` default. A change of this text changes every composed hash:
# move the replaced text into LEGACY_LOADERS (old releases must still reproduce) and give the new one a new
# LOADER_VERSION (provenance of recompositions, fora.registry.requalify_loader).
LOADER = '''

if __name__ == "__main__":
    def _fora_main():
        import argparse
        import json

        def plain(value):
            if hasattr(value, "tolist"):  # numpy arrays and scalars
                return value.tolist()
            raise TypeError(f"{type(value).__name__} is not JSON serializable")

        parser = argparse.ArgumentParser()
        for option in ("--problem", "--instance", "--output", "--time-limit"):
            parser.add_argument(option, required=True)
        args = parser.parse_args()
        with open(args.instance) as file:
            instance = json.load(file)
        solution = solve(instance, int(args.time_limit))
        text = json.dumps(solution, default=plain, allow_nan=False, separators=(",", ":"))
        with open(args.output, "w") as file:
            file.write(text)

    _fora_main()
'''
LOADER_VERSION = "compact-1"  # the stable name of LOADER (LOADERS calls it "current"), recorded in provenance
COMPACT_SEPARATORS = (",", ":")  # what LOADER writes with (tests and the size estimate use the same)


SOLVE_CALL = "        solution = solve(instance, int(args.time_limit))"  # the loader's call (seeded() rewrites it)

# Loaders of earlier builds. A released solve.py keeps the loader it was composed with: releases made before
# commit 78ce7e5 end with "legacy-1" (it bound module globals); releases made from then until the compact
# serialization (reviewer P0) end with "legacy-2" (function-local names like LOADER, but json.dump with the default
# separators ", " and ": ", so a large answer could exceed the 16 MiB limit that LOADER now stays under). Recovery of
# an incumbent (fora.paired) recomposes its editable source with each loader until the pinned bytes are reproduced; a
# new candidate always gets LOADER; a recorded solver whose failure was an answer over the size limit is recomposed
# with LOADER as a NEW candidate awaiting qualification (fora.registry.requalify_loader), never changed in place.
# Never append a loader to a composed source: a source that already has one is never a solver body.
LEGACY_LOADERS = {"legacy-2": '''

if __name__ == "__main__":
    def _fora_main():
        import argparse
        import json

        def plain(value):
            if hasattr(value, "tolist"):  # numpy arrays and scalars
                return value.tolist()
            raise TypeError(f"{type(value).__name__} is not JSON serializable")

        parser = argparse.ArgumentParser()
        for option in ("--problem", "--instance", "--output", "--time-limit"):
            parser.add_argument(option, required=True)
        args = parser.parse_args()
        with open(args.instance) as file:
            instance = json.load(file)
        solution = solve(instance, int(args.time_limit))
        with open(args.output, "w") as file:
            json.dump(solution, file, default=plain, allow_nan=False)

    _fora_main()
''', "legacy-1": '''

if __name__ == "__main__":
    import argparse as _argparse
    import json as _json

    def _plain(value):
        if hasattr(value, "tolist"):  # numpy arrays and scalars
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable")

    _parser = _argparse.ArgumentParser()
    for _name in ("--problem", "--instance", "--output", "--time-limit"):
        _parser.add_argument(_name, required=True)
    _args = _parser.parse_args()
    with open(_args.instance) as _file:
        _instance = _json.load(_file)
    _solution = solve(_instance, int(_args.time_limit))
    with open(_args.output, "w") as _file:
        _json.dump(_solution, _file, default=_plain, allow_nan=False)
'''}
LOADERS = {"current": LOADER, **LEGACY_LOADERS}
MAIN_GUARD = 'if __name__ == "__main__":'


def compose(solver: str, strengthening: str | None = None, *, seed: int | None = None, loader: str = "current") -> str:
    """The exact solve.py: default hooks, solver body, optional A4 module (then FAMILY_GUARD when admitted), loader.

    `seed` (evaluation only, never released): for a solver whose solve() takes a `seed` parameter, the
    loader passes seed=<seed>, so repeated runs can differ by seed (fora.selection's variability reruns).
    `loader` (recovery only): an earlier loader version of LOADERS, to reproduce the bytes of an old release."""
    parts = [DEFAULT_HOOKS, solver.rstrip(), "\n"]
    if strengthening:
        parts += ["\n\n", strengthening.rstrip(), "\n"]
        if f"\n{ADMITTED_FAMILIES} = " in "\n" + strengthening:  # an admitted module (issue 15): restrict its cuts
            parts.append(FAMILY_GUARD)
    return seeded("".join(parts) + LOADERS[loader], seed)


def has_loader(text: str) -> bool:
    """A composed source (or anything with a __main__ block): never a solver body, never composed again."""
    return MAIN_GUARD in (text or "")


def loader_of(source: str) -> str | None:
    """Which loader version a composed source ends with (None: none of LOADERS)."""
    return next((name for name, text in LOADERS.items() if source.endswith(text)), None)


def loader_version(name: str | None) -> str | None:
    """The stable name of a LOADERS entry, for provenance that must stay true after the next loader change: "current"
    is LOADER_VERSION; a legacy name is itself."""
    return LOADER_VERSION if name == "current" else name


def seeded(source: str, seed: int | None) -> str:
    """A composed source whose fixed loader passes seed=<seed> to solve() (evaluation reruns only)."""
    if seed is None:
        return source
    head, found, tail = source.rpartition(SOLVE_CALL)  # the loader comes last: never touch the solver body
    return head + SOLVE_CALL[:-1] + f", seed={int(seed)})" + tail if found else source


def _limits() -> None:  # runs in the child before exec: the sandbox's memory and open-file limits
    try:
        import resource
    except ImportError:
        return
    try:
        limit = MEMORY_MB * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        pass
    try:
        _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        files = MAX_OPEN_FILES if hard == resource.RLIM_INFINITY else min(MAX_OPEN_FILES, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (files, files))
    except (ValueError, OSError):
        pass


def _group_memory_mb(pgid: int) -> float | None:
    """The memory a capped run holds, MB: the summed PHYSICAL FOOTPRINT of its process group (fora.memwatch:
    resident plus compressed plus swapped-out memory, read in-process), else the resident size from `ps` where no
    footprint can be read; None when neither can. RLIMIT_AS is not enforced on macOS, so a capped run is sampled
    instead: the official sandbox kills a container past 4 GB. Resident size alone is not enough: macOS compresses
    mostly-zero pages, and a dense checker matrix once grew to 188 GB while its resident size stayed under the cap."""
    found = memwatch.group_footprint_mb(pgid)
    return found if found is not None else _group_rss_mb(pgid)


@contextlib.contextmanager
def heavy_check(instance) -> "contextlib.AbstractContextManager[None]":
    """Run a checker on a large instance (HEAVY_CHECK_BYTES or more) only when no other large check of this process
    runs (HEAVY_CHECKS at once); smaller checks never wait."""
    try:
        heavy = Path(instance).stat().st_size >= HEAVY_CHECK_BYTES
    except OSError:
        heavy = False
    if not heavy:
        yield
        return
    with _heavy:
        yield


def _group_rss_mb(pgid: int) -> float | None:
    """Resident memory of every process in the group, MB (None when ps cannot tell): the fallback where no footprint
    can be read (fora.memwatch)."""
    try:
        out = subprocess.run(["ps", "-ax", "-o", "pgid=,rss="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    total, group = 0, str(pgid)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == group and parts[1].isdigit():
            total += int(parts[1])  # KiB on macOS and Linux
    return total / 1024


def _peak_mb(rusage) -> float:
    # ru_maxrss is bytes on macOS, KiB on Linux
    return rusage.ru_maxrss / (1024 * 1024) if sys.platform == "darwin" else rusage.ru_maxrss / 1024


def _tail(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-LOG_TAIL:].decode(errors="replace")


def _last_line(text: str) -> str:
    return next((line.strip() for line in reversed(text.strip().splitlines()) if line.strip()), "")


def _first_feasible(path: Path) -> float | None:
    """Seconds to the solver's first validated complete answer, when it reports progress (CONTRACTS.md: a line
    `FORA_PROGRESS feasible <seconds from _START> [<objective>]` on stdout); None when it reports none."""
    try:
        with path.open("rb") as handle:
            for number, raw in enumerate(handle):
                if number >= PROGRESS_LINES:
                    break
                parts = raw.decode(errors="replace").split()
                if len(parts) >= 3 and parts[0] == PROGRESS_MARK and parts[1] == "feasible":
                    try:
                        value = float(parts[2])
                    except ValueError:
                        continue
                    if math.isfinite(value) and value >= 0:
                        return round(value, 3)
    except OSError:
        return None
    return None


def _file_digest(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _wall() -> float:  # the wall clock, separate so tests can simulate a suspended host
    return time.time()


def run_process(command: list[str], *, cwd: Path, env: dict, limit: float, log: Path,
                memory_mb: float | None = None) -> dict:
    """Run until exit or `limit` seconds (then kill the process group). Returns code, signal, seconds
    (monotonic), timed_out, peak_mb, slept (wall-clock minus monotonic seconds: > 0 when the host was
    suspended during the run), memory_killed and monitored.
    `memory_mb`: the group's memory footprint (_group_memory_mb) is sampled every MEMORY_POLL_S and the group is
    killed past it, or, holding HOST_GUARD_MIN_MB or more, when the host's free memory falls to HOST_DANGER_PERCENT
    (memory_reason "cap" or "host ..."; peak_mb then reports the sampled peak). Solver runs and framework helpers
    pass MEMORY_MB: on macOS nothing else stops a program that grows past the sandbox's 4 GB, and one such run can
    exhaust the host (22 December 2026: both paired runs were killed when the machine ran out of memory; 23 December:
    three checker runs the resident-size cap could not see made the kernel panic).
    monitored (plan task 3): None without `memory_mb`; True when the cap was watched (a sample was read, or the
    run ended before the first sample was due); False when no sample could be read (`ps` unavailable): the cap was
    NOT enforced live and the group's peak is unknown beyond the process's own. peak_mb is None when no reading at
    all exists: a missing reading is unknown, never 0."""
    with log.open("wb") as out:
        start, wall = time.monotonic(), _wall()
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_limits)
        timed_out = threading.Event()

        def kill():
            timed_out.set()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

        timer = threading.Timer(limit, kill)
        timer.start()
        ended, over, sampled, readings, attempts = threading.Event(), threading.Event(), [0.0], [0], [0]
        reason = [None]

        def watch():
            while not ended.wait(MEMORY_POLL_S):
                attempts[0] += 1
                mb = _group_memory_mb(process.pid)
                if mb is None:
                    continue
                readings[0] += 1
                sampled[0] = max(sampled[0], mb)
                free = memwatch.host_free_percent() if mb >= HOST_GUARD_MIN_MB else None
                if mb > memory_mb or (free is not None and free <= HOST_DANGER_PERCENT):
                    reason[0] = "cap" if mb > memory_mb else f"host ({free:.0f}% of memory free)"
                    over.set()
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    return

        watcher = threading.Thread(target=watch, daemon=True) if memory_mb else None
        if watcher:
            watcher.start()
        try:
            _, status, rusage = os.wait4(process.pid, 0)
        finally:
            timer.cancel()
            ended.set()
            process.returncode = 0  # reaped by wait4; keep Popen from waiting again
        seconds = time.monotonic() - start
        slept = max(0.0, (_wall() - wall) - seconds)
        try:
            os.killpg(process.pid, signal.SIGKILL)  # stray children
        except (ProcessLookupError, PermissionError):
            pass
    code = os.waitstatus_to_exitcode(status)
    if watcher:
        watcher.join(timeout=10)
    peak = max(_peak_mb(rusage), sampled[0])
    monitored = None if not memory_mb else (readings[0] > 0 or attempts[0] == 0)
    return {"code": code if code >= 0 else None, "signal": -code if code < 0 else None, "seconds": seconds,
            "timed_out": (timed_out.is_set() or seconds >= limit) and not over.is_set(),
            "peak_mb": peak if peak > 0 else None, "slept": slept, "memory_killed": over.is_set(),
            "memory_reason": reason[0], "monitored": monitored}


def candidate_env(python: str, slug: str, limit: int, home: Path) -> dict:
    return {
        "PATH": f"{Path(python).parent}:/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(home),
        "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
        "SANDBOX_PROBLEM": slug, "SANDBOX_TIMEOUT_S": str(limit),
    }


def check(python: str, checker: str, instance: str, solution: Path) -> tuple[str, str, float | None]:
    """Run the published checker as the sandbox does. Returns (status, message, objective). A non-zero exit rejects
    the answer (INFEASIBLE, the sandbox's reading); a checker that gives no verdict (it timed out, was killed by a
    signal or past its memory limit, could not be started or is unavailable, or wrote no usable result) is
    CHECKER_ERROR: missing evidence, never the solver's failure (fora.types.RunResult.measured)."""
    found = check_measured(python, checker, instance, solution)
    return found["status"], found["message"], found["objective"]


def _remaining(limit: float, deadline: float | None) -> float:
    """Keep the case's declared limit. An earlier stage deadline interrupts the study, never scores a timeout."""
    if deadline is None:
        return limit
    left = deadline - time.time()
    if left <= 0:
        raise BudgetExceeded("evaluation deadline reached")
    return min(limit, left)


def check_measured(python: str, checker: str, instance: str, solution: Path, *, deadline: float | None = None) -> dict:
    """check() with the checker's own resources (plan task 3: the checker is monitored apart from the solver):
    {"status", "message", "objective", "seconds", "peak_mb"}. The checker runs under fora/infra_checkrun.py, which
    stops it past CHECKER_MEMORY_MB (its container's limit) on every platform and reports its resident peak;
    peak_mb None when no reading exists (unknown, never 0). A checker stopped for memory gives no verdict: a
    defective test (CHECKER_ERROR), never the solver's failure."""
    out = {"status": CHECKER_ERROR, "objective": None, "seconds": None, "peak_mb": None}
    if not Path(checker).is_file():
        return out | {"message": f"The published checker is unavailable ({checker})."}
    with tempfile.TemporaryDirectory(prefix="fora-check-") as scratch:
        root = Path(scratch)
        (root / "in").mkdir()
        (root / "out").mkdir()
        shutil.copyfile(instance, root / "in" / "instance.json")
        shutil.copyfile(solution, root / "in" / "solution.json")
        usage = root / "usage.json"
        command = [python, str(CHECK_RUNNER), str(CHECKER_MEMORY_MB), str(usage), str(Path(checker).resolve()),
                   "--instance_path", "in/instance.json", "--solution_path", "in/solution.json",
                   "--result_path", "out/result.json"]
        start = time.monotonic()
        timeout = _remaining(CHECKER_TIMEOUT_S, deadline)
        try:
            with heavy_check(instance):  # large instances: one checker at a time in this process
                done = subprocess.run(command, cwd=root, capture_output=True, text=True, errors="replace",
                                      timeout=timeout,
                                      env={"HOME": str(root), "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
                                           "PYTHONSAFEPATH": "1"})
        except subprocess.TimeoutExpired:
            if timeout < CHECKER_TIMEOUT_S:
                raise BudgetExceeded("evaluation deadline reached during checker") from None
            return out | {"message": f"The checker did not finish within {CHECKER_TIMEOUT_S} s.",
                          "seconds": round(time.monotonic() - start, 3)}
        except OSError as error:
            return out | {"message": f"The checker could not be started: {type(error).__name__}: {str(error)[:160]}"}
        out["seconds"] = round(time.monotonic() - start, 3)
        try:
            used = json.loads(usage.read_text())
        except (OSError, ValueError):
            used = {}
        peak = used.get("peak_mb")
        out["peak_mb"] = round(float(peak), 1) if isinstance(peak, (int, float)) and peak > 0 else None
        if used.get("memory_killed"):
            return out | {"message": f"The checker was stopped past its {CHECKER_MEMORY_MB} MB memory limit (peak "
                                     f"{out['peak_mb']} MB): no verdict, a defective test, not the solver's failure."}
        if done.returncode < 0:
            return out | {"message": f"The checker was killed by signal {-done.returncode}."}
        if done.returncode != 0:
            last = _last_line(done.stdout + done.stderr)
            if not used:
                return out | {"message": f"Checker monitor failed before recording execution: {last[:200]}"}
            return out | {"status": INFEASIBLE,
                          "message": f"Checker exited with code {done.returncode}" + (f": {last[:200]}" if last else "")}
        try:
            result = json.loads((root / "out" / "result.json").read_text())
        except (OSError, ValueError):
            return out | {"message": "The checker wrote no readable result."}
    if not result.get("feasible"):
        violations = [str(v)[:MAX_VIOLATION_CHARS] for v in (result.get("violations") or [])][:MAX_VIOLATIONS]
        return out | {"status": INFEASIBLE, "message": "Infeasible: " + ("; ".join(violations) or "no violations listed")}
    value = result.get("computed_objective_value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return out | {"message": "The checker returned no numeric objective."}
    return out | {"status": OK, "message": "feasible", "objective": float(value)}


def judge(python: str, checker, instance: str, solution: Path, claimed: float | None, *,
          deadline: float | None = None) -> dict:
    """The verdict on one answer, in check_measured's shape. `checker`: the published checker's path, or (none
    published) a callable(instance, solution, claimed, deadline=) that recomputes the objective from the decisions
    (fora.recompute.Judge). None: nobody can judge, so the claimed objective is evidence of nothing."""
    if not checker:
        return {"status": CHECKER_ERROR, "objective": None, "seconds": None, "peak_mb": None,
                "message": "No published checker and no independent verifier: the reported objective is unchecked."}
    if callable(checker):
        return checker(instance, solution, claimed, deadline=deadline)
    return check_measured(python, checker, instance, solution, deadline=deadline)


def run_case(program: Path, case: Case, *, slug: str, python: str, checker,
             keep: Path | None = None, deadline: float | None = None) -> RunResult:
    """Run one case. `program` is a composed solve.py on disk. A run during which the host slept is repeated
    (HOST_SLEEP_RERUNS times at most); after that the row is HOST_SLEPT (not measured)."""
    slept, attempts = 0.0, 0
    while True:
        attempts += 1
        _remaining(case.time_limit, deadline)
        result = _attempt(program, case, slug=slug, python=python, checker=checker, keep=keep, deadline=deadline)
        slept += result.slept
        if result.slept <= HOST_SLEEP_S:
            result.slept, result.attempts = round(slept, 1), attempts
            return result
        if attempts > HOST_SLEEP_RERUNS:
            return RunResult(case=result.case, kind=result.kind, status=HOST_SLEPT,
                             message=(f"The host slept {slept:.0f} s during {attempts} attempts; not measured "
                                      f"(last attempt: {result.status})"),
                             objective=None, claimed=None, seconds=result.seconds, limit=result.limit,
                             solution=None, log=result.log, peak_mb=result.peak_mb, slept=round(slept, 1),
                             attempts=attempts, exit_code=result.exit_code, signal=result.signal,
                             output_bytes=result.output_bytes, output_sha256=result.output_sha256,
                             first_feasible_s=result.first_feasible_s)


def _attempt(program: Path, case: Case, *, slug: str, python: str, checker,
             keep: Path | None = None, deadline: float | None = None) -> RunResult:
    with tempfile.TemporaryDirectory(prefix="fora-run-") as scratch:
        root = Path(scratch)
        algorithm, out, home = root / "algorithm", root / "out", root / "home"
        for folder in (algorithm, out, home):
            folder.mkdir()
        shutil.copyfile(program, algorithm / "solve.py")
        output, log = out / "solution.json", root / "log.txt"
        command = [python, "solve.py", "--problem", slug, "--instance", str(Path(case.path).resolve()),
                   "--output", str(output), "--time-limit", str(case.time_limit)]
        timeout = _remaining(case.time_limit, deadline)
        run = run_process(command, cwd=algorithm, env=candidate_env(python, slug, case.time_limit, home),
                          limit=timeout, log=log, memory_mb=MEMORY_MB)
        if timeout < case.time_limit and run["timed_out"]:
            raise BudgetExceeded("evaluation deadline reached during solver")
        tail = _tail(log)
        kept = None
        if keep is not None:
            keep.mkdir(parents=True, exist_ok=True)
            (keep / f"{case.name}.log").write_text(tail)
            if output.is_file():
                kept = keep / f"{case.name}.json"
                shutil.copyfile(output, kept)
        written = output.is_file()
        peak = run.get("peak_mb")
        base = dict(case=case.name, kind=case.kind, seconds=round(run["seconds"], 3), limit=case.time_limit,
                    solution=str(kept) if kept else None, log=tail,
                    peak_mb=round(peak, 1) if isinstance(peak, (int, float)) else None,
                    slept=round(run.get("slept", 0.0), 3), exit_code=run["code"], signal=run["signal"],
                    output_bytes=output.stat().st_size if written else None,
                    output_sha256=_file_digest(output) if written else None, first_feasible_s=_first_feasible(log))

        def result(status, message, objective=None, claimed=None, checked=False, **checker):
            return RunResult(status=status, message=message, objective=objective, claimed=claimed,
                             checked=checked, **base, **checker)

        if run["timed_out"]:
            return result(TIMEOUT, f"Time limit exceeded ({case.time_limit} s)")
        if peak is not None and peak > MEMORY_MB:
            return result(MEMORY, f"Out of memory (limit {MEMORY_MB} MB, peak {run['peak_mb']:.0f} MB)")
        if run["signal"]:
            return result(CRASH, f"Killed by signal {run['signal']}" + (f": {_last_line(tail)[:200]}" if tail else ""))
        if run["code"]:
            return result(CRASH, f"Exited with code {run['code']}" + (f": {_last_line(tail)[:200]}" if tail else ""))
        if not output.is_file():
            return result(NO_OUTPUT, "The algorithm wrote no solution file")
        if output.stat().st_size > MAX_SOLUTION_BYTES:
            return result(TOO_LARGE, f"The solution file exceeds the {MAX_SOLUTION_BYTES // 2**20} MiB limit "
                                     f"({output.stat().st_size} bytes > {MAX_SOLUTION_BYTES})")
        try:
            solution = json.loads(output.read_bytes())
        except ValueError:
            return result(INVALID_JSON, "The solution is not valid JSON")
        if not isinstance(solution, dict):
            return result(INVALID_JSON, "The solution is not a JSON object")
        claimed = solution.get("objective_value")
        if isinstance(claimed, bool) or not isinstance(claimed, (int, float)) or not math.isfinite(claimed):
            return result(INVALID_JSON, "No numeric objective_value")
        claimed = float(claimed)
        judged = judge(python, checker, case.path, output, claimed, deadline=deadline)
        return result(judged["status"], judged["message"], judged["objective"], claimed,
                      checked=isinstance(checker, (str, Path)),
                      verifier_count=judged.get("verifier_count", 0),
                      checker_seconds=judged["seconds"], checker_mb=judged["peak_mb"])


def evaluate(source: str, cases: Sequence[Case], *, slug: str, python: str, checker,
             workers: int = 2, keep: Path | None = None, deadline: float | None = None) -> Report:
    """Evaluate in case order; `checker` as in judge(). An optional absolute wall-clock deadline aborts the batch,
    including queued cases."""
    with tempfile.TemporaryDirectory(prefix="fora-prog-") as scratch:
        program = Path(scratch) / "solve.py"
        program.write_text(source)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(run_case, program, c, slug=slug, python=python, checker=checker, keep=keep,
                                   deadline=deadline)
                       for c in cases]
            report = Report([f.result() for f in futures])
            _remaining(float("inf"), deadline)
            return report


def run_helper(python: str, script: Path, args: list[str], *, timeout: float, cwd: Path | None = None) -> dict:
    """Run a framework helper script (A5 verifier, A4 cut validator, generators) in the algorithm
    environment, with the same thread and memory caps. Returns code, seconds, timed_out, output (tail)."""
    with tempfile.TemporaryDirectory(prefix="fora-helper-") as scratch:
        root = Path(scratch)
        log = root / "log.txt"
        env = candidate_env(python, "helper", int(timeout), root)
        # Helpers live beside fora/types.py. Prepending that folder can shadow stdlib types
        # before the script even starts in the Linux sandbox.
        env["PYTHONSAFEPATH"] = "1"
        run = run_process([python, str(script), *map(str, args)], cwd=cwd or root, env=env, limit=timeout, log=log,
                          memory_mb=MEMORY_MB)
        return run | {"output": _tail(log)}
