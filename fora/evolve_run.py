"""Framework side of the OpenEvolve searches (A3, A4): write the job, run the evolve worker in the
Python 3.12 environment with a timeout, kill its whole process tree on timeout, read back the ranked
programs (result.json, or the per-program evaluation records when the worker was killed) and charge the
model calls it made to ctx.budget. Standard library only. Owner: SEARCH agent.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from fora import evolve_store
from fora.types import Budget, Case, Context

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEARCH_SECONDS = 6 * 3600  # when the problem has no wall-clock deadline
MIN_SEARCH_SECONDS = 15  # below this a search cannot evaluate its seed and one child


def search_seconds(ctx: Context) -> float:
    """Wall clock a search may use: what is left of the budget it was given. The coordinator already
    moves the deadline it passes to keep the release-check reserve and room for the comparison."""
    remaining = ctx.budget.remaining_s()
    if remaining == float("inf"):
        return float(DEFAULT_SEARCH_SECONDS)
    return remaining


def charge(budget: Budget, role: str, calls: int) -> None:
    """Record calls the worker already made (they happened, so they count even past the deadline)."""
    if calls <= 0:
        return
    base = role.split(":")[0]
    budget.add(base, calls)


def search_seed(ctx: Context, role: str) -> int:
    return int(evolve_store.digest(f"{ctx.run_dir}:{role}"), 16) % (2**31 - 1)


def eval_timeout(cases: list[Case], workers: int, extra: float = 0.0) -> int:
    """Upper bound for one evaluation in OpenEvolve: every case at its limit plus checker time (a capped
    evaluation still finishes in the background and its record is kept)."""
    total = sum(c.time_limit + 60 for c in cases)
    first = cases[0].time_limit + 60 if cases else 0
    return int(first + (total - first) / max(1, workers) + extra + 60)


def kill_tree(pid: int) -> None:
    """SIGKILL the worker, its process group and every descendant (solver runs start their own sessions)."""
    victims = evolve_store.descendants(pid)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    evolve_store.kill_pids([pid, *victims])


def _bounded_wait(process, timeout, limit):
    """A dedicated A3 session owns this process and its descendants, including child sessions."""
    from fora import memwatch
    end = time.monotonic() + timeout
    while process.poll() is None:
        resident = memwatch.footprint_mb(os.getpid())
        worker = memwatch.footprint_mb(process.pid)
        children = evolve_store.descendants(process.pid, strict=True)
        if resident is None or worker is None:
            if process.poll() is None:
                raise MemoryError("memory monitor unavailable")
            break
        total = resident + worker
        for child in children:
            amount = memwatch.footprint_mb(child)
            if amount is None:
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    continue
                raise MemoryError("child memory unavailable")
            total += amount
        if total >= limit:
            raise MemoryError("memory guard")
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        try:
            return process.wait(timeout=min(0.25, remaining))
        except subprocess.TimeoutExpired:
            continue
    return process.returncode


def run_job(job: dict, ctx: Context, *, timeout: float) -> dict:
    """Run one evolve job to completion or timeout. Returns the result (fora.evolve_store.summary fields
    plus timed_out, exit_code, seconds); the worker's calls are charged to ctx.budget under job["role"]."""
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    from fora import combined
    policy = combined.author_policy(ctx.settings)
    if policy and policy.iterative_search:
        job["compact"] = True
    if "screen" not in job:  # progressive evaluation in fora.evolve_eval ([selection] in fora.toml)
        from fora.selection import Policy

        job["screen"] = Policy.from_settings(ctx.settings).screen_config()
    timeout = max(5.0, float(timeout))
    tags = getattr(ctx, "tags", None)  # a combined run's job (fora.tasks.JobContext): its calls name task and side
    if tags:
        job["tags"] = tags
    margin = min(120.0, max(3.0, 0.1 * timeout))
    job.setdefault("deadline", time.time() + timeout - margin)
    job_path = out / "job.json"
    evolve_store.write_json(job_path, job)
    for stale in (out / "result.json", evolve_store.calls_path(out)):
        stale.unlink(missing_ok=True)
    # Cached evaluations are keyed by code only: they are valid within one job (its cases and references), never
    # for a later job in the same folder (an improve phase run again regenerates its training cases).
    shutil.rmtree(evolve_store.evals_dir(out), ignore_errors=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    command = [str(ctx.settings.evolve_python), "-m", "fora.evolve_worker", str(job_path)]
    start = time.time()
    timed_out, code, memory_stop = False, None, None
    with (out / "worker.log").open("ab") as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = (_bounded_wait(process, timeout, job["session_memory_mb"]) if job.get("session_memory_mb")
                    else process.wait(timeout=timeout))
        except MemoryError as err:
            memory_stop = str(err)
            kill_tree(process.pid)
            code = process.wait()
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree(process.pid)
            code = process.wait()
        finally:
            if process.poll() is None:
                kill_tree(process.pid)
                process.wait()
    calls = evolve_store.calls_made(out)
    charge(ctx.budget, job["role"], calls)
    if tags:
        ctx.settle(job["role"], since=start)  # refunds (bounded) what the provider never answered
    result = evolve_store.read_json(out / "result.json")
    if memory_stop or timed_out or not isinstance(result, dict) or result.get("status") == "running":
        phases = result.get("phases", []) if isinstance(result, dict) else []
        status = "partial" if timed_out or isinstance(result, dict) else "error"
        error = None if isinstance(result, dict) else f"the worker wrote no result (exit {code}); see worker.log"
        result = evolve_store.summary(out, job, status=status, phases=phases, error=error)
    if memory_stop:
        result["memory_stop"] = memory_stop
    result.update(timed_out=timed_out, exit_code=code, seconds=round(time.time() - start, 1), calls=calls)
    evolve_store.write_json(out / "result.json", result)
    ctx.log(f"{job['role']}: search finished ({result['status']}, {calls} model calls, "
            f"{result['evaluated']} programs, {result['seconds']} s)")
    return result
