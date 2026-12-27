"""Shared state of one OpenEvolve job (A3 or A4). Standard library only: used by the framework
(fora.evolve_run, Python 3.14) and by the evolve worker and its pool processes (Python 3.12).
Owner: SEARCH agent.

Layout of a job folder `<out>/`:
    job.json          the job (written by fora.evolve_run)
    evals/<d>.json    one record per distinct evaluated program (d = digest of its code): code, metrics,
                      artifacts, phase. Written by the evaluator in whichever process evaluated it, so the
                      ranking survives a killed worker.
    calls.count       model calls made (file-locked counter; enforces the job's max_calls)
    result.json       ranked programs, phases, status (rewritten after every child and at the end)
    phase<k>-<name>/  OpenEvolve output of a phase (logs, checkpoints, best/)

Test hook: FORA_FAKE_REPLIES=<json file> makes every process of the worker answer model calls from a
script instead of the network: {"a3": [reply, ...], "a4": [...], "_delays": [seconds per call, ...]}.
Replies are consumed in order across processes (a cursor file next to the script).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

FAKE_ENV = "FORA_FAKE_REPLIES"
JOB_ENV = "FORA_EVOLVE_JOB"
MAX_RANKED = 30


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_json(path: Path, data) -> None:
    """Atomic write (tmp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def load_job(path: str | Path | None = None) -> dict:
    path = path or os.environ.get(JOB_ENV)
    if not path:
        raise RuntimeError(f"no job: pass a job path or set {JOB_ENV}")
    return json.loads(Path(path).read_text())


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# ----------------------------------------------------------------------------------- model-call budget


def calls_path(out: Path) -> Path:
    return Path(out) / "calls.count"


def take_call(out: Path, max_calls: int) -> bool:
    """Reserve one model call; False once max_calls are used (across all processes of the job)."""
    with _locked(calls_path(out).with_suffix(".lock")):
        used = calls_made(out)
        if used >= max_calls:
            return False
        calls_path(out).write_text(str(used + 1))
        return True


def calls_made(out: Path) -> int:
    try:
        return int(calls_path(out).read_text().strip() or 0)
    except (OSError, ValueError):
        return 0


# ------------------------------------------------------------------------------------------ evaluations


def evals_dir(out: Path) -> Path:
    return Path(out) / "evals"


def cached_eval(out: Path, code: str) -> dict | None:
    return read_json(evals_dir(out) / f"{digest(code)}.json")


def save_eval(out: Path, code: str, metrics: dict, artifacts: dict, phase: str, extra: dict | None = None) -> dict:
    record = {"digest": digest(code), "code": code, "metrics": metrics, "artifacts": artifacts,
              "phase": phase, "time": time.time(), **(extra or {})}
    write_json(evals_dir(out) / f"{record['digest']}.json", record)
    return record


def score_of(record: dict) -> float:
    value = (record.get("metrics") or {}).get("combined_score", 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def ranked(out: Path) -> list[dict]:
    """Every distinct evaluated program, best first (ties: earliest first)."""
    rows = []
    folder = evals_dir(out)
    if folder.is_dir():
        for path in folder.glob("*.json"):
            record = read_json(path)
            if isinstance(record, dict) and "code" in record:
                rows.append(record)
    rows.sort(key=lambda r: (-score_of(r), r.get("time", 0.0)))
    return rows


def summary(out: Path, job: dict, *, status: str, phases: list[dict], error: str | None = None) -> dict:
    """The result.json content: ranked programs (code included), the seed, phases, calls."""
    rows = ranked(out)
    seed_digest = digest(job["seed_program"])
    seed = next((r for r in rows if r["digest"] == seed_digest), None)
    return {
        "status": status,  # running | done | partial | error
        "mode": job.get("mode"),
        "role": job.get("role"),
        "seed": {"digest": seed_digest, "metrics": seed["metrics"] if seed else None},
        "programs": [{k: r.get(k) for k in ("digest", "code", "metrics", "artifacts", "phase")}
                     | ({"alns": r["alns"]} if r.get("alns") else {})  # an alns search's diagnostics (plan task 11)
                     for r in rows[:MAX_RANKED]],
        "evaluated": len(rows),
        "phases": phases,
        "calls": calls_made(out),
        "error": error,
        "time": time.time(),
    }


# ------------------------------------------------------------------------------------------- test hook


class ScriptExhausted(RuntimeError):
    """The fake model script has no reply left for a role (test hook)."""


def fake_responder(script_path: str):
    """A responder for fora.llm.set_responder that answers from a JSON script shared by all processes."""
    script = Path(script_path)
    cursor = script.with_name(script.name + ".pos")

    def respond(role: str, messages: list[dict], model: str) -> str:
        data = json.loads(script.read_text())
        base = role.split(":")[0]
        with _locked(cursor.with_name(cursor.name + ".lock")):
            pos = read_json(cursor, {}) or {}
            index = pos.get(base, 0)
            replies = data.get(base, [])
            if index >= len(replies):
                raise ScriptExhausted(f"fake script has no reply left for {base!r}")
            pos[base] = index + 1
            total = pos.get("_all", 0)
            pos["_all"] = total + 1
            write_json(cursor, pos)
        delays = data.get("_delays") or []
        if total < len(delays) and delays[total]:
            time.sleep(float(delays[total]))
        return replies[index]

    return respond


def install_fake_responder() -> bool:
    """Install the scripted responder in this process when FORA_FAKE_REPLIES is set."""
    path = os.environ.get(FAKE_ENV)
    if not path:
        return False
    from fora import llm

    llm.set_responder(fake_responder(path))
    return True


# ----------------------------------------------------------------------------------------- process tree


def descendants(pid: int, min_depth: int = 1, *, strict: bool = False) -> list[int]:
    """Processes below `pid` (by parent links, so also those in their own sessions), at least `min_depth`
    levels down (1 = children)."""
    try:
        listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True,
                                 check=strict, timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        if strict:
            raise MemoryError("process tree unavailable") from exc
        return []
    children: dict[int, list[int]] = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    if strict and not children:
        raise MemoryError("process list empty")
    found, stack = [], [(pid, 0)]
    while stack:
        parent, depth = stack.pop()
        for child in children.get(parent, []):
            if depth + 1 >= min_depth:
                found.append(child)
            stack.append((child, depth + 1))
    return found


def kill_pids(pids) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
