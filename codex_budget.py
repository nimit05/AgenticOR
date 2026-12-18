"""Weekly Codex usage limit for FrontierOR's local CLIProxy requests."""

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

WEEKLY_POINTS = 10
WEEK_MINUTES = 7 * 24 * 60
STATE_DIR = Path.home() / ".local" / "state" / "frontieror"


class BudgetStop(RuntimeError):
    """No further requests are permitted."""


def _rpc(server, method, request_id, params=None):
    message = {"method": method, "id": request_id}
    if params is not None:
        message["params"] = params
    server.stdin.write(json.dumps(message) + "\n")
    server.stdin.flush()
    for line in server.stdout:
        response = json.loads(line)
        if response.get("id") == request_id:
            if "error" in response:
                break
            return response["result"]
    raise BudgetStop("Codex usage check failed or timed out")


def _read_meter():
    """Read account metadata and limits without sending a prompt or opening auth files."""
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "CODEX_HOME", "TMPDIR", "USER")
        if k in os.environ
    }
    with subprocess.Popen(
        ["codex", "app-server", "--listen", "stdio://"],
        cwd=STATE_DIR,
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as server:
        timer = threading.Timer(20, server.kill)
        timer.start()
        try:
            _rpc(
                server,
                "initialize",
                1,
                {"clientInfo": {"name": "frontieror", "version": "1"}},
            )
            server.stdin.write('{"method":"initialized"}\n')
            account = _rpc(server, "account/read", 2, {"refreshToken": False})[
                "account"
            ]
            limits = _rpc(server, "account/rateLimits/read", 3)
        finally:
            timer.cancel()
            server.kill()
    if account.get("type") != "chatgpt" or not account.get("email"):
        raise BudgetStop("A signed-in Codex ChatGPT account is required")
    identity = json.dumps([account["email"], account.get("workspaceName")])
    fingerprint = hashlib.sha256(identity.encode()).hexdigest()
    bucket = limits["rateLimitsByLimitId"]["codex"]
    weekly = [
        bucket.get(k)
        for k in ("primary", "secondary")
        if (bucket.get(k) or {}).get("windowDurationMins") == WEEK_MINUTES
    ]
    if len(weekly) != 1:
        raise BudgetStop("No unambiguous weekly Codex usage meter")
    window = weekly[0]
    return fingerprint, window["usedPercent"], window["resetsAt"]


def _snapshot(*, initialize=False):
    """Called under the lock. A restart or lower reading cannot reopen a spent budget."""
    try:
        identity, used, reset = _read_meter()
        now = time.time()
        if type(used) not in (float, int) or not 0 <= used <= 100:
            raise BudgetStop("Invalid weekly usage reading")
        if type(reset) is not int or not now < reset <= now + WEEK_MINUTES * 60 + 60:
            raise BudgetStop("Stale or invalid weekly reset time")
        path = STATE_DIR / "codex-weekly.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            if saved["account"] != identity:
                raise BudgetStop(
                    "Codex account changed. Check the CLIProxy account before continuing."
                )
            prior = saved["reset"]
            if type(prior) is not int or prior <= 0:
                raise BudgetStop("Invalid saved weekly reset time")
            # The CLI converts a remaining duration to a timestamp and may
            # round differently on successive polls. Keep the original anchor.
            if abs(prior - reset) <= 60:
                reset = prior
                start, peak = saved["start"], saved["peak"]
                if (
                    any(type(p) not in (int, float) for p in (start, peak))
                    or not 0 <= start <= peak <= 100
                ):
                    raise BudgetStop("Invalid weekly budget state")
                used = max(used, peak)
            elif prior > now or reset < prior:
                raise BudgetStop("Unexpected change to the Codex reset date")
            else:
                # A call spanning the weekly boundary must count against the new week.
                start = 0
        elif initialize:
            start = used
        else:
            raise BudgetStop(
                "Missing weekly budget. Initialize it with python3 codex_budget.py --init"
            )
        record = {"account": identity, "reset": reset, "start": start, "peak": used}
        with tempfile.NamedTemporaryFile(mode="w", dir=STATE_DIR, delete=False) as temp:
            json.dump(record, temp)
        os.replace(temp.name, path)
        return used, min(start + WEEKLY_POINTS, 100), reset
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        subprocess.SubprocessError,
    ) as exc:
        raise BudgetStop(
            "Cannot verify the weekly Codex budget. Model requests stopped."
        ) from exc


@contextmanager
def _exclusive():
    # The starter can run multiple jobs or processes against the same allowance.
    import fcntl

    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE_DIR / "codex-weekly.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def guard(url):
    """Serialize local CLIProxy requests across problems and meter both sides of each call."""
    configured = os.environ.get("CLIPROXY_BASE_URL", "").rstrip("/")
    if url.port != 8317 and not (
        configured and url.geturl().startswith(configured + "/")
    ):
        yield
        return
    with _exclusive():
        used, cutoff, reset = _snapshot()
        if used >= cutoff:
            raise BudgetStop(
                f"Weekly Codex budget reached ({used}% used, stop at {cutoff}%). "
                f"Resets {datetime.fromtimestamp(reset).astimezone().isoformat()}"
            )
        try:
            yield
        finally:
            _snapshot()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init",
        action="store_true",
        help="Set the first baseline, preserving existing limits",
    )
    args = parser.parse_args()
    with _exclusive():
        used, cutoff, reset = _snapshot(initialize=args.init)
    print(
        f"Weekly Codex usage {used}%, FrontierOR stop at {cutoff}%, "
        f"{max(0, cutoff - used)} percentage points left. "
        f"Resets {datetime.fromtimestamp(reset).astimezone().isoformat()}"
    )
