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
# The same account reported an early window change on 20 December.
# Charge the entire replacement reading to both windows until the old one ends.
DEC22_RESET = 1797911787
DEC27_RESET = 1798321976
ASTRA = "gpt-6.3-astra"
SOL = "gpt-6.2-sol"
MODELS = frozenset({ASTRA, SOL})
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


def _snapshot(*, initialize=False, extra_points=None):
    """Called under the lock. A restart or lower reading cannot reopen a spent budget."""
    try:
        identity, used, reset = _read_meter()
        now = time.time()
        if type(used) not in (float, int) or not 0 <= used <= 100:
            raise BudgetStop("Invalid weekly usage reading")
        if type(reset) is not int or not now < reset <= now + WEEK_MINUTES * 60 + 60:
            raise BudgetStop("Stale or invalid weekly reset time")
        path = STATE_DIR / "codex-weekly.json"
        extra = 0
        overlap = None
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
            if prior == DEC22_RESET and abs(reset - DEC27_RESET) <= 60:
                overlap = saved.get("overlap", {"base": saved["peak"], "peak": 0})
                base = overlap["base"]
                if (
                    saved["start"] != 4
                    or saved.get("extra_points") not in (10, 15, 25, 35, 45)
                    or not 22 <= base <= saved["peak"] <= 100
                    or not 0 <= overlap["peak"] <= 100
                    or min(100, base + overlap["peak"]) != saved["peak"]
                ):
                    raise BudgetStop("Invalid overlapping weekly usage record")
                used = max(used, overlap["peak"])
                if now < prior:
                    start, reset = saved["start"], prior
                    overlap = {"base": base, "peak": used}
                    used = min(100, base + used)
                    extra = saved["extra_points"]
                    if extra_points is not None and not (
                        extra_points == extra
                        or (extra == 10 and extra_points == 15 and 24 <= used < 29)
                        or (extra == 10 and extra_points == 25 and 24 <= used < 39)
                        or (extra == 25 and extra_points == 35 and used >= 39)
                        or (extra == 35 and extra_points == 45 and 49 <= used < 59)
                    ):
                        raise BudgetStop("Outside approved December extension")
                else:
                    start, reset, overlap = 0, DEC27_RESET, None
                    if extra_points is not None:
                        raise BudgetStop("Do not transfer the December extension")
            elif "overlap" in saved and now < DEC27_RESET:
                raise BudgetStop("Unexpected change during overlapping usage windows")
            elif abs(prior - reset) <= 60:
                reset = prior
                start, peak = saved["start"], saved["peak"]
                extra = saved.get("extra_points", 0)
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
        if extra_points is not None:
            extra = extra_points
        if type(extra) is not int or not 0 <= extra <= 100 - WEEKLY_POINTS:
            raise BudgetStop("Invalid weekly allowance extension")
        record = {
            "account": identity,
            "reset": reset,
            "start": start,
            "peak": used,
            "extra_points": extra,
        }
        cutoff = min(start + WEEKLY_POINTS + extra, 100)
        if overlap is not None:
            record["overlap"] = overlap
            # The temporary December authorizations expire at DEC22_RESET.
            # Keep the full second-window peak against its normal 10% ceiling.
            if extra not in (25, 35, 45):
                cutoff = min(cutoff, overlap["base"] + WEEKLY_POINTS)
        with tempfile.NamedTemporaryFile(mode="w", dir=STATE_DIR, delete=False) as temp:
            json.dump(record, temp)
        os.replace(temp.name, path)
        return used, cutoff, reset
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
def guard(url, model=ASTRA):
    """Serialize local CLIProxy requests across problems and meter both sides of each call."""
    configured = os.environ.get("CLIPROXY_BASE_URL", "").rstrip("/")
    if url.port != 8317 and not (
        configured and url.geturl().startswith(configured + "/")
    ):
        yield
        return
    with _exclusive():
        used, cutoff, reset = _snapshot()
        if model == SOL:
            if reset != DEC22_RESET or cutoff != 59 or used < 49:
                raise BudgetStop("No active December Sol allowance")
        elif reset == DEC22_RESET:
            # The final ten points are reserved for Sol alone.
            cutoff = min(cutoff, 49)
        if used >= cutoff:
            raise BudgetStop(
                f"Weekly Codex budget reached ({used}% used, stop at {cutoff}%). "
                f"Resets {datetime.fromtimestamp(reset).astimezone().isoformat()}"
            )
        try:
            yield
        except BaseException:
            # A simultaneous meter outage must not turn a fatal request error
            # (for example failed authentication) into a routine budget stop.
            try:
                _snapshot()
            except BudgetStop:
                raise RuntimeError(
                    "Model request and usage check both failed"
                ) from None
            raise
        else:
            _snapshot()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--init",
        action="store_true",
        help="Set the first baseline, preserving existing limits",
    )
    parser.add_argument(
        "--extra-points",
        type=int,
        help="Set the total extra percentage points for this window only. Repeating the same value does not stack.",
    )
    args = parser.parse_args()
    with _exclusive():
        used, cutoff, reset = _snapshot(
            initialize=args.init, extra_points=args.extra_points
        )
    print(
        f"Weekly Codex usage {used}%, FrontierOR stop at {cutoff}%, "
        f"{max(0, cutoff - used)} percentage points left. "
        f"Resets {datetime.fromtimestamp(reset).astimezone().isoformat()}"
    )
