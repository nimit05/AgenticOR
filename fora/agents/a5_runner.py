"""A5 helper script, run in the ALGORITHM environment through engine.run_helper (never imported by the
framework). Standard library only; the modules it loads (A5's verifier and tiny-case module, written by a
model from the specification alone) may use numpy. Owner: A5 agent.

    python a5_runner.py verify <verifier.py> <jobs.json> <out.json> <seconds per job>
        jobs.json = [{"key", "instance", "solution"}] (paths). Writes {key: {"feasible", "objective",
        "violations", "error"}}; one job's crash or timeout never stops the others.
    python a5_runner.py tiny <tiny.py> <out_dir> <out.json>
        Calls tiny_instances(), writes each instance to out_dir/<name>.json and
        {"cases": [{"name", "file", "why"}], "error"} to out.json.
    python a5_runner.py brute <tiny.py> <instance.json> <out.json> <solution_out.json>
        Calls brute_force(instance); writes {"feasible", "objective", "why", "solution" (path or null),
        "error"} and the optimal solution, if any, to solution_out.json.
"""

import importlib.util
import json
import math
import os
import re
import signal
import sys
import traceback
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]  # model modules must not see ours

MAX_VIOLATIONS, MAX_CHARS = 20, 300


class Timeout(Exception):
    pass


def _alarm(seconds: float) -> None:
    def handler(*_):
        raise Timeout(f"did not finish within {seconds:g} s")

    signal.signal(signal.SIGALRM, handler)
    signal.alarm(max(1, int(math.ceil(seconds))))


def _load(path: str):
    spec = importlib.util.spec_from_file_location("a5_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _error(error: BaseException) -> str:
    text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    return text[-1500:]


def _number(value):
    if value is None or isinstance(value, bool) or type(value).__name__ == "bool_":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _flag(value):
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return bool(value)
    return None


def _write(path: str, data) -> None:
    with open(path, "w") as file:
        json.dump(data, file, default=_plain, allow_nan=False)


def _verdict(result) -> dict:
    if not isinstance(result, dict):
        return {"feasible": None, "objective": None, "violations": [],
                "error": f"verify returned {type(result).__name__}, not a dict"}
    feasible = _flag(result.get("feasible"))
    violations = result.get("violations") or []
    if not isinstance(violations, (list, tuple)):
        violations = [violations]
    violations = [str(v)[:MAX_CHARS] for v in violations][:MAX_VIOLATIONS]
    error = None if feasible is not None else "verify returned no boolean 'feasible'"
    return {"feasible": feasible, "objective": _number(result.get("objective")), "violations": violations,
            "error": error}


def verify(module_path: str, jobs_path: str, out_path: str, per_job: str) -> None:
    with open(jobs_path) as file:
        jobs = json.load(file)
    out = {}
    try:
        function = _load(module_path).verify
    except BaseException as error:  # noqa: BLE001 - report everything, including SystemExit
        message = "the verifier module failed to load: " + _error(error)
        _write(out_path, {job["key"]: {"feasible": None, "objective": None, "violations": [], "error": message}
                          for job in jobs})
        return
    for job in jobs:
        try:
            _alarm(float(per_job))
            with open(job["instance"]) as file:
                instance = json.load(file)
            with open(job["solution"]) as file:
                solution = json.load(file)
            result = function(instance, solution)
            signal.alarm(0)
            out[job["key"]] = _verdict(result)
        except BaseException as error:  # noqa: BLE001
            signal.alarm(0)
            out[job["key"]] = {"feasible": None, "objective": None, "violations": [], "error": _error(error)}
        _write(out_path, out)  # partial results survive a hard kill
    _write(out_path, out)


def tiny(module_path: str, out_dir: str, out_path: str) -> None:
    try:
        _alarm(120)
        rows = _load(module_path).tiny_instances()
        signal.alarm(0)
        if not isinstance(rows, (list, tuple)) or not rows:
            raise ValueError(f"tiny_instances() returned {type(rows).__name__}, expected a non-empty list")
        folder = Path(out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        cases, seen = [], set()
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("instance"), dict):
                raise ValueError(f"tiny_instances()[{index}] must be a dict with an 'instance' dict")
            name = re.sub(r"[^a-z0-9_]+", "_", str(row.get("name") or "").lower()).strip("_")[:40] or f"case{index + 1}"
            while name in seen:
                name += f"_{index + 1}"
            seen.add(name)
            path = folder / f"{name}.json"
            _write(str(path), row["instance"])
            cases.append({"name": name, "file": str(path), "why": str(row.get("why") or "")[:500]})
        _write(out_path, {"cases": cases, "error": None})
    except BaseException as error:  # noqa: BLE001
        signal.alarm(0)
        _write(out_path, {"cases": [], "error": _error(error)})


def brute(module_path: str, instance_path: str, out_path: str, solution_path: str) -> None:
    try:
        function = _load(module_path).brute_force
        with open(instance_path) as file:
            instance = json.load(file)
        result = function(instance)
        if not isinstance(result, dict):
            raise ValueError(f"brute_force returned {type(result).__name__}, expected a dict")
        feasible = _flag(result.get("feasible"))
        if feasible is None:
            raise ValueError("brute_force returned no boolean 'feasible'")
        solution = result.get("solution")
        written = None
        if feasible:
            if not isinstance(solution, dict):
                raise ValueError("brute_force says feasible but returned no solution dict")
            _write(solution_path, solution)
            written = solution_path
        _write(out_path, {"feasible": feasible, "objective": _number(result.get("objective")),
                          "why": str(result.get("why") or "")[:500], "solution": written, "error": None})
    except BaseException as error:  # noqa: BLE001
        _write(out_path, {"feasible": None, "objective": None, "why": "", "solution": None, "error": _error(error)})


COMMANDS = {"verify": (verify, 4), "tiny": (tiny, 3), "brute": (brute, 4)}

if __name__ == "__main__":
    name, *arguments = sys.argv[1:] or [""]
    if name not in COMMANDS or len(arguments) != COMMANDS[name][1]:
        raise SystemExit(__doc__)
    COMMANDS[name][0](*arguments)
