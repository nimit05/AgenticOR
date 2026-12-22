"""Runs a model-written instance generator in the ALGORITHM environment. Framework helper used by
fora.instances (run through fora.engine.run_helper); standard library only, never imported by the framework.
Owner: INFRA agent.

    python infra_genrunner.py <generator.py> <jobs.json> <out_dir>

jobs.json is [{"name": str, "seed": int, "scale": float}, ...] (contract 1: generate(seed, scale)) or
[{"name": str, "seed": int, "levels": {"size": level, "density": d, "tightness": t, "hardness": h,
"features": ...}}, ...] (contract 2: generate(seed, knobs)). For contract 2 the size level (any level >= 0: 1 is
SIZE_MAX, above 1 is larger still) becomes the multiplier SIZE_MAX ** level (SIZE_MAX is the module's constant,
at least 1; default 4); a "multiple" in the levels is the multiplier itself (at least 1). There is NO size cap: SIZE_MAX calibrates the size axis, and an instance of any size is
written (the generator's own time and the helper's memory are its only bounds). A module whose second parameter is
not named knobs/params/spec gets that multiplier as a plain scale.

A "dimensions" entry in the levels ({path: count}, plan task 3) is passed on as knobs["dimensions"]: the module sets
those dimensions independently of the size knob, and declares the paths it honours in DIMENSIONS ({path: text}),
reported per job as "dimensions" (None when the module declares none).

For each job it writes <out_dir>/<name>.json (the instance), <name>.witness.json (when a witness is
returned) and <name>.status.json ({"ok", "error", "seconds", "witness", "bytes", "deterministic", "knobs",
"measures", "size_max", "dimensions", "peak_mb"}) as soon as the job ends, so a timeout keeps the finished jobs.
peak_mb is this process's resident high-water mark after the job (the generator's own memory, monitored apart from
the solver's and the checker's; None when it cannot be read). The first job is run twice to check that the output
depends on the seed only. If the module itself fails to load, <out_dir>/_load.status.json holds the error.
"""

import json
import os
import runpy
import sys
import time
import traceback

SIZE_MAX_DEFAULT = 4.0  # no cap on SIZE_MAX, on the size level or on the instance's bytes (a case is valid at any size)
AXES = ("density", "tightness", "hardness")


def _plain(value):
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable: use dicts, lists, str, int, float, bool, None")


def _dump(value) -> str:
    return json.dumps(value, default=_plain, allow_nan=False, separators=(",", ":"))


def _error(error: BaseException, path: str) -> str:
    """The error with the generator's own line, where the traceback passes through it."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if os.path.abspath(f.filename) == path]
    where = f" (generator line {frames[-1].lineno}: `{(frames[-1].line or '').strip()[:120]}`)" if frames else ""
    return f"{type(error).__name__}: {str(error)[:400]}{where}"


def _write(path: str, text: str) -> None:
    with open(path, "w") as file:
        file.write(text)


def _size_max(namespace: dict) -> float:
    value = namespace.get("SIZE_MAX", SIZE_MAX_DEFAULT)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return SIZE_MAX_DEFAULT
    return max(1.0, value) if value == value and value != float("inf") else SIZE_MAX_DEFAULT


def _knobs(job: dict, size_max: float) -> dict | None:
    """Contract 2: the knobs a job asks for, with the size level turned into a multiplier."""
    levels = job.get("levels")
    if levels is None:
        return None
    level = max(0.0, float(levels.get("size", 0.0)))  # no upper bound: above 1 asks for more than SIZE_MAX
    knobs = {"size": round(size_max ** level, 4)}
    if levels.get("multiple") is not None:  # an explicit multiplier of the largest public instance (scale ladder)
        knobs["size"] = round(max(1.0, float(levels["multiple"])), 4)
    for axis in AXES:
        knobs[axis] = round(min(1.0, max(0.0, float(levels.get(axis, 0.5)))), 4)
    features = levels.get("features", "all")
    knobs["features"] = features if isinstance(features, (str, list)) else "all"
    dims = levels.get("dimensions")
    if isinstance(dims, dict) and dims:
        knobs["dimensions"] = {str(k): int(v) for k, v in dims.items()
                               if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 1}
    return knobs


def _declared(namespace: dict):
    """The dimension paths the module says it sets from knobs["dimensions"] (its DIMENSIONS), or None."""
    value = namespace.get("DIMENSIONS")
    if isinstance(value, dict):
        return sorted(str(k)[:120] for k in value)[:64]
    if isinstance(value, (list, tuple, set, frozenset)):
        return sorted(str(k)[:120] for k in value)[:64]
    return None


def _peak_mb():
    """This process's resident high-water mark in MB (ru_maxrss: bytes on macOS, KiB elsewhere); None unreadable."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # noqa: BLE001 - no reading is an unknown reading, never 0
        return None
    if not peak:
        return None
    return round(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024, 1)


def _takes_knobs(generate) -> bool:
    code = getattr(generate, "__code__", None)
    names = code.co_varnames[:code.co_argcount] if code else ()
    return len(names) >= 2 and names[1] in ("knobs", "params", "spec", "settings", "config")


def _run(generate, job: dict, knobs: dict | None = None) -> tuple[str, str | None, dict | None]:
    if knobs is None:
        result = generate(int(job["seed"]), float(job["scale"]))
    elif _takes_knobs(generate):
        result = generate(int(job["seed"]), dict(knobs))
    else:
        result = generate(int(job["seed"]), float(knobs["size"]))
    if not isinstance(result, dict) or "instance" not in result:
        keys = f" with keys {sorted(result)[:6]}" if isinstance(result, dict) else ""
        raise TypeError(f"generate must return {{'instance': dict, 'witness': dict or None}}, got "
                        f"{type(result).__name__}{keys}")
    instance, witness = result["instance"], result.get("witness")
    if not isinstance(instance, dict):
        raise TypeError(f"'instance' must be a dict (a JSON object), got {type(instance).__name__}")
    if witness is not None and not isinstance(witness, dict):
        raise TypeError(f"'witness' must be a dict in the solution schema or None, got {type(witness).__name__}")
    try:
        text = _dump(instance)
        witness_text = None if witness is None else _dump(witness)
    except ValueError as error:  # NaN or infinity
        raise ValueError(f"the output is not valid JSON ({error}); NaN and infinity are not allowed") from None
    measures = result.get("measures")
    if not isinstance(measures, dict):
        measures = None
    else:
        measures = {str(k)[:40]: v for k, v in list(measures.items())[:12]
                    if isinstance(v, (int, float, str, bool)) and not (isinstance(v, float) and v != v)}
    return text, witness_text, measures


def main(argv: list[str]) -> int:
    generator, jobs_file, out = os.path.abspath(argv[1]), argv[2], argv[3]
    with open(jobs_file) as file:
        jobs = json.load(file)
    os.makedirs(out, exist_ok=True)
    try:
        namespace = runpy.run_path(generator, run_name="fora_generator")
        generate = namespace["generate"]
    except BaseException as error:
        _write(os.path.join(out, "_load.status.json"), json.dumps({"ok": False, "error": _error(error, generator)}))
        return 0
    size_max = _size_max(namespace)
    declared = _declared(namespace)
    for index, job in enumerate(jobs):
        knobs = _knobs(job, size_max)
        status = {"ok": False, "error": None, "seconds": None, "witness": False, "bytes": 0, "deterministic": None,
                  "knobs": knobs, "measures": None, "size_max": size_max if knobs is not None else None,
                  "dimensions": declared, "peak_mb": None}
        start = time.monotonic()
        try:
            text, witness, measures = _run(generate, job, knobs)
            status["seconds"] = round(time.monotonic() - start, 3)
            _write(os.path.join(out, job["name"] + ".json"), text)
            if witness is not None:
                _write(os.path.join(out, job["name"] + ".witness.json"), witness)
            status.update(ok=True, witness=witness is not None, bytes=len(text), measures=measures)
            if index == 0:
                try:
                    status["deterministic"] = _run(generate, job, knobs)[:2] == (text, witness)
                except Exception:
                    status["deterministic"] = False
        except BaseException as error:  # report every failure, including SystemExit and MemoryError
            status["seconds"] = round(time.monotonic() - start, 3)
            status["error"] = _error(error, generator)
        status["peak_mb"] = _peak_mb()
        _write(os.path.join(out, job["name"] + ".status.json"), json.dumps(status))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
