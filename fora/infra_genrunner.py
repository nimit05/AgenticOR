"""Runs a model-written instance generator in the ALGORITHM environment. Framework helper used by
fora.instances (run through fora.engine.run_helper); standard library only, never imported by the framework.
Owner: INFRA agent.

    python infra_genrunner.py <generator.py> <jobs.json> <out_dir>

jobs.json is [{"name": str, "seed": int, "scale": float}, ...]. For each job it calls generate(seed, scale)
and writes <out_dir>/<name>.json (the instance), <name>.witness.json (when a witness is returned) and
<name>.status.json ({"ok", "error", "seconds", "witness", "bytes", "deterministic"}) as soon as the job ends,
so a timeout keeps the finished jobs. The first job is run twice to check that the output depends on the
seed only. If the module itself fails to load, <out_dir>/_load.status.json holds the error.
"""

import json
import os
import runpy
import sys
import time
import traceback

MAX_BYTES = 64 * 1024 * 1024  # a generated instance larger than this is refused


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


def _run(generate, job: dict) -> tuple[str, str | None]:
    result = generate(int(job["seed"]), float(job["scale"]))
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
    if len(text) > MAX_BYTES:
        raise ValueError(f"the instance is {len(text) // 2**20} MB; keep it under {MAX_BYTES // 2**20} MB")
    return text, witness_text


def main(argv: list[str]) -> int:
    generator, jobs_file, out = os.path.abspath(argv[1]), argv[2], argv[3]
    with open(jobs_file) as file:
        jobs = json.load(file)
    os.makedirs(out, exist_ok=True)
    try:
        generate = runpy.run_path(generator, run_name="fora_generator")["generate"]
    except BaseException as error:
        _write(os.path.join(out, "_load.status.json"), json.dumps({"ok": False, "error": _error(error, generator)}))
        return 0
    for index, job in enumerate(jobs):
        status = {"ok": False, "error": None, "seconds": None, "witness": False, "bytes": 0, "deterministic": None}
        start = time.monotonic()
        try:
            text, witness = _run(generate, job)
            status["seconds"] = round(time.monotonic() - start, 3)
            _write(os.path.join(out, job["name"] + ".json"), text)
            if witness is not None:
                _write(os.path.join(out, job["name"] + ".witness.json"), witness)
            status.update(ok=True, witness=witness is not None, bytes=len(text))
            if index == 0:
                try:
                    status["deterministic"] = _run(generate, job) == (text, witness)
                except Exception:
                    status["deterministic"] = False
        except BaseException as error:  # report every failure, including SystemExit and MemoryError
            status["seconds"] = round(time.monotonic() - start, 3)
            status["error"] = _error(error, generator)
        _write(os.path.join(out, job["name"] + ".status.json"), json.dumps(status))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
