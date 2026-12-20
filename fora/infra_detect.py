"""Measures instances in the ALGORITHM environment: size, main dimensions, the framework's schema features
and A6's feature detector. Framework helper used by fora.coverage (run through fora.engine.run_helper);
standard library only, never imported by the framework.

    python infra_detect.py <jobs.json> <out.json> [<detector.py>]

jobs.json is {"cases": [{"name": str, "path": str}], "schema": [{"id": str, "path": str, "mode": str}]}.
For each case it writes into out.json (rewritten after every case, so a timeout keeps the finished ones):
    name -> {"bytes": int, "entities": int, "dims": {path: count}, "schema": {id: bool},
             "detected": {id: bool} | None, "error": str | None}
`entities` counts every list element and object entry (recursively); `dims` holds the largest list
lengths and id-keyed object sizes by path ("a.b[]" for list elements). A schema feature is exercised when
some value at its path is present and not null/empty ("present") or is true ("true") or false ("false").
`detect(instance) -> {feature id: bool}` is A6's detector; its errors are reported per case.
"""

import json
import os
import re
import runpy
import sys
import traceback

_ID = re.compile(r"[A-Za-z_]{0,12}[-_]?\d+")


def _is_map(d: dict) -> bool:
    keys = [str(k) for k in d]
    return bool(keys) and (all(_ID.fullmatch(k) for k in keys) or len(keys) > 12)


def measure(instance) -> tuple[int, dict]:
    """(entities, dims): iterative walk, safe on deep or large instances."""
    entities, dims = 0, {}
    stack = [(instance, "")]
    while stack:
        value, path = stack.pop()
        if isinstance(value, list):
            entities += len(value)
            key = f"{path}[]"
            dims[key] = max(dims.get(key, 0), len(value))
            stack.extend((v, key) for v in value if isinstance(v, (list, dict)))
        elif isinstance(value, dict):
            entities += len(value)
            if _is_map(value):
                key = f"{path}{{}}"
                dims[key] = max(dims.get(key, 0), len(value))
                stack.extend((v, key) for v in value.values() if isinstance(v, (list, dict)))
            else:
                for k, v in value.items():
                    if isinstance(v, (list, dict)):
                        stack.append((v, f"{path}.{k}" if path else str(k)))
    top = dict(sorted(((k, v) for k, v in dims.items() if v >= 2), key=lambda kv: -kv[1])[:6])
    return entities, top


def values_at(instance, path: str) -> list:
    """All values at a dotted path; "x[]" steps into list elements. A missing key yields nothing."""
    current = [instance]
    for part in [p for p in path.split(".") if p]:
        many = part.endswith("[]")
        key = part[:-2] if many else part
        step = []
        for value in current:
            if key:
                if not isinstance(value, dict) or key not in value:
                    continue
                value = value[key]
            if many:
                if isinstance(value, list):
                    step.extend(value)
            else:
                step.append(value)
        current = step
    return current


def exercised(instance, path: str, mode: str) -> bool:
    values = values_at(instance, path)
    if mode == "true":
        return any(v is True for v in values)
    if mode == "false":
        return any(v is False for v in values)
    return any(v is not None and v != [] and v != {} and v != "" and v is not False for v in values)


def main(argv: list[str]) -> int:
    jobs_file, out_file = argv[1], argv[2]
    detector_file = os.path.abspath(argv[3]) if len(argv) > 3 else None
    with open(jobs_file) as file:
        jobs = json.load(file)
    detect, load_error = None, None
    if detector_file:
        try:
            detect = runpy.run_path(detector_file, run_name="fora_detector")["detect"]
        except BaseException as error:  # noqa: BLE001 - reported, the schema features still count
            load_error = f"{type(error).__name__}: {str(error)[:300]}"
    results = {}
    for case in jobs["cases"]:
        row = {"bytes": 0, "entities": 0, "dims": {}, "schema": {}, "detected": None, "error": load_error}
        try:
            row["bytes"] = os.path.getsize(case["path"])
            with open(case["path"]) as file:
                instance = json.load(file)
            row["entities"], row["dims"] = measure(instance)
            row["schema"] = {f["id"]: exercised(instance, f["path"], f.get("mode", "present")) for f in jobs["schema"]}
            if detect is not None:
                found = detect(instance)
                if isinstance(found, dict):
                    row["detected"] = {str(k): bool(v) for k, v in found.items()}
                else:
                    row["error"] = f"detect() returned {type(found).__name__}, not a dict"
        except BaseException as error:  # noqa: BLE001
            frames = traceback.extract_tb(error.__traceback__)
            where = f" (line {frames[-1].lineno})" if frames else ""
            row["error"] = f"{type(error).__name__}: {str(error)[:300]}{where}"
        results[case["name"]] = row
        with open(out_file, "w") as file:
            json.dump(results, file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
