"""Schema coverage of the datasets (architecture section 3, "A6 generation and difficulty"; section 7).

Two sources of features, both derived from the specification only:
  - schema features (framework, no model): fields of the instance schema that are null, empty, absent or
    always false in every public instance (an optional field or constraint family the public examples never
    exercise), and booleans that are always true there. Ids "S1", "S2", ...
  - statement features (A6's analysis): constraint families, optional fields, structural variations,
    value ranges and edge cases read from the statement, with A6's detector `detect(instance)`. Ids "F1"...

`measure()` runs fora/infra_detect.py in the algorithm environment on any set of cases: bytes, entity count,
main dimensions, schema features exercised and A6's detector verdicts. `report()` turns the measurements of
every dataset into <run>/coverage.json: per dataset the number of cases, witness rate, size range relative to
the largest public instance, difficulty knobs and feature counts, plus coverage GAPS: a stated constraint
family or optional field that a generated dataset leaves unexercised. The report holds counts only: sealed
(stress) case names never appear in it. Standard library only. Generic: nothing here names a problem.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

from fora import engine
from fora.types import Case, Context, Problem

RUNNER = Path(__file__).resolve().parent / "infra_detect.py"
REQUIRED_KINDS = ("constraint_family", "optional_field")  # unexercised in a generated dataset -> a gap
GENERATED = ("train", "validation", "adversarial_validation", "stress", "final_stress")  # datasets checked for gaps (A6's adversarial defeats are a subset by design)
MEASURE_S = 30  # helper allowance per case (large instances take a few seconds to parse)


# ------------------------------------------------------------------------------------- schema features


def _schema(problem: Problem) -> dict | None:
    try:
        value = json.loads(problem.instance_schema)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _schema_paths(node, path: str = "") -> list[tuple[str, str]]:
    """(path, description) of every field of a JSON-like schema, objects before their children."""
    out = []
    if isinstance(node, dict):
        for key, child in node.items():
            sub = f"{path}.{key}" if path else str(key)
            text = child if isinstance(child, str) else ""
            if isinstance(child, list):
                inner = child[0] if child else None
                fields = f" of objects with fields {', '.join(map(str, inner))}" if isinstance(inner, dict) else ""
                out.append((f"{sub}", f"list{fields}"))
                if child:
                    out += _schema_paths(child[0], f"{sub}[]")
            elif isinstance(child, dict):
                out.append((sub, f"object with fields {', '.join(map(str, child))}"))
                out += _schema_paths(child, sub)
            else:
                out.append((sub, text))
    return out


def _values(instance, path: str) -> list:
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


def _blank(value) -> bool:
    return value is None or value == [] or value == {} or value == "" or value is False


def schema_features(problem: Problem, max_bytes: int = 64 * 1024 * 1024) -> list[dict]:
    """Fields the instance schema declares but no public instance exercises (null, empty, absent or always
    false), and booleans that are always true. Each: {"id", "kind", "path", "mode", "text", "source",
    "required"}. A field below an unexercised object is covered by its parent's feature."""
    schema = _schema(problem)
    publics = []
    for case in problem.public:
        try:
            if Path(case.path).stat().st_size <= max_bytes:
                publics.append(json.loads(Path(case.path).read_text()))
        except (OSError, ValueError):
            continue
    if schema is None or not publics:
        return []
    features, covered = [], []
    for path, text in _schema_paths(schema):
        if any(path == c or path.startswith(c + ".") or path.startswith(c + "[]") for c in covered):
            continue
        values = [v for p in publics for v in _values(p, path)]
        description = f"({text})" if text.startswith(("list", "object")) else text
        if all(_blank(v) for v in values) and not (values and all(v is False for v in values)):
            features.append({"path": path, "mode": "present", "text": f"`{path}` filled (null, empty or absent in "
                             f"every public instance): {description[:240]}"})
            covered.append(path)
        elif values and all(v is False for v in values):
            features.append({"path": path, "mode": "true", "text": f"`{path}` = true (false in every public "
                             f"instance): {description[:240]}"})
        elif values and all(v is True for v in values) and "<bool>" in text:
            features.append({"path": path, "mode": "false", "text": f"`{path}` = false (true in every public "
                             f"instance): {description[:240]}"})
    for index, feature in enumerate(features, 1):
        feature.update(id=f"S{index}", kind="optional_field", source="schema", required=True)
    return features


def schema_text(features: list[dict]) -> str:
    if not features:
        return "(none: every field of the instance schema is used by some public instance)"
    return "\n".join(f"- {f['id']}: {f['text']}" for f in features)


# ---------------------------------------------------------------------------------------- measurement


def measure(problem: Problem, ctx: Context, cases: list[Case], *, schema: list[dict] | None = None,
            detector: str | None = None, timeout: float | None = None) -> dict[str, dict]:
    """name -> {"bytes", "entities", "dims", "schema": {id: bool}, "detected": {id: bool} | None, "error"}."""
    if not cases:
        return {}
    schema = schema_features(problem) if schema is None else schema
    with tempfile.TemporaryDirectory(prefix="fora-measure-") as scratch:
        work = Path(scratch)
        jobs = {"cases": [{"name": c.name, "path": str(Path(c.path).resolve())} for c in cases],
                "schema": [{"id": f["id"], "path": f["path"], "mode": f["mode"]} for f in schema]}
        (work / "jobs.json").write_text(json.dumps(jobs))
        args = [work / "jobs.json", work / "out.json"]
        if detector:
            (work / "detector.py").write_text(detector)
            args.append(work / "detector.py")
        allowance = timeout or (20 + MEASURE_S * len(cases))
        if math.isfinite(ctx.budget.remaining_s()):
            allowance = max(10.0, min(allowance, ctx.budget.remaining_s() + 60))
        engine.run_helper(ctx.python, RUNNER, args, timeout=allowance)
        try:
            return json.loads((work / "out.json").read_text())
        except (OSError, ValueError):
            return {}


def public_reference(problem: Problem, rows: dict[str, dict]) -> dict:
    """The largest public instance's measurements (by entities)."""
    public = [rows[c.name] for c in problem.public if c.name in rows]
    if not public:
        return {"entities": 0, "bytes": 0, "dims": {}}
    top = max(public, key=lambda r: r.get("entities", 0))
    return {"entities": top.get("entities", 0), "bytes": top.get("bytes", 0), "dims": top.get("dims", {})}


def exercised(row: dict, feature: dict) -> bool | None:
    if feature.get("source") == "schema":
        return (row.get("schema") or {}).get(feature["id"])
    detected = row.get("detected")
    return None if detected is None else detected.get(feature["id"])


# --------------------------------------------------------------------------------------------- report


def summarize(name: str, cases: list[Case], rows: dict[str, dict], features: list[dict], reference: dict,
              records: dict[str, dict] | None = None) -> dict:
    """One dataset's coverage (counts only; no case names)."""
    measured = [rows[c.name] for c in cases if c.name in rows]
    witnessed = sum(1 for c in cases if (c.expected or {}).get("feasible") is True)
    base = max(1, int(reference.get("entities") or 0))
    ratios = [r.get("entities", 0) / base for r in measured]
    counts, unknown = {}, []
    for feature in features:
        verdicts = [exercised(r, feature) for r in measured]
        counts[feature["id"]] = sum(1 for v in verdicts if v)
        if measured and all(v is None for v in verdicts):
            unknown.append(feature["id"])
    dims: dict[str, int] = {}
    for row in measured:
        for path, n in (row.get("dims") or {}).items():
            dims[path] = max(dims.get(path, 0), n)
    knobs = [records[c.name]["knobs"] for c in cases if records and c.name in records and records[c.name].get("knobs")]
    axes = {}
    for axis in ("size", "density", "tightness", "hardness"):
        values = [k[axis] for k in knobs if isinstance(k.get(axis), (int, float))]
        if values:
            axes[axis] = [min(values), max(values)]
    return {
        "cases": len(cases), "measured": len(measured), "witnessed": witnessed,
        "witness_rate": round(witnessed / len(cases), 3) if cases else None,
        "size_ratio": [round(min(ratios), 2), round(max(ratios), 2)] if ratios else None,
        "bytes_max": max((r.get("bytes", 0) for r in measured), default=0),
        "dims_max": dict(sorted(dims.items(), key=lambda kv: -kv[1])[:4]),
        "knobs": axes, "features": counts, "unknown": unknown,
        "errors": sorted({str(r.get("error"))[:200] for r in measured if r.get("error")})[:3],
    }


def report(problem: Problem, ctx: Context, datasets: dict[str, list[Case]], *, features: list[dict] | None = None,
           detector: str | None = None, records: dict[str, dict] | None = None, path: Path | None = None,
           rows: dict[str, dict] | None = None) -> dict:
    """Measure every dataset (public included) and write the coverage report (default <run>/coverage.json).
    `features` are A6's statement features (the schema features are added here); `records` maps case names
    to their generation records ({"knobs", "measures", ...}). `rows` reuses earlier measurements."""
    schema = schema_features(problem)
    everything = schema + [f for f in (features or []) if f.get("id") and f.get("id") not in {s["id"] for s in schema}]
    datasets = {"public": list(problem.public), **{k: list(v) for k, v in datasets.items() if k != "public"}}
    rows = dict(rows or {})
    missing = [c for cases in datasets.values() for c in cases if c.name not in rows]
    unique = list({c.name: c for c in missing}.values())
    rows.update(measure(problem, ctx, unique, schema=schema, detector=detector))
    reference = public_reference(problem, rows)
    out = {"problem": problem.slug, "time": round(time.time(), 3), "reference": reference,
           "features": [{k: f.get(k) for k in ("id", "kind", "text", "source", "required")} for f in everything],
           "datasets": {}, "gaps": []}
    for name, cases in datasets.items():
        summary = summarize(name, cases, rows, everything, reference, records)
        out["datasets"][name] = summary
        if name not in GENERATED or not cases:
            continue
        for feature in everything:
            if feature.get("kind") in REQUIRED_KINDS and feature.get("required", True) \
                    and not summary["features"].get(feature["id"]) and feature["id"] not in summary["unknown"]:
                out["gaps"].append({"dataset": name, "feature": feature["id"], "kind": feature["kind"],
                                    "text": str(feature.get("text", ""))[:200]})
    out["summary"] = _summary_line(out)
    target = Path(path) if path else ctx.run_dir / "coverage.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2))
    out["_rows"] = rows
    return out


def case_features(problem: Problem, ctx: Context, cases: list[Case], *, features: list[dict] | None = None,
                  detector: str | None = None) -> tuple[dict[str, dict], list[dict]]:
    """Which features each case actually exercises (dataset hygiene: recorded per scored or final case in the
    suite store). Returns ({name: {"features": [ids exercised], "entities", "size_ratio", "dims"}}, the feature
    list: schema features plus the statement's `features` measured with `detector`)."""
    schema = schema_features(problem)
    everything = schema + [f for f in (features or []) if f.get("id") and f.get("id") not in {s["id"] for s in schema}]
    if not cases:
        return {}, everything
    rows = measure(problem, ctx, [*problem.public, *cases], schema=schema, detector=detector)
    base = max(1, int(public_reference(problem, rows).get("entities") or 0))
    out = {}
    for case in cases:
        row = rows.get(case.name) or {}
        out[case.name] = {"features": [f["id"] for f in everything if exercised(row, f)],
                          "entities": row.get("entities"), "dims": row.get("dims"),
                          "size_ratio": round(row.get("entities", 0) / base, 2) if row else None}
    return out, everything


def gaps_for(problem: Problem, ctx: Context, cases: list[Case], features: list[dict], detector: str | None,
             asked: bool = True) -> list[str]:
    """Problems for a generator repair: required features that no case of `cases` exercises."""
    if not cases:
        return []
    schema = schema_features(problem)
    everything = schema + [f for f in features if f.get("id") not in {s["id"] for s in schema}]
    rows = measure(problem, ctx, cases, schema=schema, detector=detector)
    summary = summarize("check", cases, rows, everything, {"entities": 1})
    problems = []
    for feature in everything:
        if feature.get("kind") in REQUIRED_KINDS and feature.get("required", True) \
                and not summary["features"].get(feature["id"]) and feature["id"] not in summary["unknown"]:
            problems.append(f"no generated instance exercises feature {feature['id']} ({str(feature.get('text'))[:160]})"
                            + (" although knobs['features'] asked for it" if asked else ""))
    return problems


def _summary_line(report_: dict) -> str:
    parts = []
    for name, d in report_["datasets"].items():
        if not d["cases"]:
            continue
        ratio = d["size_ratio"]
        exercised_ = sum(1 for v in d["features"].values() if v)
        parts.append(f"{name}: {d['cases']} cases, witness {d['witnessed']}/{d['cases']}, size "
                     + (f"{ratio[0]:g}-{ratio[1]:g}x" if ratio else "?")
                     + f", features {exercised_}/{len(d['features'])}")
    gaps = report_["gaps"]
    return "; ".join(parts) + (f"; {len(gaps)} coverage gap(s)" if gaps else "; no coverage gaps")
