"""The ONE required regression list (issues 07 and 18 of the FrontierOR issue register). Standard library only.
Generic: nothing here names a problem.

A release must pass every regression case anyone knows for the problem's specification: the cases of each kit given
(this run's, the other track's of a paired run) and the shared registry's regression suite of the key. build() makes
that list ONCE, keyed by CANONICAL input content (fora.suites.hashes: key order, file name and integral floats
ignored):

  - an identical input under another name runs once, keeping the strongest expectation (a known-feasible one with
    its witness); every source is kept on the entry;
  - every case gets a unique id: a name already taken by other content (or a reserved name, e.g. a public case) is
    suffixed with its content hash, so two same-name cases with different content both run;
  - `base`: an earlier list (cases, record) whose ids and order are kept as they are, so name collisions are resolved
    once and the same object can pass from the comparison through C5 (natively and in Docker) to a rollback's
    recheck; only inputs it does not hold yet (e.g. witnesses the registry gained since) are appended;
  - required evidence that is unavailable (a registry index that is corrupt, truncated, removed or without its
    independent seal, a row whose input or witness is gone, a kit case whose input cannot be read) is listed in
    record["problems"]: the caller HOLDS (qualification, C5, rollback).

The record ({"count", "cases": [{"id", "content", "sources", "known_feasible"}], "problems", "digest",
"inputs_digest", "registry"}) is kept with every decision that used the list: "digest" binds ids and contents,
"inputs_digest" the sorted input contents alone (what each path executes, whatever the ids), "registry" the registry
evidence (state, sealed count and digest).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from fora import feasibility, registry, suites
from fora.types import REGRESSION, Case

REGISTRY = "registry"  # the source label of a registry row on a list entry ("registry:<row name>")


def _digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def build(problem, settings, kits, *, reserved=(), base: tuple | None = None) -> tuple[tuple[Case, ...], dict]:
    """The required list (module docstring): the regression cases of each (label, kit) in `kits`, in order, then the
    registry's regression suite of the key, deduplicated by canonical content, unique ids; `base` = (cases, record)
    of an earlier list keeps its ids and order. Returns (an immutable tuple of Case, the record)."""
    rows: list[tuple[str, Case]] = []
    problems: list[str] = []
    out: list[Case] = []
    entries: list[dict] = []
    index: dict[str, int] = {}  # canonical content -> position in out
    taken = set(reserved)
    if base is not None:  # resolved once: the earlier ids, contents and sources stay as they were
        cases, record = base
        for case, entry in zip(cases, (record or {}).get("cases") or []):
            if suites.hashes(case.path) is None:
                problems.append(f"required regression {case.name}: its input {case.path} can no longer be read")
            index[entry["content"]] = len(out)
            taken.add(case.name)
            out.append(case)
            entries.append({"id": case.name, "content": entry["content"], "sources": list(entry.get("sources") or [])})
        problems += [p for p in (record or {}).get("problems") or [] if p not in problems]
    for label, kit in kits:
        rows += [(str(label), c) for c in (kit.regression if kit is not None else [])]
    evidence: dict = {}
    try:
        key = registry.key_of(problem, settings)
        suite = registry.regression_suite(settings, key)
        evidence = dict(suite.get("evidence") or {})
        problems += [f"registry regression {m.get('name')}: {m.get('why')}" for m in suite["missing"]]
        rows += [(REGISTRY, c) for c in suite["cases"]]
    except Exception as error:  # noqa: BLE001 - recorded: the caller holds
        problems.append(f"the registry's regression suite is unavailable: {type(error).__name__}: {error}")
    for source, case in rows:
        hashed = suites.hashes(case.path) if case.path else None
        if hashed is None:
            problems.append(f"required regression {case.name} ({source}): its input {case.path} cannot be read")
            continue
        content = hashed[0]
        expected = dict(case.expected or {})
        witness = expected.get("witness")
        if witness and not Path(str(witness)).is_file():
            problems.append(f"required regression {case.name} ({source}): its expected result {witness} is missing")
            continue
        tag = f"{source}:{case.name}"
        if content in index:
            k = index[content]
            if tag not in entries[k]["sources"]:
                entries[k]["sources"].append(tag)
            if feasibility.known_feasible(case) and not feasibility.known_feasible(out[k]):
                out[k] = replace(out[k], expected=expected)  # the stronger expectation of the same input
            continue
        name, n = case.name, 1
        while name in taken:
            name = f"{case.name}~{content[:8]}" + (f"-{n}" if n > 1 else "")
            n += 1
        taken.add(name)
        index[content] = len(out)
        out.append(replace(case, name=name, kind=REGRESSION, expected=expected or None))
        entries.append({"id": name, "content": content, "sources": [tag]})
    for entry, case in zip(entries, out):
        entry["known_feasible"] = feasibility.known_feasible(case)
    record = {"count": len(out), "cases": entries, "problems": problems,
              "digest": _digest([[e["id"], e["content"]] for e in entries]),
              "inputs_digest": _digest(sorted(e["content"] for e in entries)),
              "registry": {k: evidence.get(k) for k in ("state", "ok", "count", "digest")}}
    return tuple(out), record


def registry_names(record: dict) -> list[str]:
    """The registry rows a list covers (by their registry names, whatever id they run under)."""
    return sorted({s.split(":", 1)[1] for e in record.get("cases") or [] for s in e.get("sources") or []
                   if str(s).startswith(REGISTRY + ":")})


def from_registry_only(record: dict) -> list[str]:
    """Ids of the entries whose every source is the registry (no kit holds that input)."""
    return [e["id"] for e in record.get("cases") or []
            if e.get("sources") and all(str(s).startswith(REGISTRY + ":") for s in e["sources"])]


def inputs(cases) -> list[str]:
    """The canonical input digests of `cases`, sorted (what a path executed; None for an unreadable input)."""
    return sorted(str((suites.hashes(c.path) or (None,))[0]) for c in cases)
