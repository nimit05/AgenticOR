"""The ONE required regression list (issues 07 and 18 of the FrontierOR issue register). Standard library only.
Generic: nothing here names a problem.

A release must pass every regression case anyone knows for the problem's specification: the cases of each kit given
(this run's, the other track's of a paired run) and the shared registry's regression suite of the key. build() makes
that list ONCE, keyed by CANONICAL input content (fora.suites.hashes: key order, file name and integral floats
ignored):

  - an identical input under another name runs once, keeping the strongest expectation (a known-feasible one with
    its witness) and the STRICTER time limit of its sources; every source is kept on the entry. Sources that
    contradict each other (one expects a feasible answer, another records the input as infeasible) are listed in
    record["problems"]: held for investigation, never resolved by picking one;
  - every case gets a unique id: a name already taken by other content (or a reserved name, e.g. a public case) is
    suffixed with its content hash, so two same-name cases with different content both run;
  - `base`: an earlier list (cases, record) whose ids and order are kept as they are, so name collisions are resolved
    once and the same object can pass from the comparison through C5 (natively and in Docker) to a rollback's
    recheck; only inputs it does not hold yet (e.g. witnesses the registry gained since) are appended. Every base
    case is REHASHED against what was frozen (drift): an input, witness, expectation, checker version or limit that
    changed since, a witness or input that is gone, an entry list that no longer matches the cases (a lost or
    damaged record is never read as an empty list), or a source that now demands a stricter limit than the frozen
    one is a problem;
  - required evidence that is unavailable (a registry index that is corrupt, truncated, removed or without its
    independent seal, a row whose input or witness is gone, a kit case whose input cannot be read) is listed in
    record["problems"]: the caller HOLDS (qualification, C5, rollback).

The record ({"version", "count", "cases": [{"id", "content", "sources", "known_feasible", "input", "witness",
"feasible", "witness_objective", "checker", "time_limit"}], "problems", "digest", "inputs_digest", "seal",
"registry"}) is kept with every decision that used the list: "digest" binds ids and contents, "inputs_digest" the
sorted input contents alone (what each path executes, whatever the ids), "seal" every frozen field of every entry
(version 2: the raw input and witness bytes, the expectation, the checker version and the limit), "registry" the
registry evidence (state, sealed count and digest). A record without "version" (1) predates the frozen fields: its
entries are checked by canonical content only.

verify(cases, record, ran=) rehashes at EXECUTION: the cases a path is about to run (or just ran) must be exactly the
record's entries with their frozen digests, and every one of them must appear in the report `ran`. Callers (C5
natively and in Docker, release.recheck before and after its replay) hold on any problem.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from fora import combined, feasibility, registry, suites
from fora.types import REGRESSION, Case

REGISTRY = "registry"  # the source label of a registry row on a list entry ("registry:<row name>")
VERSION = 2  # record version: 2 freezes the raw input and witness bytes, the expectation, checker and limit per entry
FROZEN = ("input", "witness", "feasible", "witness_objective", "checker", "time_limit")


def _digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _file_sha(path) -> str | None:
    """SHA-256 of a file's raw bytes, read now (never cached: a rewritten file is seen at once); None if unreadable."""
    try:
        return hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()
    except OSError:
        return None


def frozen(case: Case) -> dict:
    """What the list freezes of one case besides its canonical content: the raw bytes of its input and of its
    expected result (witness), the expectation (feasible, witness objective), the checker version that judged the
    witness and the time limit."""
    expected = dict(case.expected or {})
    witness = expected.get("witness")
    return {"input": _file_sha(case.path) if case.path else None,
            "witness": (_file_sha(witness) or "missing") if witness else None,
            "feasible": expected.get("feasible"), "witness_objective": expected.get("witness_objective"),
            "checker": expected.get("checker"), "time_limit": int(case.time_limit)}


def seal(entries: list[dict]) -> str:
    """The digest of every frozen field of every entry (id, canonical content and FROZEN), order kept."""
    return _digest([[e.get("id"), e.get("content"), *[e.get(k) for k in FROZEN]] for e in entries])


def drift(case: Case, entry: dict) -> list[str]:
    """Why `case` is no longer what `entry` froze (empty: unchanged). A version-1 entry (no frozen fields) is checked by
    canonical content only."""
    hashed = suites.hashes(case.path) if case.path else None
    if hashed is None:
        return [f"its input {case.path} can no longer be read"]
    out = []
    if hashed[0] != entry.get("content"):
        out.append(f"its input content changed ({str(entry.get('content'))[:12]} -> {hashed[0][:12]})")
    if "input" not in entry:
        return out
    now = frozen(case)
    if now["input"] != entry.get("input") and not out:
        out.append("its input bytes changed")
    if now["witness"] == "missing" and entry.get("witness") not in (None, "missing"):
        out.append(f"its expected result {(case.expected or {}).get('witness')} is unavailable")
    elif now["witness"] != entry.get("witness"):
        out.append("its expected result changed" if now["witness"] else "its expected result is no longer named")
    for k in ("feasible", "witness_objective", "checker", "time_limit"):
        if now[k] != entry.get(k):
            out.append(f"its {k.replace('_', ' ')} changed ({entry.get(k)} -> {now[k]})")
    return out


def verify(cases, record: dict, *, ran=None) -> list[str]:
    """Rehash at execution (module docstring): `cases` must be exactly the record's entries (one each, the same ids),
    each unchanged since it was frozen (drift), the record's entries must still match its own seal, and with `ran` (a
    fora.types.Report) every required id must have a result there. Returns the problems (empty: verified)."""
    cases = list(cases)
    record = record or {}
    listed = [e for e in record.get("cases") or [] if isinstance(e, dict)]
    problems = []
    if record.get("seal") is not None and record["seal"] != seal(listed):
        problems.append("the frozen required list does not match its own seal (its record was edited)")
    names = [c.name for c in cases]
    ids = [e.get("id") for e in listed]
    if sorted(names) != sorted(ids) or len(set(names)) != len(names):
        extra, lost = sorted(set(names) - set(ids)), sorted(set(ids) - set(names))
        problems.append(f"the executed required set differs from the frozen list ({len(names)} case(s) vs "
                        f"{len(ids)} frozen; not frozen {extra[:6]}; not executed {lost[:6]})")
    by_id = {e.get("id"): e for e in listed}
    for case in cases:
        entry = by_id.get(case.name)
        if entry is not None:
            problems += [f"required regression {case.name}: {why} since the list was frozen" for why in drift(case, entry)]
    if ran is not None:
        seen = {r.case for r in getattr(ran, "results", ran) or []}
        missing = [i for i in ids if i not in seen]
        if missing:
            problems.append(f"required regression case(s) with no result in the run: {missing[:8]}")
    return problems


def build(problem, settings, kits, *, reserved=(), base: tuple | None = None) -> tuple[tuple[Case, ...], dict]:
    """The required list (module docstring): the regression cases of each (label, kit) in `kits`, in order, then the
    registry's regression suite of the key, deduplicated by canonical content, unique ids; `base` = (cases, record)
    of an earlier list keeps its ids and order (rehashed against what it froze). Returns (an immutable tuple of Case,
    the record)."""
    rows: list[tuple[str, Case]] = []
    problems: list[str] = []
    out: list[Case] = []
    entries: list[dict] = []
    index: dict[str, int] = {}  # canonical content -> position in out
    taken = set(reserved)
    held = 0  # the first `held` entries are the base's: frozen, never re-limited silently
    if base is not None:  # resolved once: the earlier ids, contents and sources stay as they were
        cases, record = base
        cases, record = tuple(cases or ()), dict(record or {})
        listed = [e for e in record.get("cases") or [] if isinstance(e, dict)]
        if "cases" not in record or "count" not in record:  # lost: never read as a verified empty list
            problems.append(f"the frozen required list's record is lost (no {'cases' if 'cases' not in record else 'count'}"
                            f"): {len(cases)} case(s) cannot be checked against it")
        elif len(listed) != len(cases) or int(record.get("count", len(cases))) != len(cases):
            problems.append(f"the frozen required list is damaged: {len(cases)} case(s), {len(listed)} recorded "
                            f"entr{'y' if len(listed) == 1 else 'ies'}, count {record.get('count')} (a lost list is "
                            "never read as an empty one)")
        if record.get("seal") is not None and record["seal"] != seal(listed):
            problems.append("the frozen required list does not match its own seal (its record was edited)")
        for case, entry in zip(cases, listed):
            if entry.get("id", case.name) != case.name:
                problems.append(f"required regression {case.name}: the frozen record names it {entry.get('id')}")
            problems += [f"required regression {case.name}: {why} since the list was frozen" for why in drift(case, entry)]
            index[entry["content"]] = len(out)
            taken.add(case.name)
            out.append(case)
            kept = {k: entry[k] for k in FROZEN if k in entry} if "input" in entry else frozen(case)
            entries.append({"id": case.name, "content": entry["content"], "sources": list(entry.get("sources") or []),
                            **kept})
        held = len(out)
        problems += [p for p in record.get("problems") or [] if p not in problems]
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
            known = (out[k].expected or {}).get("feasible")
            if {known, expected.get("feasible")} == {True, False}:  # held for investigation, never resolved here
                problems.append(f"required regression {out[k].name}: contradictory evidence for one input: "
                                f"{entries[k]['sources']} disagree on whether it is feasible; held for investigation")
            if feasibility.known_feasible(case) and (not feasibility.known_feasible(out[k]) or (
                    witness and not (out[k].expected or {}).get("witness"))):
                out[k] = replace(out[k], expected=expected)  # the stronger expectation: known feasible, witnessed
            if int(case.time_limit) < int(out[k].time_limit):  # the stricter applicable limit
                if k < held:
                    problems.append(f"required regression {out[k].name}: {tag} requires {int(case.time_limit)} s, "
                                    f"stricter than the frozen list's {int(out[k].time_limit)} s: rebuild the list")
                else:
                    out[k] = replace(out[k], time_limit=int(case.time_limit))
            entries[k] |= frozen(out[k])
            continue
        name, n = case.name, 1
        while name in taken:
            name = f"{case.name}~{content[:8]}" + (f"-{n}" if n > 1 else "")
            n += 1
        taken.add(name)
        index[content] = len(out)
        out.append(replace(case, name=name, kind=REGRESSION, expected=expected or None))
        entries.append({"id": name, "content": content, "sources": [tag], **frozen(out[-1])})
    if combined.advisory(settings):  # an extreme case stays on the list and runs everywhere; it blocks nobody
        out = feasibility.advise(out)
    for entry, case in zip(entries, out):
        entry["known_feasible"] = feasibility.known_feasible(case)
    record = {"version": VERSION, "count": len(out), "cases": entries, "problems": problems,
              "digest": _digest([[e["id"], e["content"]] for e in entries]),
              "inputs_digest": _digest(sorted(e["content"] for e in entries)), "seal": seal(entries),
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
