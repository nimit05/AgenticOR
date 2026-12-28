"""The shared solver registry (amendment section 5): release history and submission eligibility, kept apart,
in one place shared by every worktree. Standard library only.

Location: the environment variable FORA_REGISTRY, else fora.toml [registry] path, else DEFAULT_PATH ("../registry-protected");
a relative path is resolved against the worktree root. The default is therefore the folder `registry-protected` BESIDE the
worktree: every worktree checked out as a sibling under the same parent folder (frontierOR/AgenticOR-five,
frontierOR/AgenticOR-five-mod-d, ...) shares <parent>/registry-protected without any setting. FORA_REGISTRY (absolute, or
relative to the worktree root) overrides it, e.g. for a scratch registry.

Records are keyed by problem, specification version (statement, schemas, direction, limits), checker version
(the published checker's bytes), execution-environment digest (the official image description) and the solver's
SHA-256:

    <registry>/<slug>/<key id>/key.json                    the key (spec, checker, env digests)
    <registry>/<slug>/<key id>/records/<sha256>/           IMMUTABLE once written (files made read-only):
        solve.py                                           the exact bytes
        record.json                                        origin, run, candidate, parent, method, comparison,
                                                           C5 and Docker summary, review ids, defects at release
        parent/*  reviews/*  evidence/*                    editable parent artifacts (candidate.json with the
                                                           solver body and A4 module, formulation), review records
                                                           and bindings, C5 / Docker / comparison evidence
        attachments/<time>-<what>.json                     later evidence about the same bytes (new files only)
        publications/<id>/                                 issue 17: one folder per PUBLICATION of these bytes
                                                           (status published: publication.json with the full info
                                                           and provenance, its own evidence/, reviews/, parent/;
                                                           named by the eligibility entry and the history event)
                                                           and per later attempt that published nothing (status
                                                           recorded); the original record is never rewritten
        authorizations/<id>.json                           task 6: one read-only file per SUCCESSFUL authorization
                                                           (publication, rechecked rollback, qualification,
                                                           designation); a failed attempt appends nothing
    <registry>/<slug>/<key id>/eligibility.json            MUTABLE, under the key's lock: generation, incumbent,
                                                           eligible hashes, suspended hashes (with reasons)
    <registry>/<slug>/<key id>/fallback.json               MUTABLE, under the key's lock: the FALLBACK designation
                                                           (decision 3): the best available solver when nothing is
                                                           eligible, with its tier, unresolved failures, ranked row
                                                           ("rank") and per-case evidence ("evidence", plan task 5;
                                                           also in the record's "fallback" attachment)
    <registry>/<slug>/<key id>/history.jsonl               every publish / eligible / suspend / rollback event
    <registry>/<slug>/<key id>/regression/                 witnesses of confirmed failures (cases.json + files):
                                                           every rollback target is rechecked against them. One
                                                           row per CANONICAL input (fora.suites.hashes: key order,
                                                           file name and integral floats ignored), with the
                                                           checker version, the published checker's verdict on
                                                           the feasible solution, the origin and `failed_by` (the
                                                           exact hashes with a recorded failure on it)
    <registry>/<slug>/<key id>/regression-seal.json        the regression suite's SEAL (issue 07), stored apart from
                                                           the index: count and digest of the required inputs, their
                                                           witnesses and checker versions, one entry per canonical
                                                           input; updated with every addition (never shrinks). A
                                                           corrupt, truncated or removed index then HOLDS
                                                           (regression_evidence) instead of reading as "0 required"
    <registry>/<slug>/<key id>/candidates.json             MUTABLE, under the key's lock: archived solvers
                                                           AWAITING QUALIFICATION and QUALIFIED ones (issue 03);
                                                           never eligible through import
    <registry>/<slug>/<key id>/provenance.json             MUTABLE: every archive, submission and ledger a hash
                                                           was found in (retrospective; never read by a ranker)
    <registry>/<slug>/<key id>/dispositions.json           MUTABLE, under the key's lock: one disposition per
                                                           archived hash (fora.dispositions; issue 03)
    <registry>/<slug>/exposure/<spec id>/exposure.json     evaluator-only exposure records of the problem
                                                           specification, shared by every worktree (fora.suites)
    <registry>/<slug>/exposure/<spec id>/exposure.seal.json  their SEAL (review P1, 22 December): serial, sha256 of the
                                                           bytes, hash chain, counts; a missing, emptied, rolled-back or
                                                           edited exposure.json is exposure UNKNOWN, never empty
    <registry>/<slug>/exposure-<spec id>.seal.json         the seal's mirror outside exposure/ (a deleted or restored
                                                           exposure folder is still seen); a file, never a key folder
    <registry>/packages.json                               staged submission packages (fora.submission): id,
                                                           entries, snapshot digest, status pending -> ready
                                                           (issue 24: registered before the last freshness check),
                                                           the registered manifest's hash, and their validity
    <registry>/inventory.json                              every archived hash seen by an import and its
                                                           disposition (imported awaiting, duplicate, excluded)

Eligibility is separate from release history: a record stays forever; a SUSPENDED hash never becomes eligible
again (a failed repair cannot restore it; the same bytes would fail the same witness). The FALLBACK tier only makes
sure something is always submitted (fora.fallback): with no eligible incumbent, one recorded hash (suspended or not)
is designated `fallback` (it passes every public case) or `last-resort` (it does not), with its unresolved failures
listed; it is never eligible, never ranked as an incumbent, and a publication or rollback supersedes it. Publication is atomic:
it names the eligibility token (generation and incumbent) its comparison saw and fails with Conflict when anything
changed meanwhile (a concurrent update requires a new comparison). A rollback names a recheck of the target
against the current regression suite. A hash with a recorded failure on a current regression case (`failed_by`) is
never published, made eligible, rolled back to or qualified, whatever a later recheck says.

Archived solvers (issue 03) enter as candidates AWAITING QUALIFICATION (import_candidate): exact bytes and
provenance, no eligibility change, no token change. qualify() admits one to comparisons after a passing recheck of
its bytes against the CURRENT regression suite (and bumps the generation: the contender set changed, so a running
comparison must restart). contenders() is the one listing a comparison uses for historical versions: every eligible
non-incumbent hash and every qualified candidate, each exactly once. Only a comparison win and C5 then publish one.
Historical portal scores are never recorded where a ranker reads (provenance.json is retrospective only).
A solver whose recorded failure is an answer over the 16 MiB limit under an earlier, spaced loader enters the same way
as NEW bytes (requalify_loader, reviewer P0): its editable source recomposed with the current compact loader, a new
SHA-256 awaiting qualification with its provenance; the original record and its suspension never change.

API other modules rely on (stable): view, eligible, contenders, regression_cases, regression_suite (cases + the
rows whose files are missing), failures, suspend, add_regressions, qualify, awaiting, publish, rollback,
requalify_at_pin (fora.paired), failure_evidence.

CLI (starter/.venv/bin/python -m fora.registry ...):
    where                                         the registry folder
    list [SLUG ...]                               keys, incumbents, eligible, suspended, awaiting and qualified
    show SLUG [SHA]  [--data DIR]                 one record (default: the incumbent of the current key)
    history SLUG [--data DIR]                     the events of the current key
    regressions SLUG [--data DIR]                 the key's regression suite (origin, checker verdict, failed_by)
    seal-regressions [SLUG ...] [--dry-run]       issue 07 migration (idempotent): write the missing seal of every
                                                  populated regression index written before the seal existed
                                                  (refused when a row's input or witness is gone or the history
                                                  records a case the index lacks); --dry-run only reports
    requalify-loader [SLUG ...] [--dry-run]       reviewer P0: every recorded solver of the current key whose failure
                                                  evidence is an answer over the 16 MiB limit under a spaced loader,
                                                  recomposed with the current compact loader as a NEW candidate
                                                  awaiting qualification (never eligible; the original stays as it is,
                                                  a suspended one suspended); --dry-run lists what would be recorded
                                                  and writes nothing (paired runs do the same at pin time)
    import-ledger SRC [--runs DIR] [--data DIR] [--worktree NAME] [--awaiting]
                                                  import a per-worktree state/releases folder (migration): restores
                                                  the inputs of recorded failures as regression cases (verified by
                                                  the published checker); --awaiting imports ANOTHER worktree's
                                                  versions as candidates awaiting qualification instead
    import-package DIR --label TEXT [--manifest FILE] [--data DIR]
                                                  an archived submission (algorithms/<slug>/solve.py + manifest):
                                                  every solver as a candidate awaiting qualification
    import-file SLUG FILE --label TEXT [--exclude WHY] [--data DIR]
                                                  one archived solver file (or record its exclusion)
    inventory [--report FILE]                     every archived hash and its disposition
    dispositions [SLUG ...] [--evidence ROOT ...] [--inventory FILE] [--record] [--dry-run] [--report FILE]
                                                  one disposition per archived hash (fora.dispositions, issue 03);
                                                  --record writes dispositions.json (migration; --dry-run: plan only)
    replay SLUG SHA [SHA ...] [--suspend] [--data DIR]
                                                  run recorded bytes on the regression suite natively with the
                                                  published checker; record failures against the hash (--suspend
                                                  suspends a hash with a confirmed feasibility failure)
    suspend SLUG SHA --why TEXT [--data DIR]      suspend a hash by hand (confirmed failure found outside a run)
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import time
from contextlib import contextmanager
from pathlib import Path

ENV_VAR = "FORA_REGISTRY"
SHARED_DEFAULT = "../registry-protected"  # writable shared copy, separate from the original experiment
DEFAULT_PATH = SHARED_DEFAULT  # the test suite sets this to "state/registry" (a registry per temporary root)
ELIGIBILITY = "eligibility.json"
FALLBACK = "fallback.json"
FALLBACK_TIERS = ("fallback", "last-resort")
HISTORY = "history.jsonl"
PACKAGES = "packages.json"
CANDIDATES = "candidates.json"
PROTECTED = "protected.json"  # the champions nothing but a public failure removes (protect)
PROVENANCE = "provenance.json"
INVENTORY = "inventory.json"
AWAITING, QUALIFIED = "awaiting", "qualified"
KIT_FILE = "a5_private/coordinator-kit.json"  # a run's frozen kit (fora.coordinator KIT): failing cases resolve here
REGRESSION_SEAL = "regression-seal.json"  # issue 07: the regression suite's independently stored count and digest
DAMAGED = "cases.json.damaged-"  # a damaged regression index moved aside (never overwritten) before an addition
SEAL_COMMAND = "python -m fora.registry seal-regressions"  # the issue-07 backfill of indexes written before the seal
PACKAGE_EVIDENCE = ("verified", "empty")  # the only issue-07 states a package is built or verified on (issue 24)


class Conflict(RuntimeError):
    """The incumbent or the eligibility changed since the comparison: a new comparison is required."""


class Refused(RuntimeError):
    """The registry refuses the action (suspended hash, missing record, recheck missing or stale, ...)."""


def _now() -> float:
    return round(time.time(), 3)


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def _digest(obj) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str))


# ------------------------------------------------------------------------------------------ location, key


def location(settings) -> Path:
    """The registry folder: $FORA_REGISTRY, else fora.toml [registry] path, else DEFAULT_PATH; a relative path is
    resolved against the worktree root (settings.root) and normalised, so the default "../registry-protected" is the folder
    beside the worktree, shared by every sibling worktree."""
    raw = os.environ.get(ENV_VAR) or ""
    if not raw:
        sections = ((getattr(settings, "extra", None) or {}).get("sections") or {})
        raw = str((sections.get("registry") or {}).get("path") or DEFAULT_PATH)
    path = Path(raw).expanduser()
    return path if path.is_absolute() else Path(os.path.normpath(Path(settings.root) / path))


def spec_digest(problem) -> str:
    """The specification version: statement, schemas, direction and time limits."""
    return _digest({"slug": problem.slug, "direction": problem.direction, "statement": problem.statement,
                    "instance_schema": problem.instance_schema, "solution_schema": problem.solution_schema,
                    "solution_json_schema": problem.solution_json_schema, "limits": problem.time_limits})


def checker_digest(problem) -> str:
    """The checker version: the published checker's bytes ("none" without a checker)."""
    if not problem.checker:
        return "none"
    try:
        return sha256(Path(problem.checker).read_bytes())
    except OSError:
        return "unreadable"


def env_digest(settings) -> str:
    """The execution environment: the official image description (data/image/image.json) and the sandbox."""
    image = {}
    try:
        raw = json.loads((Path(settings.root) / "data" / "image" / "image.json").read_text())
        image = {k: raw.get(k) for k in ("id", "python_version", "pull", "checker_pull", "packages")}
    except (OSError, ValueError):
        pass
    return _digest({"image": image, "sandbox": "2 vCPU, 4 GB, no network"})


def key_of(problem, settings) -> dict:
    return {"problem": problem.slug, "spec": spec_digest(problem), "checker": checker_digest(problem),
            "env": env_digest(settings)}


def key_id(key: dict) -> str:
    return _digest({k: key[k] for k in ("spec", "checker", "env")})[:16]


def home(settings, key: dict) -> Path:
    return location(settings) / key["problem"] / key_id(key)


@contextmanager
def _flock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def locked(settings, key: dict):
    """One writer per key at a time, across processes and worktrees."""
    folder = home(settings, key)
    with _flock(folder / ".lock"):
        yield


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _write_json(path: Path, data) -> None:
    _write(path, json.dumps(data, indent=2, default=str).encode())


def _read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _history(folder: Path, action: str, **data) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / HISTORY, "a") as handle:
        handle.write(json.dumps({"time": _now(), "action": action, **data}, default=str) + "\n")


# ------------------------------------------------------------------------------------------ eligibility


def _eligibility(folder: Path) -> dict:
    data = _read_json(folder / ELIGIBILITY, {})
    data.setdefault("generation", 0)
    data.setdefault("incumbent", None)
    data.setdefault("eligible", {})
    data.setdefault("suspended", {})
    return data


def token(data: dict) -> str:
    """What a comparison saw: the generation (any eligibility change bumps it) and the incumbent."""
    return f"{data.get('generation', 0)}:{data.get('incumbent') or '-'}"


def view(settings, key: dict) -> dict:
    """The key's eligibility now: {"key_id", "generation", "incumbent", "eligible": [sha...], "suspended": {sha:
    reason}, "token", "regression": count, "awaiting": [sha...], "qualified": [sha...]}."""
    folder = home(settings, key)
    data = _eligibility(folder)
    designated = _read_json(folder / FALLBACK, {}) or {}
    cands = _candidates(folder)
    return {"key_id": key_id(key), "generation": data["generation"], "incumbent": data["incumbent"],
            "eligible": sorted(data["eligible"]), "suspended": dict(data["suspended"]), "token": token(data),
            "regression": _regression_count(folder),
            "known": (folder / ELIGIBILITY).is_file(),
            "fallback": designated.get("sha256") if designated.get("active", True) else None,
            "fallback_serial": int(designated.get("serial", 0) or 0),  # task 6: what a designation write must still see
            "fallback_digest": designation_digest(designated),  # task 6: the designation's whole content
            "awaiting": sorted(s for s, c in cands.items() if c.get("status") == AWAITING),
            "qualified": sorted(s for s, c in cands.items() if c.get("status") == QUALIFIED)}


def eligible(settings, key: dict) -> list[tuple[str, dict]]:
    """Eligible hashes that are not the incumbent, most recently eligible first (rollback candidates)."""
    data = _eligibility(home(settings, key))
    rows = [(sha, info) for sha, info in data["eligible"].items()
            if sha != data["incumbent"] and sha not in data["suspended"]]
    return sorted(rows, key=lambda row: -float((row[1] or {}).get("since") or 0.0))


def contenders(settings, key: dict, *, exclude=(), awaiting: bool = False) -> list[tuple[str, dict]]:
    """The historical versions a comparison considers (amendment section 1; issue 03), each EXACTLY ONCE: every
    eligible hash that is not the incumbent (most recently eligible first), then every QUALIFIED archived candidate
    whose qualification saw the current regression suite (earliest qualified first). Never a suspended hash, never
    one with a recorded failure on the current regression suite, never one in `exclude` (e.g. the comparison's own
    nominees and control). info: the eligibility or candidate entry plus "status" ("eligible" | "qualified").

    `awaiting=True` is for SIZING a reserve fixed before search (issue 13): it also lists, once each and last, the
    archived candidates awaiting qualification (and qualified ones whose qualification is stale), since either may be
    qualified before the comparison runs. A comparison itself never runs an awaiting candidate (awaiting=False)."""
    folder = home(settings, key)
    data = _eligibility(folder)
    blocked = _failed_hashes(folder)
    taken = set(exclude) | set(data["suspended"]) | blocked | ({data["incumbent"]} if data["incumbent"] else set())
    out = []
    for sha, info in eligible(settings, key):
        if sha not in taken:
            taken.add(sha)
            out.append((sha, dict(info or {}) | {"status": "eligible"}))
    size = len(_read_json(folder / "regression" / "cases.json", []))
    rows = sorted(((s, c) for s, c in _candidates(folder).items() if c.get("status") == QUALIFIED),
                  key=lambda r: float((r[1].get("qualification") or {}).get("time") or 0.0))
    for sha, entry in rows:
        if sha in taken or sha in data["eligible"]:
            continue
        if int((entry.get("qualification") or {}).get("regression", -1)) != size:
            continue  # qualified against an older regression suite: requalify first
        taken.add(sha)
        out.append((sha, dict(entry) | {"status": "qualified", "why": entry.get("why")}))
    if awaiting:
        for sha, entry in sorted(_candidates(folder).items(), key=lambda r: float(r[1].get("since") or 0.0)):
            if entry.get("status") in (AWAITING, QUALIFIED) and sha not in taken and sha not in data["eligible"]:
                taken.add(sha)
                out.append((sha, dict(entry) | {"status": entry.get("status")}))
    return out


def _save_eligibility(folder: Path, data: dict, key: dict) -> None:
    data["generation"] = int(data.get("generation", 0)) + 1
    data["time"] = _now()
    if not (folder / "key.json").is_file():
        _write_json(folder / "key.json", key | {"key_id": key_id(key)})
    _write_json(folder / ELIGIBILITY, data)


def designation_digest(data) -> str | None:
    """Task 6: the canonical digest of an ACTIVE designation's WHOLE content, as stored in fallback.json (hash, tier,
    why with its quality warnings, unresolved cases, rank and evidence, serial, time, and every field a designation
    gains later), None without one. Any rewrite, even of the same hash with another warning, changes it: snapshots,
    package registrations and package verification bind it (fora.submission)."""
    if not (isinstance(data, dict) and data.get("active", True) and data.get("sha256")):
        return None
    return _digest({k: v for k, v in data.items() if k != "digest"})


def fallback(settings, key: dict) -> dict | None:
    """The key's active FALLBACK designation ({"sha256", "tier", "why", "unresolved", "rank", "evidence", "time",
    "actor", "serial", ...} as stored; "evidence" only in designations written since plan task 5), plus "digest":
    designation_digest of it, or None."""
    data = _read_json(home(settings, key) / FALLBACK, None)
    if not (isinstance(data, dict) and data.get("active", True) and data.get("sha256")):
        return None
    return data | {"digest": designation_digest(data)}


def set_fallback(settings, key: dict, sha: str, *, tier: str, why: str, unresolved: list | None = None,
                 rank: dict | None = None, actor: str = "coordinator", evidence: dict | None = None,
                 expected: str | None = None, serial: int | None = None) -> dict:
    """Designate a recorded hash as the problem's fallback (decision 3: nothing is eligible, but something must
    always be submitted). Suspended hashes may be designated: suspension removes a hash from eligibility and
    ranking, the fallback tier only keeps a solver to submit. Refused when the hash has no record. Eligibility (and
    so the comparison token) is unchanged. `evidence` (plan task 5; fora.fallback.designation_record): the ranking's
    per-case results of these bytes (native public results, Docker status, every required input's outcome, sealed
    counts, unknowns, the pool's accounting), kept in the designation and in its "fallback" attachment, where
    fora.fallback.record_row reads it back; designation_digest covers it with the rest of the record.

    Task 6 (issue 08): a designation is a registry write like any other, checked under the key's lock. `expected`: the
    registry token its ranking saw before it measured anything (view()["token"]); any eligibility change since (a
    publication, an eligible solver, a regression case, a suspension) raises Conflict. `serial`: the designation serial
    its ranking saw (view()["fallback_serial"]); a designation written meanwhile raises Conflict (a stale write is
    refused, never merged). An eligible incumbent refuses every designation (Conflict): a designation never stands
    beside one. The caller never retries against a newer token: it holds and a new ranking is required."""
    if tier not in FALLBACK_TIERS:
        raise ValueError(f"fallback tier must be one of {FALLBACK_TIERS}, got {tier!r}")
    folder = home(settings, key)
    with locked(settings, key):
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}: save_record first")
        eligibility = _eligibility(folder)
        if eligibility["incumbent"]:
            raise Conflict(f"{key['problem']}: {eligibility['incumbent'][:12]} is the eligible incumbent: no fallback "
                           f"designation of {sha[:12]} stands beside it")
        if expected is not None and token(eligibility) != expected:
            raise Conflict(f"{key['problem']}: the registry changed since the fallback ranking (now "
                           f"{token(eligibility)}, the ranking saw {expected}): a new ranking is required")
        previous = _read_json(folder / FALLBACK, {}) or {}
        if serial is not None and int(previous.get("serial", 0)) != int(serial):
            raise Conflict(f"{key['problem']}: the fallback designation changed since the ranking (serial "
                           f"{previous.get('serial', 0)}, the ranking saw {serial}): a stale designation is refused")
        data = {"sha256": sha, "tier": tier, "why": why, "unresolved": list(unresolved or []), "rank": rank or {},
                "time": _now(), "actor": actor, "active": True, "serial": int(previous.get("serial", 0)) + 1,
                "replaces": previous.get("sha256") if previous.get("active", True) else None}
        if evidence is not None:
            data["evidence"] = evidence
        if not (folder / "key.json").is_file():
            _write_json(folder / "key.json", key | {"key_id": key_id(key)})
        _write_json(folder / FALLBACK, data)
        _history(folder, "fallback", sha=sha, tier=tier, why=why, unresolved=len(data["unresolved"]), actor=actor,
                 replaces=data["replaces"], serial=data["serial"], digest=designation_digest(data))
        _authorize(settings, key, sha, kind="designation", generation=eligibility["generation"],
                   token_before=expected if expected is not None else token(eligibility), actor=actor, why=why,
                   info=(record(settings, key, sha) or {}).get("info"),
                   extra={"designation": {"serial": data["serial"], "digest": designation_digest(data), "tier": tier,
                                          "unresolved": len(data["unresolved"])}})
    attach(settings, key, sha, "fallback", {k: data[k] for k in ("tier", "why", "unresolved", "rank", "actor",
                                                                 "evidence") if k in data})
    # task 6: a package carrying this problem was built on the earlier designation (even of the same hash): stale
    invalidate_problem_packages(settings, key["problem"], f"fallback designation changed: {sha[:12]} ({tier}, serial "
                                f"{data['serial']}): {str(why)[:200]}")
    return data | {"digest": designation_digest(data)}


def _supersede_fallback(folder: Path, why: str) -> None:
    """A publication or a rollback gives the key an eligible incumbent: the fallback designation steps down."""
    data = _read_json(folder / FALLBACK, None)
    if isinstance(data, dict) and data.get("active", True) and data.get("sha256"):
        data |= {"active": False, "superseded": {"time": _now(), "why": why}, "serial": int(data.get("serial", 0)) + 1}
        _write_json(folder / FALLBACK, data)
        _history(folder, "fallback superseded", sha=data["sha256"], why=why)


# ---------------------------------------------------------------------------------------------- records


def record_dir(settings, key: dict, sha: str) -> Path:
    return home(settings, key) / "records" / sha


def record(settings, key: dict, sha: str) -> dict | None:
    return _read_json(record_dir(settings, key, sha) / "record.json", None)


def solver_bytes(settings, key: dict, sha: str) -> bytes:
    """The stored bytes of a record, checked against its hash (Refused when damaged)."""
    data = (record_dir(settings, key, sha) / "solve.py").read_bytes()
    if sha256(data) != sha:
        raise Refused(f"{key['problem']}: the stored bytes of {sha[:12]} do not match their hash")
    return data


def _copy_into(target: Path, items: dict) -> list[str]:
    """name -> Path (copied) or JSON-able data (written). Returns the stored names."""
    stored = []
    for name, item in (items or {}).items():
        dest = target / name
        if isinstance(item, Path):
            if item.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, dest)
                stored.append(name)
        elif item is not None:
            _write_json(dest, item)
            stored.append(name)
    return stored


def _freeze(folder: Path) -> None:
    for path in folder.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def save_record(settings, key: dict, data: bytes, *, info: dict, evidence: dict | None = None,
                reviews: list | None = None, parent: dict | None = None, defects: list | None = None,
                worktree: str | Path | None = None) -> dict:
    """Store the exact bytes and their evidence as an immutable record (no eligibility change). The same bytes
    recorded again keep the first record; the new information is attached as a new file."""
    sha = sha256(data)
    folder = record_dir(settings, key, sha)
    with locked(settings, key):
        existing = record(settings, key, sha)
        if existing is not None:
            solver_bytes(settings, key, sha)
            plain = {k: v for k, v in json.loads(json.dumps(info, default=str)).items() if k != "authorship"}
            same = ({k: v for k, v in (existing.get("info") or {}).items() if k != "authorship"} == plain
                    and set(evidence or {}) <= set(existing.get("evidence") or [])
                    and list(existing.get("defects") or []) == json.loads(json.dumps(list(defects or []), default=str)))
            if not same:  # a repeated migration of the same version adds nothing
                attach(settings, key, sha, "record", {"info": info, "evidence": sorted(evidence or {}),
                                                       "defects": defects or []}, _locked=True)
                # issue 17: the new evidence itself, in full, as its own record (never merged into the original)
                _publication(settings, key, sha, status=RECORDED, kind="record", info=info, evidence=evidence,
                             reviews=reviews, parent=parent, defects=defects)
            return existing
        tmp = folder.with_name(f".{sha}.{os.getpid()}.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        (tmp / "solve.py").write_bytes(data)
        stored = {"evidence": _copy_into(tmp / "evidence", evidence or {}),
                  "parent": _copy_into(tmp / "parent", parent or {})}
        copied = []
        for path in reviews or []:
            path = Path(path)
            for item in (path, path.with_name(path.stem + ".binding.json")):
                if item.is_file() and item.name not in copied:
                    (tmp / "reviews").mkdir(exist_ok=True)
                    shutil.copyfile(item, tmp / "reviews" / item.name)
                    copied.append(item.name)
        entry = {"sha256": sha, "key": key, "key_id": key_id(key), "time": _now(),
                 "worktree": str(worktree or settings.root),  # the worktree whose runs/ made the bytes
                 "info": info, "evidence": stored["evidence"], "parent": stored["parent"], "reviews": copied,
                 "defects": list(defects or [])}
        _write_json(tmp / "record.json", entry)
        _freeze(tmp)
        folder.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, folder)
        if not (home(settings, key) / "key.json").is_file():
            _write_json(home(settings, key) / "key.json", key | {"key_id": key_id(key)})
        _history(home(settings, key), "record", sha=sha, origin=info.get("origin"), run=info.get("run"),
                 candidate=info.get("candidate"))
    return entry


PUBLICATIONS = "publications"  # <record>/publications/<id>/: one folder per publication or later attempt (issue 17)
PUBLISHED, RECORDED = "published", "recorded"


def _publication(settings, key: dict, sha: str, *, status: str, kind: str, info: dict | None,
                 evidence: dict | None = None, reviews: list | None = None, parent: dict | None = None,
                 defects: list | None = None, extra: dict | None = None) -> dict | None:
    """Append ONE uniquely identified publication record of recorded bytes (issue 17): <record>/publications/<id>/
    with publication.json (id, status, kind, time, the full info with its provenance: approval, replay, comparison,
    protocol, qualification) and its own copies of the evidence, reviews and parent artifacts, frozen like the record.
    status PUBLISHED: written by publish() under the key's lock and named by the eligibility entry and the history
    event of that publication; RECORDED: a later attempt on the same bytes (save_record of a known hash) that
    authorized nothing. The original record and bytes are never touched. None when the bytes have no record."""
    folder = record_dir(settings, key, sha)
    if not folder.is_dir():
        return None
    pid = f"{int(time.time() * 1000)}-{os.getpid()}-{os.urandom(4).hex()}"
    target = folder / PUBLICATIONS / pid
    tmp = target.with_name(f".{pid}.tmp")
    tmp.mkdir(parents=True)
    copied = []
    for path in reviews or []:
        path = Path(path)
        for item in (path, path.with_name(path.stem + ".binding.json")):
            if item.is_file() and item.name not in copied:
                (tmp / "reviews").mkdir(exist_ok=True)
                shutil.copyfile(item, tmp / "reviews" / item.name)
                copied.append(item.name)
    entry = {"id": pid, "sha256": sha, "key_id": key_id(key), "time": _now(), "status": status, "kind": kind,
             "info": json.loads(json.dumps(info or {}, default=str)),
             "evidence": _copy_into(tmp / "evidence", evidence or {}), "parent": _copy_into(tmp / "parent", parent or {}),
             "reviews": copied, "defects": json.loads(json.dumps(list(defects or []), default=str))} | dict(extra or {})
    _write_json(tmp / "publication.json", entry)
    _freeze(tmp)
    os.replace(tmp, target)
    return entry


def publications(settings, key: dict, sha: str) -> list[dict]:
    """Every publication record of the bytes (published and later attempts), oldest first (issue 17)."""
    folder = record_dir(settings, key, sha) / PUBLICATIONS
    rows = [_read_json(p / "publication.json", None) for p in folder.iterdir()
            if p.is_dir() and not p.name.startswith(".")] if folder.is_dir() else []
    return sorted((r for r in rows if isinstance(r, dict) and r.get("id")),
                  key=lambda r: (float(r.get("time") or 0.0), str(r.get("id"))))


def publication(settings, key: dict, sha: str) -> dict | None:
    """The publication that AUTHORIZED these bytes (issue 17): the one their eligibility entry names, else the one
    named by their latest "publish" event, else None (published before publication records were kept, or never
    published). A later attempt that published nothing never replaces it. The entry gains "restored_by" when the
    latest event that made the bytes the incumbent was a rollback (its recheck is an attachment of the record)."""
    folder = home(settings, key)
    pid = ((_eligibility(folder)["eligible"].get(sha) or {}).get("publication"))
    events = [e for e in history(settings, key) if e.get("sha") == sha and e.get("action") in ("publish", "rollback")]
    if not pid:
        pid = next((e.get("publication") for e in reversed(events) if e.get("action") == "publish"
                    and e.get("publication")), None)
    entry = _read_json(record_dir(settings, key, sha) / PUBLICATIONS / str(pid) / "publication.json", None) if pid \
        else None
    if not isinstance(entry, dict) or entry.get("status") != PUBLISHED:
        return None
    if events and events[-1].get("action") == "rollback":
        entry["restored_by"] = {k: events[-1].get(k) for k in ("time", "why", "actor", "recheck", "generation")}
    return entry


INDEPENDENT, CROSS_REVIEWED = "independent", "cross-reviewed"  # release review statuses (fora.changes)


def kept_status(settings, key: dict, sha: str, status: str | None) -> str | None:
    """Identical bytes keep their stronger authorization: a cross-review of bytes that already carry an independent
    release approval (their record's, or an earlier publication's) changes nothing. Any other status stays as it is."""
    if status != CROSS_REVIEWED:
        return status
    held = [(record(settings, key, sha) or {}).get("info")]
    held += [p.get("info") for p in publications(settings, key, sha) if p.get("status") == PUBLISHED]
    return INDEPENDENT if any(((i or {}).get("provenance") or {}).get("review_status") == INDEPENDENT for i in held) \
        else status


def review_status(settings, key: dict, sha: str | None) -> str | None:
    """The review status of the release that authorized these bytes (coordinator.release_review_status)."""
    if not sha:
        return None
    released = ((publication(settings, key, sha) or {}).get("info") or {}).get("provenance") or {}
    if "review_status" not in released:
        released = ((record(settings, key, sha) or {}).get("info") or {}).get("provenance") or {}
    return kept_status(settings, key, sha, released.get("review_status"))


def independence_required(settings) -> bool:
    """Whether [release] independent_review is "require": a cross-reviewed solver then never becomes the incumbent."""
    from fora import selection

    return str(selection.section(settings, "release").get("independent_review", "label")).lower() == "require"


def displaced(settings, key: dict, status: str | None, incumbent: str | None) -> str | None:
    """Why a solver of review status `status` may not take the place of `incumbent` (None: there is none); None: it may.
    A cross-reviewed one never displaces an independently approved one (fora.changes), nor becomes the incumbent at all
    where an independent review is required."""
    if status == CROSS_REVIEWED and independence_required(settings):
        return '[release] independent_review = "require": a cross-reviewed solver is not independently approved'
    if status == CROSS_REVIEWED and incumbent and review_status(settings, key, incumbent) == INDEPENDENT:
        return (f"it is {CROSS_REVIEWED}, not independently approved: it never displaces the independently approved "
                f"incumbent {incumbent[:12]}")
    return None


AUTHORIZATIONS = "authorizations"  # <record>/authorizations/<id>.json: task 6, one per successful authorization
APPLICABLE = {"incumbent": ("publication", "rollback"), "fallback": ("designation",)}  # what authorizes a package row


def _evidence_digest(item) -> str | None:
    """SHA-256 of one evidence item as it was given: a file's bytes, or the canonical JSON of data."""
    if isinstance(item, Path):
        try:
            return sha256(item.read_bytes())
        except OSError:
            return None
    return None if item is None else _digest(item)


def _authorize(settings, key: dict, sha: str, *, kind: str, generation: int, token_before: str | None, actor: str,
               why: str, publication: str | None = None, info: dict | None = None, evidence: dict | None = None,
               extra: dict | None = None) -> dict | None:
    """Task 6: append ONE authorization of recorded bytes, <record>/authorizations/<id>.json, written once and made
    read-only (the generation record and every earlier authorization are never rewritten). Written only by a write
    that SUCCEEDED, under the key's lock: a publication (same-byte reapprovals included), a rechecked rollback, a
    qualification, a fallback designation; a failed attempt appends nothing, so it can never replace one. It records
    what authorized these exact bytes: kind, the registry generation it produced and the token it was checked against,
    the publication whose evidence it relies on, the generating phase and revision, the authors, the parent, the
    comparison, the protocol, the native and Docker evidence, the C5A decision, the digest of every evidence item, and
    `extra` (a rollback's recheck, a designation's serial and digest). None when the bytes have no record."""
    folder = record_dir(settings, key, sha)
    if not folder.is_dir():
        return None
    info = json.loads(json.dumps(info or {}, default=str))
    prov = info.get("provenance") if isinstance(info.get("provenance"), dict) else {}
    given = dict(evidence or {})
    c5 = given.get("release.json")
    if isinstance(c5, Path):
        c5 = _read_json(c5, {})
    c5 = c5 if isinstance(c5, dict) else {}
    aid = f"{int(time.time() * 1000)}-{kind}-{os.getpid()}-{os.urandom(4).hex()}"
    entry = {"id": aid, "version": 1, "kind": kind, "status": "successful", "sha256": sha, "key_id": key_id(key),
             "time": _now(), "generation": generation, "token_before": token_before, "publication": publication,
             "actor": actor, "why": str(why or "")[:600],
             "generating": {"phase": prov.get("generating_phase") or info.get("phase"),
                            "commit": prov.get("generating_commit"), "dirty": prov.get("generating_dirty"),
                            "run": prov.get("generating_run") or info.get("run")},
             "authors": {k: authorship(settings, key, sha).get(k) for k in ("status", "models", "families")},
             "models": c5.get("models"), "parent": info.get("parent"), "candidate": info.get("candidate"),
             "comparison": info.get("head_to_head") or ({"evidence": _evidence_digest(given["comparison.json"])}
                                                        if "comparison.json" in given else None),
             "protocol": prov.get("protocol_digest"),
             "native": {"public": c5.get("public"), "regression": c5.get("regression"),
                        "required_regressions": (c5.get("required_regressions") or {}).get("digest")} if c5 else None,
             "docker": (c5.get("docker") or {}).get("status") if c5 else None,
             "c5a": (c5.get("approval") or {}).get("decision") if c5 else None,
             "review_status": kept_status(settings, key, sha, prov.get("review_status")),
             "evidence": {str(name): _evidence_digest(item) for name, item in given.items()}} | dict(extra or {})
    target = folder / AUTHORIZATIONS / f"{aid}.json"
    _write(target, json.dumps(entry, indent=2, default=str).encode())
    target.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return entry


def authorizations(settings, key: dict, sha: str) -> list[dict]:
    """Every authorization of the bytes (task 6), oldest first."""
    folder = record_dir(settings, key, sha) / AUTHORIZATIONS
    rows = [_read_json(p, None) for p in folder.glob("*.json") if not p.name.startswith(".")] if folder.is_dir() else []
    return sorted((r for r in rows if isinstance(r, dict) and r.get("id") and r.get("sha256") == sha),
                  key=lambda r: (float(r.get("time") or 0.0), str(r.get("id"))))


def authorization(settings, key: dict, sha: str, *, kinds=APPLICABLE["incumbent"], serial: int | None = None) -> dict | None:
    """The LATEST SUCCESSFUL APPLICABLE authorization of the bytes (task 6): of a kind in `kinds` (an incumbent: a
    publication or a rechecked rollback; a fallback: a designation, with `serial` the one of the current designation).
    A later failed attempt appends nothing, so it never replaces it. Bytes authorized before the log existed: their
    authorizing publication (publication()), marked "legacy"; None when nothing authorized them."""
    rows = [r for r in authorizations(settings, key, sha) if r.get("kind") in kinds and r.get("status") == "successful"
            and (serial is None or int((r.get("designation") or {}).get("serial", -1)) == int(serial))]
    if rows:
        return rows[-1]
    if "publication" in kinds:
        pub = publication(settings, key, sha)
        if pub:
            return {"id": pub["id"], "kind": "publication", "legacy": True, "sha256": sha, "time": pub.get("time"),
                    "generation": pub.get("generation"), "publication": pub["id"]}
    return None


def attach(settings, key: dict, sha: str, what: str, data, *, _locked: bool = False) -> Path | None:
    """Later evidence about recorded bytes (post-release checks, suspensions, repeated releases): a new file."""
    folder = record_dir(settings, key, sha)
    if not folder.is_dir():
        return None
    target = folder / "attachments" / f"{int(time.time() * 1000)}-{os.getpid()}-{what}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, default=str))
    target.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return target


# ------------------------------------------------------------------------------------------ transitions


def _candidates(folder: Path) -> dict:
    data = _read_json(folder / CANDIDATES, {})
    return data if isinstance(data, dict) else {}


def _refuse_blocked(key: dict, folder: Path, data: dict, sha: str, what: str) -> None:
    """Refused: a suspended hash, or one with a recorded failure on a current regression case (`failed_by`)."""
    if sha in data["suspended"]:
        raise Refused(f"{key['problem']}: {sha[:12]} is suspended and cannot {what}: "
                      f"{data['suspended'][sha].get('why')}")
    failed = failures(None, None, sha, _folder=folder)
    if failed and sha not in protected(folder):
        raise Refused(f"{key['problem']}: {sha[:12]} has a recorded failure on regression case(s) "
                      f"{[f['name'] for f in failed]} and cannot {what}")


def publish(settings, key: dict, sha: str, *, expected: str, why: str, actor: str = "coordinator",
            claim: str | None = None, publication: dict | None = None) -> dict:
    """Make a recorded hash the incumbent, atomically: `expected` is the token the comparison saw (view()
    ["token"]); any change since then raises Conflict. A suspended or unrecorded hash, one with a recorded failure
    on the regression suite, or an archived candidate still AWAITING qualification is Refused.

    Issue 17: every publication appends its own publication record (`publication`: {"info", "evidence", "reviews",
    "parent", "defects", "kind"}, the full approval, replay, comparison, protocol and qualification evidence of THIS
    publication; without it the record names the event only), named by the eligibility entry and the history event,
    so identical bytes published again never show the evidence of an earlier publication."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        if token(data) != expected:
            raise Conflict(f"{key['problem']}: the registry changed since the comparison (now {token(data)}, "
                           f"the comparison saw {expected}): a new comparison is required")
        _refuse_blocked(key, folder, data, sha, "be published")
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}: save_record first")
        cands = _candidates(folder)
        if (cands.get(sha) or {}).get("status") == AWAITING:
            raise Refused(f"{key['problem']}: {sha[:12]} is an archived candidate awaiting qualification: it is "
                          "never published through import; qualify it and let a comparison and C5 decide")
        previous = data["incumbent"]
        given = dict(publication or {})
        claimed = ((given.get("info") or {}).get("provenance") or {}).get("review_status")
        status = kept_status(settings, key, sha, claimed) if claimed else review_status(settings, key, sha)
        refused = displaced(settings, key, status, previous) if previous != sha else None
        if refused:
            raise Refused(f"{key['problem']}: {sha[:12]} cannot be published: {refused}")
        pub = _publication(settings, key, sha, status=PUBLISHED, kind=str(given.get("kind") or "publish"),
                           info=given.get("info"), evidence=given.get("evidence"), reviews=given.get("reviews"),
                           parent=given.get("parent"), defects=given.get("defects"),
                           extra={"why": why, "actor": actor, "claim": claim, "token": expected, "replaces": previous,
                                  "generation": int(data.get("generation", 0)) + 1})
        data["eligible"][sha] = {"since": data["eligible"].get(sha, {}).get("since", _now()), "why": why,
                                 "publication": (pub or {}).get("id")}
        data["incumbent"] = sha
        _save_eligibility(folder, data, key)
        auth = _authorize(settings, key, sha, kind="publication", generation=data["generation"], token_before=expected,
                          actor=actor, why=why, publication=(pub or {}).get("id"), info=given.get("info"),
                          evidence=given.get("evidence"), extra={"claim": claim})  # task 6: this publication's own
        if sha in cands:
            cands[sha] |= {"status": "published", "published": {"time": _now(), "why": why}}
            _write_json(folder / CANDIDATES, cands)
        _history(folder, "publish", sha=sha, replaces=previous, why=why, actor=actor, claim=claim,
                 generation=data["generation"], publication=(pub or {}).get("id"), authorization=(auth or {}).get("id"))
        _supersede_fallback(folder, f"{sha[:12]} published")
    return view(settings, key)


def protected(folder: Path) -> dict:
    """{sha: {"since", "why", "actor"}}: the champions of a key's folder (protect)."""
    found = _read_json(folder / PROTECTED, {})
    return found if isinstance(found, dict) else {}


def protect(settings, key: dict, sha: str, *, why: str, actor: str = "cli",
            expected_token: str | None = None) -> dict:
    """Make a recorded solver the key's CHAMPION: the incumbent every later run must beat, whatever failures on generated
    cases are on record. They stay recorded, but neither they nor new ones suspend it (suspend); only a failure on a
    public case does. A solver that beats it in a comparison and passes C5 replaces it as the incumbent as usual, and
    the champion stays eligible. The person who runs the experiment decides this, never a run. Idempotent."""
    folder = home(settings, key)
    with locked(settings, key):
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}: import it first")
        data, champions, cands = _eligibility(folder), protected(folder), _candidates(folder)
        if expected_token is not None and token(data) != expected_token:
            raise Refused("registry changed during protection update")
        if sha in champions and data["incumbent"] == sha and sha not in data["suspended"]:
            return view(settings, key)
        previous, lifted = data["incumbent"], data["suspended"].pop(sha, None)
        champions[sha] = {"since": _now(), "why": why, "actor": actor} | ({"lifted": lifted} if lifted else {})
        _write_json(folder / PROTECTED, champions)
        data["eligible"][sha] = {"since": _now(), "why": f"champion: {why}"}
        data["incumbent"] = sha
        _save_eligibility(folder, data, key)
        if sha in cands:
            cands[sha] |= {"status": "published", "published": {"time": _now(), "why": why}}
            _write_json(folder / CANDIDATES, cands)
        _history(folder, "protect", sha=sha, replaces=previous, why=why, actor=actor, lifted=lifted,
                 generation=data["generation"])
        _supersede_fallback(folder, f"{sha[:12]} protected")
    return view(settings, key)


def add_eligible(settings, key: dict, sha: str, *, why: str, actor: str = "coordinator") -> dict:
    """A verified version that is not published (kept out): eligible as a rollback target. Refused for a suspended
    hash, an unrecorded one, one with a recorded failure on the regression suite and an archived candidate still
    awaiting qualification (never eligible through import; a qualified one may be kept out after its C5)."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        _refuse_blocked(key, folder, data, sha, "become eligible")
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}")
        if (_candidates(folder).get(sha) or {}).get("status") == AWAITING:
            raise Refused(f"{key['problem']}: {sha[:12]} is an archived candidate awaiting qualification: never "
                          "eligible through import")
        if sha not in data["eligible"]:
            data["eligible"][sha] = {"since": _now(), "why": why}
            _save_eligibility(folder, data, key)
            _history(folder, "eligible", sha=sha, why=why, actor=actor, generation=data["generation"])
    return view(settings, key)


# ------------------------------------------------------------------------------------------ regression suite


def _canonical(path: Path) -> tuple[str, str] | None:
    """(exact, loose) canonical hashes of an instance file (fora.suites.hashes), None when it is not JSON."""
    from fora import suites

    return suites.hashes(path)


def _located(folder: Path, raw) -> Path | None:
    """A stored regression file: its recorded path, else the same name in this registry's regression folder (a
    copied or moved registry keeps working). None when neither exists."""
    if not raw:
        return None
    path = Path(str(raw))
    if path.is_file():
        return path
    local = folder / "regression" / path.name
    return local if local.is_file() else None


def _regression_rows(folder: Path) -> list[dict]:
    rows = _read_json(folder / "regression" / "cases.json", [])
    return rows if isinstance(rows, list) else []


def _row_identity(folder: Path, row: dict) -> str:
    """The canonical input hash of a row (rows written before canonical hashing are hashed from their file)."""
    if row.get("canonical"):
        return row["canonical"]
    path = _located(folder, row.get("path"))
    found = _canonical(path) if path else None
    return found[0] if found else str(row.get("content") or row.get("name"))


def _failed_hashes(folder: Path) -> set[str]:
    return {f.get("sha256") for row in _regression_rows(folder) for f in row.get("failed_by") or []
            if f.get("sha256")} - set(protected(folder))


# Issue 07: the index (regression/cases.json) alone cannot tell "no regression case" from "the index is gone": every
# reader used to default to an empty list. The SEAL (REGRESSION_SEAL, beside regression/) stores apart from it the
# count and digest of the required inputs, their witnesses and checker versions; every addition updates it and it never
# shrinks. regression_evidence() compares the two (and, for an index written before the seal, the additions the
# history recorded) and says whether the suite is VERIFIED, verifiably EMPTY, or must HOLD.


def _index_state(folder: Path) -> tuple[str, list | None, str | None]:
    """("absent" | "corrupt" | "list", rows or None, why) of the key's regression index, never a default."""
    path = folder / "regression" / "cases.json"
    if not path.exists():
        return "absent", None, None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return "corrupt", None, f"{type(error).__name__}: {str(error)[:120]}"
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        return "corrupt", None, f"not a list of rows ({type(data).__name__})"
    return "list", data, None


def _read_seal(folder: Path) -> tuple[dict | None, str | None]:
    path = folder / REGRESSION_SEAL
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return None, f"unreadable ({type(error).__name__})"
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return None, "malformed"
    return data, None


def _seal_entry(folder: Path, row: dict) -> dict:
    """What the seal holds for one row: its canonical input, the bytes of its input file and of its witness (sha256;
    "missing" when a named witness is gone, content None when the input is), checker, expectations and limit."""
    path = _located(folder, row.get("path"))
    witness = (row.get("expected") or {}).get("witness")
    found = _located(folder, witness) if witness else None
    return {"canonical": _row_identity(folder, row), "name": row.get("name"),
            "content": sha256(path.read_bytes()) if path else None,
            "witness": None if not witness else (sha256(found.read_bytes()) if found else "missing"),
            "checker": row.get("checker"), "time_limit": row.get("time_limit"),
            "feasible": (row.get("expected") or {}).get("feasible"),
            "witness_objective": (row.get("expected") or {}).get("witness_objective"),
            "expected_checker": (row.get("expected") or {}).get("checker"),
            "conflict": row.get("conflict")}


def _seal_digest(entries: list[dict], version: int = 2) -> str:
    if version == 2:
        return _digest(sorted(_digest(e) for e in entries))
    # Read old seals with their original formula before upgrading them under the key lock.
    return _digest(sorted("|".join(str(e.get(k)) for k in ("canonical", "content", "witness", "checker"))
                          for e in entries))


def _write_seal(folder: Path, entries: list[dict], *, how: str, actor: str = "") -> dict:
    entries = sorted(entries, key=lambda e: str(e.get("canonical")))
    seal = {"version": 2, "count": len(entries), "digest": _seal_digest(entries), "entries": entries, "time": _now(),
            "how": how, "actor": actor or None}
    _write_json(folder / REGRESSION_SEAL, seal)
    return seal


def _recorded_additions(folder: Path) -> set[str]:
    """Every regression case name the key's history records as added (an independent trace for unsealed indexes)."""
    names: set[str] = set()
    try:
        lines = (folder / HISTORY).read_text().splitlines()
    except OSError:
        return names
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("action") == "regression":
            names |= {str(n) for n in event.get("witnesses") or []}
    return names


def _traces(folder: Path) -> list[str]:
    """Signs that regression evidence once existed: recorded additions, stored inputs, a damaged index moved aside."""
    out = [f"the history records {len(n)} added case(s) {sorted(n)[:6]}" for n in [_recorded_additions(folder)] if n]
    store = folder / "regression"
    if store.is_dir():
        files = sorted(p.name for p in store.glob("reg-*.json") if not p.name.endswith(".witness.json"))
        damaged = sorted(p.name for p in store.glob(DAMAGED + "*"))
        out += [f"{len(files)} stored input file(s) {files[:6]}"] if files else []
        out += [f"a damaged index was moved aside ({damaged[:3]})"] if damaged else []
    return out


def _regression_count(folder: Path) -> int:
    """How many regression cases the key REQUIRES (never fewer than ever recorded): the larger of the seal's count, the
    index's rows and the additions the history records. A corrupt or removed index never reads as 0 (issue 07)."""
    seal, _ = _read_seal(folder)
    _, rows, _ = _index_state(folder)
    return max(int((seal or {}).get("count") or 0), len(rows or []), len(_recorded_additions(folder)))


def _unsealed_policy(settings) -> str:
    """fora.toml [registry] unsealed_regressions: "hold" (default) or "accept" an index written before the seal."""
    sections = ((getattr(settings, "extra", None) or {}).get("sections") or {}) if settings is not None else {}
    value = str((sections.get("registry") or {}).get("unsealed_regressions") or "hold").lower()
    return value if value in ("hold", "accept") else "hold"


def _evidence(folder: Path, *, unsealed: str = "hold") -> dict:
    """The state of the key's required regression evidence (module comment above): {"state", "ok", "count" (cases
    required), "index" (rows read, None when unreadable), "sealed", "digest", "problems", "unsealed" (index rows the
    seal does not hold yet: they still run)}. States: "verified" and "empty" (ok); "needs-backfill" (an index written
    before the seal; ok only with unsealed="accept"); "missing", "corrupt", "inconsistent" (never ok: HOLD)."""
    seal, seal_error = _read_seal(folder)
    kind, rows, why = _index_state(folder)
    out = {"state": "verified", "ok": False, "count": _regression_count(folder),
           "index": len(rows) if rows is not None else None, "sealed": seal is not None,
           "digest": (seal or {}).get("digest"), "problems": [], "unsealed": []}
    problems = out["problems"]
    if seal_error:
        problems.append(f"the regression seal {REGRESSION_SEAL} is {seal_error}: the required count cannot be established")
        return out | {"state": "corrupt"}
    if seal is None:
        traces = _traces(folder)
        if kind == "corrupt":
            problems.append(f"the regression index is unreadable ({why})")
            return out | {"state": "corrupt"}
        if not rows:
            if not traces:
                return out | {"state": "empty", "ok": True}
            problems.append(f"the regression index is {'missing' if kind == 'absent' else 'empty'} but "
                            + "; ".join(traces))
            return out | {"state": "missing" if kind == "absent" else "inconsistent"}
        lost = sorted(_recorded_additions(folder) - {r.get("name") for r in rows})
        damaged = [t for t in traces if "damaged" in t]
        if lost or damaged:
            problems.append(f"the regression index lacks case(s) the registry recorded: {lost[:8]}" if lost
                            else damaged[0])
            return out | {"state": "inconsistent"}
        if unsealed != "accept":
            problems.append(f"the regression index has {len(rows)} row(s) but no independent seal (written before "
                            f"issue 07): backfill it with `{SEAL_COMMAND} --dry-run`, then without --dry-run")
        return out | {"state": "needs-backfill", "ok": unsealed == "accept"}
    entries = list(seal["entries"])
    version = seal.get("version")
    if version not in (1, 2) or not all(isinstance(e, dict) for e in entries) or \
            _seal_digest(entries, version) != seal.get("digest") or seal.get("count") != len(entries):
        problems.append(f"the regression seal {REGRESSION_SEAL} does not match its own count and digest")
        return out | {"state": "corrupt"}
    sealed = {str(e.get("canonical")): e for e in entries}
    if kind == "corrupt":
        problems.append(f"the regression index is unreadable ({why}): {len(sealed)} sealed case(s) cannot be read")
        return out | {"state": "corrupt"}
    if not rows and not sealed:
        return out | {"state": "empty", "ok": True}
    if kind == "absent":
        problems.append(f"the regression index is missing: {len(sealed)} sealed case(s) cannot be read")
        return out | {"state": "missing"}
    found = {}
    for row in rows:
        entry = _seal_entry(folder, row)
        found[str(entry["canonical"])] = entry
    lost = [e.get("name") for c, e in sealed.items() if c not in found]
    if len(found) != len(rows) or len(sealed) != len(entries):
        problems.append("duplicate canonical input in the regression index or seal")
    changed = []
    for c, e in sealed.items():
        if c not in found:
            continue
        fields = ("content", "witness", "checker", "name") if version == 1 else tuple(found[c])
        diff = [k for k in fields if k not in e or _digest(found[c][k]) != _digest(e[k])]
        if diff:
            changed.append(f"{e.get('name')} ({', '.join(diff)})")
    for entry in found.values():
        if entry["conflict"]:
            problems.append(f"{entry['name']}: contradictory feasibility evidence, investigate before release")
    # Bind current limits even on a read-only legacy registry. The rollout explicitly upgrades
    # legacy seals before dispatch, so future edits are also detected across launches.
    out["version"] = version
    out["digest"] = _seal_digest(list(found.values()))
    out["unsealed"] = [e["name"] for c, e in found.items() if c not in sealed]
    if lost:
        problems.append(f"the regression index lacks {len(lost)} of {len(sealed)} sealed case(s): {lost[:8]}")
    if changed:
        problems.append(f"sealed regression evidence changed or is gone (input, witness or checker version): "
                        f"{changed[:8]}")
    if problems:
        return out | {"state": "inconsistent"}
    return out | {"ok": True}


def regression_evidence(settings, key: dict) -> dict:
    """Issue 07: whether the key's required regression evidence is complete (_evidence). Every qualification, C5 and
    rollback holds unless "ok" (fora.required, release.recheck, _check_recheck)."""
    return _evidence(home(settings, key), unsealed=_unsealed_policy(settings))


def _reseal(folder: Path, seal: dict | None, before: str, names: list[str], actor: str) -> None:
    """After an addition (under the key's lock): the seal keeps every entry it had and takes the touched rows' current
    entries, so a damaged index can never shrink it. Without a seal, one is started only from a verifiably empty
    store; an index written before the seal stays "needs-backfill" (seal_regressions)."""
    _, rows, _ = _index_state(folder)
    rows = rows or []
    if seal is None:
        if before == "empty":
            _write_seal(folder, [_seal_entry(folder, r) for r in rows], how="add", actor=actor)
        return
    repair = before not in ("verified", "empty")
    if repair and (seal.get("version") != 2 or seal.get("count") != len(seal["entries"])
                   or not all(isinstance(e, dict) for e in seal["entries"])
                   or seal.get("digest") != _seal_digest(seal["entries"])):
        return  # never launder a damaged seal or upgrade a damaged legacy store
    entries = {str(e.get("canonical")): e for e in seal.get("entries") or []}
    for row in rows:
        if repair and str(_row_identity(folder, row)) in entries:
            continue  # preserve old commitments while sealing any new additions
        if seal.get("version") == 1 or row.get("name") in names:
            entry = _seal_entry(folder, row)
            entries[str(entry["canonical"])] = entry
    _write_seal(folder, list(entries.values()), how="add", actor=actor)


def seal_regressions(settings, slugs=None, *, dry_run: bool = False, actor: str = "migration") -> list[dict]:
    """Issue 07 migration (idempotent): every regression index of the registry written before the seal existed
    ("needs-backfill") gets its seal from its current rows, after checking that every row's input and witness is
    readable and that the history records no case the index lacks. Verified v1 seals are upgraded to v2
    using the current time limits and expectations. Damaged evidence is refused. `dry_run`: report only, write
    nothing. Returns one row per key."""
    root = location(settings)
    out: list[dict] = []
    names = list(slugs or []) or (sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
                                  if root.is_dir() else [])
    for slug in names:
        base = root / slug
        folders = sorted(p for p in base.iterdir() if p.is_dir() and ((p / "key.json").is_file()
                                                                       or (p / "regression").is_dir())) \
            if base.is_dir() else []
        for folder in folders:
            def settle() -> dict:
                found = _evidence(folder, unsealed="hold")
                row = {"problem": slug, "key_id": folder.name, "state": found["state"], "index": found["index"],
                       "count": found["count"]}
                upgrade = found["state"] == "verified" and found.get("version") == 1
                if found["state"] in ("verified", "empty") and not upgrade:
                    return row | {"action": "nothing to do"}
                if found["state"] != "needs-backfill" and not upgrade:
                    return row | {"action": "refused", "why": "; ".join(found["problems"])[:600]}
                _, rows, _ = _index_state(folder)
                entries = [_seal_entry(folder, r) for r in rows]
                broken = [e["name"] for e in entries if e["content"] is None or e["witness"] == "missing"]
                if broken:
                    return row | {"action": "refused", "why": f"row(s) whose input or witness is gone: {broken[:8]}"}
                if dry_run:
                    return row | {"action": "would seal", "sealed": len(entries), "digest": _seal_digest(entries)}
                seal = _write_seal(folder, entries, how="backfill", actor=actor)
                _history(folder, "regression-seal", count=seal["count"], digest=seal["digest"], actor=actor,
                         why="verified v1 to v2 seal upgrade" if upgrade else "backfill of an unsealed index")
                return row | {"action": "sealed", "sealed": seal["count"], "digest": seal["digest"]}

            if dry_run:  # no lock file, no write
                out.append(settle())
            else:
                with _flock(folder / ".lock"):
                    out.append(settle())
    return out


def _add_regression(folder: Path, witnesses: list, *, failed_by: str | None = None, why: str = "",
                    actor: str = "", checker: str | None = None) -> dict:
    """Copy witness cases (fora.types.Case or dicts) into the key's regression suite, one row per CANONICAL input
    (a renamed or key-reordered copy of a known input adds nothing; its name is kept as an alias). `failed_by`: the
    exact hash whose confirmed failure these cases witness (recorded on the row, also for inputs already present).
    A dict item may carry "registry": {"checker", "verified", "origin"} (the migration's resolved evidence) and
    "failure": the captured failure detail (output, checker message, termination), kept as the entry's "detail".
    Each failed_by entry names its failure identity (issue 21): the hash, the checker version ("checker") and the
    canonical input ("canonical"); one entry per (hash, checker) on a row (an entry without a checker counts as the
    row's, else the key's), so replaying a failure, or reporting it under another name, adds nothing.
    Returns {"added": [names], "noted": [names whose failed_by grew], "present": [names], "skipped": [why]}."""
    index_path = folder / "regression" / "cases.json"
    index = _regression_rows(folder)
    by_id = {_row_identity(folder, row): row for row in index}
    out = {"added": [], "noted": [], "present": [], "updated": [], "skipped": []}
    changed = False
    for item in witnesses or []:
        row_in = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        meta = dict(row_in.pop("registry", None) or {})
        detail = row_in.pop("failure", None)
        source = Path(str(row_in.get("path") or ""))
        if not source.is_file():
            out["skipped"].append(f"{row_in.get('name')}: input file missing ({source})")
            continue
        raw = source.read_bytes()
        digest = _canonical(source)
        identity = digest[0] if digest else sha256(raw)
        row = by_id.get(identity)
        if row is None:
            name = f"reg-{identity[:12]}"
            target = folder / "regression" / f"{name}.json"
            _write(target, raw)
            expected = dict(row_in.get("expected") or {})
            witness = expected.get("witness")
            if witness and Path(str(witness)).is_file():
                copy = folder / "regression" / f"{name}.witness.json"
                _write(copy, Path(str(witness)).read_bytes())
                expected["witness"] = str(copy)
            row = {"name": name, "path": str(target), "time_limit": int(row_in.get("time_limit") or 60),
                   "kind": "regression", "reference": None, "expected": expected or None,
                   "source": row_in.get("name"), "content": sha256(raw), "canonical": identity,
                   "loose": digest[1] if digest else None, "checker": meta.get("checker") or checker,
                   "verified": meta.get("verified"), "origin": meta.get("origin"), "aliases": [],
                   "failed_by": [], "added": _now(), "actor": actor or None}
            index.append(row)
            by_id[identity] = row
            out["added"].append(name)
            changed = True
        else:
            out["present"].append(row["name"])
            # One canonical input may arrive via multiple kits or the replay ledger.
            # Preserve the strictest limit and the strongest available witness.
            previous = _digest(row)
            expected = dict(row.get("expected") or {})
            incoming = dict(row_in.get("expected") or {})
            old = True if expected.get("witness") else expected.get("feasible")
            new = True if incoming.get("witness") else incoming.get("feasible")
            if old is not None and new is not None and old != new:
                row["conflict"] = True
            elif incoming.get("witness") and not expected.get("witness"):
                witness = Path(str(incoming["witness"]))
                if witness.is_file():
                    copy = folder / "regression" / f"{row['name']}.witness.json"
                    _write(copy, witness.read_bytes())
                    row["expected"] = expected | incoming | {"feasible": True, "witness": str(copy)}
                else:
                    out["skipped"].append(f"{row_in.get('name')}: missing witness")
            elif new is not None and old is None:
                row["expected"] = expected | incoming
            if row_in.get("time_limit") is not None:
                row["time_limit"] = min(int(row["time_limit"]), int(row_in["time_limit"]))
            if _digest(row) != previous:
                out["updated"].append(row["name"])
                changed = True
            alias = row_in.get("name")
            if alias and alias != row.get("source") and alias not in (row.get("aliases") or []):
                row.setdefault("aliases", []).append(alias)
                changed = True
            if meta.get("verified") and not row.get("verified"):
                row["verified"], row["checker"] = meta.get("verified"), meta.get("checker")
                changed = True
        version = meta.get("checker") or checker or row.get("checker")
        known = {(f.get("sha256"), f.get("checker") or row.get("checker") or checker) for f in row.get("failed_by") or []}
        if failed_by and (failed_by, version) not in known:
            entry = {"sha256": failed_by, "case": row_in.get("name"), "canonical": identity, "checker": version,
                     "why": str(why)[:300], "time": _now(), "actor": actor or None}
            if isinstance(detail, dict) and detail:
                entry["detail"] = detail
            row.setdefault("failed_by", []).append(entry)
            if row["name"] not in out["added"]:
                out["noted"].append(row["name"])
            changed = True
        elif failed_by and isinstance(detail, dict) and detail:  # the same failure again: keep a detail it lacked
            for f in row.get("failed_by") or []:
                if (f.get("sha256"), f.get("checker") or row.get("checker") or checker) == (failed_by, version) \
                        and not f.get("detail"):
                    f["detail"] = detail
                    changed = True
                    break
    if changed:
        _write_json(index_path, index)
    return out


def regression_suite(settings, key: dict) -> dict:
    """The key's regression suite as {"cases": [fora.types.Case], "missing": [{"name", "why"}], "size": rows,
    "evidence": regression_evidence()}: every row whose input (and, when it names one, feasible solution) is readable
    becomes a Case (its limit, and in `expected` the feasible solution, its objective and the checker version); the
    others are listed in "missing" so a caller can HOLD instead of silently running fewer cases (issue 07). Evidence
    that is not complete (a corrupt, truncated or removed index, an unsealed one, a sealed case gone) is listed in
    "missing" too: never read as fewer required cases."""
    from fora.types import Case

    folder = home(settings, key)
    cases, missing = [], []
    rows = _regression_rows(folder)
    evidence = regression_evidence(settings, key)
    if not evidence["ok"]:
        missing += [{"name": f"(regression evidence: {evidence['state']})", "why": why} for why in evidence["problems"]]
    for r in rows:
        path = _located(folder, r.get("path"))
        expected = dict(r.get("expected") or {}) or None
        if path is None:
            missing.append({"name": r.get("name"), "why": f"input missing: {r.get('path')}"})
            continue
        if expected and expected.get("witness"):
            witness = _located(folder, expected["witness"])
            if witness is None:
                missing.append({"name": r.get("name"), "why": f"feasible solution missing: {expected['witness']}"})
                continue
            expected["witness"] = str(witness)
        if expected is not None and r.get("checker"):
            expected.setdefault("checker", r["checker"])  # the checker version its feasible solution was judged by
        cases.append(Case(name=r["name"], path=str(path), time_limit=int(r["time_limit"]), kind="regression",
                          expected=expected))
    return {"cases": cases, "missing": missing, "size": len(rows), "evidence": evidence}


def regression_cases(settings, key: dict) -> list:
    """The key's regression suite as fora.types.Case objects (every rollback target must pass them). Rows whose
    files are missing are left out here; regression_suite() reports them."""
    return regression_suite(settings, key)["cases"]


def regression_rows(settings, key: dict) -> list[dict]:
    """The key's regression rows as stored (origin, checker verdict, failed_by, aliases)."""
    return _regression_rows(home(settings, key))


RESTORED = "restored regression"  # the expected "why" prefix restore_failures writes on a restored failure


def regression_tally(folder: Path) -> dict:
    """Implementation plan task 14 (read-only): what one key's regression suite holds now. "count": the cases it
    REQUIRES (never fewer than ever recorded: the seal, the index and the history's additions, _regression_count);
    "index": the index's rows; "restored": rows restore_failures wrote (their expected "why" starts with RESTORED);
    "added": every other row (A6 defeats, later disclosures); their names; the evidence "state" (_evidence: verified,
    empty, needs-backfill, missing, corrupt, inconsistent) and whether a seal exists."""
    rows = _regression_rows(folder)
    restored = [str(r.get("name")) for r in rows
                if str((r.get("expected") or {}).get("why") or "").startswith(RESTORED)]
    added = [str(r.get("name")) for r in rows if str(r.get("name")) not in set(restored)]
    evidence = _evidence(folder)
    return {"count": _regression_count(folder), "index": len(rows), "restored": len(restored), "added": len(added),
            "restored_names": restored, "added_names": added, "evidence": evidence["state"],
            "sealed": evidence["sealed"]}


def regression_counts(settings, slugs=None, *, problems: dict | None = None) -> list[dict]:
    """Implementation plan task 14: every problem key's regression and restored-case counts as the registry holds them
    NOW (read-only: recompute at launch, additions included). `slugs`: the problems (default: every problem folder of
    the registry); `problems`: {slug: fora.types.Problem} marks the problem's CURRENT key ("current" True or False;
    None without the problem). One row per recorded key: {"problem", "key_id", "current"} | regression_tally."""
    root = location(settings)
    if slugs is None:
        slugs = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) \
            if root.is_dir() else []
    out = []
    for slug in slugs:
        problem = (problems or {}).get(slug)
        current = key_id(key_of(problem, settings)) if problem is not None else None
        for key in keys(settings, slug):
            if not all(k in key for k in ("problem", "spec", "checker", "env")):
                continue
            found = key_id(key)
            out.append({"problem": slug, "key_id": found, "current": None if current is None else found == current}
                       | regression_tally(home(settings, key)))
    return out


def failures(settings, key: dict | None, sha: str, *, _folder: Path | None = None,
             _rows: list[dict] | None = None) -> list[dict]:
    """Recorded failures of `sha` on the key's CURRENT regression suite: [{"name", "case", "why", "time",
    "canonical", "checker", "detail"}], one per failed_by entry. The failure identity (issue 21) is (sha, checker,
    canonical): an entry's own "canonical" and "checker", else the row's canonical input and checker version, else
    the key's checker. `_rows`: rows to read instead of the stored index (a migration's dry run)."""
    folder = _folder if _folder is not None else home(settings, key)
    out = []
    for row in (_rows if _rows is not None else _regression_rows(folder)):
        for f in row.get("failed_by") or []:
            if f.get("sha256") == sha:
                out.append({"name": row.get("name"), "case": f.get("case"), "why": f.get("why"), "time": f.get("time"),
                            "canonical": f.get("canonical") or _row_identity(folder, row),
                            "checker": f.get("checker") or row.get("checker") or (key or {}).get("checker"),
                            "detail": f.get("detail")})
    return out


def add_regressions(settings, key: dict, witnesses: list, *, failed_by: str | None = None, why: str = "",
                    actor: str = "coordinator") -> dict:
    """Add witness cases to the key's regression suite (deduplicated by canonical input) and record `failed_by`.
    New cases change the evidence every rollback, qualification and package relies on: the generation moves (a
    snapshot taken before is stale) and every staged package carrying this problem is invalidated."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        before = _evidence(folder)["state"]
        seal, _ = _read_seal(folder)
        kind, _, damage = _index_state(folder)
        if kind == "corrupt":  # issue 07: never overwritten; kept aside for restoration, the seal still remembers
            aside = folder / "regression" / f"{DAMAGED}{int(time.time() * 1000)}"
            os.replace(folder / "regression" / "cases.json", aside)
            _history(folder, "regression-damaged", why=f"unreadable regression index ({damage}) moved to {aside.name} "
                     "before an addition", actor=actor)
        result = _add_regression(folder, list(witnesses or []), failed_by=failed_by, why=why, actor=actor,
                                 checker=key.get("checker"))
        if result["added"] or result["present"] or result["noted"]:
            _reseal(folder, seal, before, result["added"] + result["present"] + result["noted"], actor)
        moved = result["added"] + result["updated"]
        if moved:
            _save_eligibility(folder, data, key)
        if moved or result["noted"]:
            _history(folder, "regression", sha=failed_by, why=why, actor=actor, witnesses=result["added"],
                     updated=result["updated"], failed_by_noted=result["noted"], generation=data["generation"])
    if moved:
        result["invalidated"] = invalidate_problem_packages(
            settings, key["problem"], f"regression evidence changed: {moved} added or updated ({why[:200]})")
        _expose_regressions(settings, key, result["added"])
    if failed_by and (result["added"] or result["noted"]) and record(settings, key, failed_by) is not None:
        attach(settings, key, failed_by, "failures", {"why": why, "actor": actor,
                                                      "cases": result["added"] + result["noted"]})
    return result


PROBE_NAME = re.compile(r"adv\d+-k\d+-\d+")  # what A6's adversarial loop names its probes


def mark_probes(settings, key: dict, *, dry_run: bool = False, actor: str = "cli") -> list[str]:
    """Runs before 2026-12-27 stored an A6 probe outside the loop's training sample without its origin, so it read as an
    ordinary blocking case. Give those rows the label new ones carry (fora.team_evidence._absorb): they stay in the
    suite and run everywhere, as advice under [combined] extremes. Only a row an A6 probe named, with a recorded failure
    class and no origin, changes. Returns their names. Idempotent."""
    from fora import feasibility

    folder = home(settings, key)
    if dry_run and not folder.is_dir():
        return []

    def settle() -> list[str]:
        state, rows, _ = _index_state(folder)
        found = []
        for row in rows or []:
            expected = row.get("expected") or {}
            if (PROBE_NAME.fullmatch(str(row.get("source") or "")) and expected.get("class") in feasibility.FEASIBILITY
                    and not any(expected.get(k) for k in ("defeat", "a6_probe", "disclosed_from", "suite_id"))):
                row["expected"] = expected | {"a6_probe": True}
                found.append(row["name"])
        if found and not dry_run:
            if _evidence(folder)["state"] != "verified":
                raise Refused(f"{key['problem']}: the regression evidence is not verified; repair it first")
            data = _eligibility(folder)
            _write_json(folder / "regression" / "cases.json", rows)
            _save_eligibility(folder, data, key)
            _history(folder, "regression-origin", names=found, why="A6 probes stored without their origin", actor=actor,
                     generation=data["generation"])
        return found

    if dry_run:
        return settle()
    with locked(settings, key):
        found = settle()
    if found:
        invalidate_problem_packages(settings, key["problem"], f"regression evidence relabelled: {found}")
    return found


def _expose_regressions(settings, key: dict, names: list[str]) -> None:
    """Registry regression inputs are known to everyone: record them (role regression) in the specification's
    shared exposure records (fora.suites.Exposure), so no worktree can draw one as a scored case. Best effort."""
    try:
        from fora import suites

        exposure = suites.Exposure(location(settings) / key["problem"] / "exposure" / key["spec"][:16], key["problem"],
                                   key["spec"], str(Path(settings.root).resolve()))
        rows = {r["name"]: r for r in _regression_rows(home(settings, key))}
        with exposure.locked(write=True) as data:
            for name in names:
                path = _located(home(settings, key), (rows.get(name) or {}).get("path"))
                digest = _canonical(path) if path else None
                if digest:
                    suites._note_case(data, digest, role_="regression", name=name, run="registry", track=None,
                                      worktree=exposure.worktree, shared=True)
    except Exception:  # noqa: BLE001 - the overlap record must never block a registry transition
        pass


def suspend(settings, key: dict, sha: str, *, why: str, witnesses: list | None = None,
            actor: str = "coordinator") -> dict:
    """A confirmed blocking failure of `sha`: it leaves the eligible set for good (an incumbent leaves its post:
    no incumbent until a new comparison or a rechecked rollback), its witnesses join the key's regression suite
    with `failed_by` = sha, and staged packages containing it are invalidated. Idempotent. A champion (protect) is
    suspended only for a failure on a public case; any other is recorded with its witnesses and changes nothing else."""
    folder = home(settings, key)
    # failures.witnesses supplies serialized cases with diagnostic detail. Other callers pass Case objects.
    public_failure = any((w.get("kind") if isinstance(w, dict) else getattr(w, "kind", None)) == "public"
                         for w in witnesses or [])
    if sha in protected(folder) and not public_failure:
        if witnesses:
            add_regressions(settings, key, list(witnesses), failed_by=sha, why=why, actor=actor)
        with locked(settings, key):
            _history(folder, "champion kept", sha=sha, why=why, actor=actor)
        return view(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        fresh = sha not in data["suspended"]
        if fresh:
            data["suspended"][sha] = {"time": _now(), "why": why, "actor": actor,
                                      "was_incumbent": data["incumbent"] == sha}
            data["eligible"].pop(sha, None)
            if data["incumbent"] == sha:
                data["incumbent"] = None
            _save_eligibility(folder, data, key)
            _history(folder, "suspend", sha=sha, why=why, actor=actor, generation=data["generation"])
            cands = _candidates(folder)
            if sha in cands:
                cands[sha] |= {"status": "suspended", "suspended": {"time": _now(), "why": why}}
                _write_json(folder / CANDIDATES, cands)
    if record(settings, key, sha) is not None and fresh:
        attach(settings, key, sha, "suspension", {"why": why, "actor": actor})
    invalidate_packages(settings, sha, why)  # first: packages carrying these bytes say so
    if witnesses:  # then the witnesses join the suite (other packages of the problem become stale too)
        add_regressions(settings, key, list(witnesses), failed_by=sha, why=why, actor=actor)
    return view(settings, key)


def _check_recheck(key: dict, folder: Path, sha: str, recheck: dict, what: str, settings=None) -> None:
    """A recheck must show that these exact bytes passed the key's CURRENT regression suite: ok, the hash, the suite
    size, the names of the cases it ran (`regression_cases`: a count-only recheck is refused) covering every current
    case and, when the suite is not empty, the canonical input digests it executed (`inputs`) covering every current
    row's input (cases swapped at a constant count, or a row whose input changed under its name, are refused).
    Incomplete regression evidence (issue 07: a corrupt, truncated, removed or unsealed index) refuses whatever the
    recheck says."""
    evidence = _evidence(folder, unsealed=_unsealed_policy(settings))
    if not evidence["ok"]:
        raise Refused(f"{key['problem']}: {what} {sha[:12]} holds: the required regression evidence is "
                      f"{evidence['state']}: " + "; ".join(evidence["problems"])[:500])
    rows = _regression_rows(folder)
    suite = len(rows)
    ran = recheck.get("regression_cases") if isinstance(recheck, dict) else None
    executed = recheck.get("inputs") if isinstance(recheck, dict) else None
    problems = []
    if not isinstance(ran, list):
        problems.append("it names no regression cases it ran (a count-only recheck)")
        ran = []
    missing = sorted({r["name"] for r in rows} - set(ran))
    if missing:
        problems.append(f"not run: {missing}")
    if rows and (not evidence["digest"] or not isinstance(recheck, dict)
                 or recheck.get("regression_digest") != evidence["digest"]):
        problems.append("the measured regression seal does not match the current suite and limits")
    if rows and not isinstance(executed, list):
        problems.append("it records no input digests it executed")
    elif rows:
        unrun = sorted(str(r.get("name")) for r in rows if _row_identity(folder, r) not in set(map(str, executed)))
        if unrun:
            problems.append(f"the inputs it executed are not the current ones of {unrun[:8]}")
    if not recheck or recheck.get("ok") is not True or recheck.get("sha256") != sha \
            or int(recheck.get("regression", -1)) != suite or problems:
        raise Refused(f"{key['problem']}: {what} {sha[:12]} needs a passing recheck of these bytes against the current "
                      f"regression suite ({suite} case(s)" + (f"; {'; '.join(problems)}" if problems else "")
                      + f"); got {recheck}")


def rollback(settings, key: dict, sha: str, *, expected: str, recheck: dict, why: str,
             actor: str = "coordinator") -> dict:
    """Make an earlier eligible hash the incumbent again. `recheck` must show that the exact bytes passed the
    key's CURRENT regression suite and the public cases ({"ok": True, "regression": <suite size seen>, ...}). A
    hash with a recorded failure on a current regression case never returns, whatever the recheck says."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        if token(data) != expected:
            raise Conflict(f"{key['problem']}: the registry changed since the recheck (now {token(data)})")
        _refuse_blocked(key, folder, data, sha, "return")
        if sha not in data["eligible"]:
            raise Refused(f"{key['problem']}: {sha[:12]} is not an eligible version")
        _check_recheck(key, folder, sha, recheck, "a rollback to", settings)
        previous = data["incumbent"]
        refused = displaced(settings, key, review_status(settings, key, sha), previous) if previous != sha else None
        if refused:
            raise Refused(f"{key['problem']}: no rollback to {sha[:12]}: {refused}")
        from fora import changes

        broken = changes.unverified(settings, key, sha)
        if broken:
            raise Refused(f"{key['problem']}: no rollback to {sha[:12]}: {broken}")
        data["incumbent"] = sha
        _save_eligibility(folder, data, key)
        _supersede_fallback(folder, f"rolled back to {sha[:12]}")
        _history(folder, "rollback", sha=sha, replaces=previous, why=why, actor=actor,
                 recheck={k: recheck.get(k) for k in ("ok", "regression", "public", "cases")},
                 generation=data["generation"])
        basis = publication(settings, key, sha)  # the publication whose release evidence the rollback relies on
        base_folder = record_dir(settings, key, sha) / PUBLICATIONS / str((basis or {}).get("id"))
        _authorize(settings, key, sha, kind="rollback", generation=data["generation"], token_before=expected, actor=actor,
                   why=why, publication=(basis or {}).get("id"), info=(basis or {}).get("info") or (
                       record(settings, key, sha) or {}).get("info"),
                   evidence={n: base_folder / "evidence" / n for n in (basis or {}).get("evidence") or []},
                   extra={"recheck": {k: recheck.get(k) for k in ("ok", "regression", "regression_cases", "inputs",
                                                                  "required", "public", "cases", "time")},
                          "replaces": previous})  # task 6: a successful recheck is its own authorization
    attach(settings, key, sha, "rollback-recheck", recheck)
    return view(settings, key)


# ------------------------------------------------------------------------------------------ authorship

AUTHOR_ROLES = ("a1", "literature", "a2", "a3", "a4", "a6", "generator")  # fora's author roles (fora.tracks)
REVIEW_WORDS = ("review", "audit", "checker", "a5", "verif")  # roles that judge rather than write, in any call record


def _family(model: str) -> str:
    from fora import config

    return config.family(model)


def _authorship(models: list[str], sources: list[str]) -> dict:
    models = list(dict.fromkeys(m for m in models if m))
    return {"models": models, "families": sorted({_family(m) for m in models}), "sources": sources,
            "status": "known" if models else "unknown"}


def authorship_from_bindings(paths, sha: str, candidate: str | None) -> dict:
    """The author models a set of review bindings state for these exact bytes (author_models_used of a binding bound
    to them, or to the recorded candidate when the binding names no artifact)."""
    models, sources = [], []
    for path in paths or []:
        path = Path(path)
        binding = _read_json(path, None)
        if not isinstance(binding, dict):
            continue
        bound = binding.get("artifact_sha256")
        if binding.get("scope") == "change":  # a combined run's change review names one change's writer (fora.changes)
            continue
        if (bound and bound != sha) or (not bound and candidate and binding.get("subject") != candidate):
            continue
        used = [str(m) for m in binding.get("author_models_used") or [] if m]
        if used:
            models += used
            sources.append(f"review binding {path.name}")
    return _authorship(models, sources)


def authorship_from_run(run_dir: Path | None) -> dict:
    """The models that answered the author roles in a fora run's call records (fora.tracks.models_used)."""
    if not run_dir or not Path(run_dir).is_dir():
        return _authorship([], [])
    from fora import tracks

    try:
        used = tracks.models_used(Path(run_dir), AUTHOR_ROLES)
    except Exception:  # noqa: BLE001 - an unreadable call record establishes nothing
        used = []
    return _authorship(used, [f"author calls of run {run_dir}"] if used else [])


def authorship_from_calls(path: Path | None) -> dict:
    """The models of every non-reviewing role in a call record of another workflow (JSON lines with "role" and
    "model"), e.g. the design folder an archive's manifest names as a solver's source."""
    models = []
    try:
        lines = Path(path).read_text().splitlines() if path else []
    except OSError:
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        role = str(row.get("role") or "").lower()
        model = row.get("answered") or row.get("model")
        if model and not any(word in role for word in REVIEW_WORDS):
            models.append(str(model))
    return _authorship(models, [f"author calls in {path}"] if models else [])


def authorship(settings, key: dict, sha: str) -> dict:
    """Authorship provenance recorded at import (record info "authorship", else the latest "authorship" attachment):
    {"models", "families", "sources", "status"}; status "unknown" when nothing established it. The release review
    (issue 01) asks the model family opposite these authors and holds when they are unknown."""
    entry = record(settings, key, sha) or {}
    found = (entry.get("info") or {}).get("authorship")
    if not isinstance(found, dict) or found.get("status") != "known":  # issue 03: a later attachment can establish
        files = sorted((record_dir(settings, key, sha) / "attachments").glob("*-authorship.json"))  # what the import
        later = [a for a in (_read_json(f, None) for f in reversed(files))   # could not (an "unknown" never hides it)
                 if isinstance(a, dict) and a.get("status") == "known"]
        found = later[0] if later else found or (_read_json(files[-1], None) if files else None)
    return found if isinstance(found, dict) else _authorship([], [])


def _ensure_authorship(settings, key: dict, sha: str, found: dict) -> None:
    """Attach authorship provenance to a record that holds none yet (records are immutable: an attachment)."""
    if found.get("status") == "known" and authorship(settings, key, sha).get("status") != "known":
        attach(settings, key, sha, "authorship", found)


# ------------------------------------------------------------------------------------------ archived candidates


def awaiting(settings, key: dict) -> list[tuple[str, dict]]:
    """Archived candidates of the key (status awaiting or qualified), earliest first."""
    rows = [(s, c) for s, c in _candidates(home(settings, key)).items() if c.get("status") in (AWAITING, QUALIFIED)]
    return sorted(rows, key=lambda r: float(r[1].get("since") or 0.0))


def _note_provenance(folder: Path, sha: str, provenance: dict) -> bool:
    """Add one archive / submission / ledger sighting of `sha` (deduplicated by its "source"). Retrospective only:
    nothing that ranks or prompts reads provenance.json."""
    path = folder / PROVENANCE
    data = _read_json(path, {})
    rows = data.setdefault(sha, [])
    if any(r.get("source") == provenance.get("source") for r in rows):
        return False
    rows.append(dict(provenance) | {"time": _now()})
    _write_json(path, data)
    return True


def provenance(settings, key: dict, sha: str) -> list[dict]:
    return list(_read_json(home(settings, key) / PROVENANCE, {}).get(sha) or [])


def import_candidate(settings, key: dict, data: bytes, *, provenance: dict, evidence: dict | None = None,
                     reviews: list | None = None, parent: dict | None = None, actor: str = "inventory") -> dict:
    """An archived solver (its exact bytes) as a candidate AWAITING QUALIFICATION (issue 03): an immutable record and
    an entry in candidates.json. It is never eligible and never the incumbent through import: qualify() admits it to
    comparisons, and only a comparison win and C5 publish it. Bytes the key already records are a duplicate (the
    sighting is added to provenance.json). Eligibility, the generation and the comparison token are unchanged.
    `provenance` must name its "source"; never put portal scores in it. Returns {"sha256", "disposition",
    "status"}."""
    sha = sha256(data)
    folder = home(settings, key)
    if record(settings, key, sha) is not None:
        with locked(settings, key):
            elig, cands = _eligibility(folder), _candidates(folder)
            status = ("incumbent" if elig["incumbent"] == sha else "suspended" if sha in elig["suspended"]
                      else "eligible" if sha in elig["eligible"] else (cands.get(sha) or {}).get("status") or "recorded")
            fresh = _note_provenance(folder, sha, provenance)
        _ensure_authorship(settings, key, sha, provenance.get("authorship") or {})
        if not fresh and status in (AWAITING, QUALIFIED) and str((cands.get(sha) or {}).get("why")) \
                == f"imported from {provenance.get('source')}":
            return {"sha256": sha, "disposition": "imported", "status": status}  # the same import, repeated
        return {"sha256": sha, "disposition": "duplicate", "status": status}
    info = {"origin": provenance.get("origin") or "archive", "candidate": provenance.get("candidate"),
            "method": provenance.get("method"), "run": provenance.get("run"), "imported_as": "awaiting qualification",
            "source": provenance.get("source"), "label": provenance.get("label"),
            "editable": bool(parent and "candidate.json" in parent), "flags": list(provenance.get("flags") or []),
            "authorship": provenance.get("authorship") or _authorship([], [])}
    save_record(settings, key, data, info=info, evidence=evidence, reviews=reviews, parent=parent,
                worktree=provenance.get("worktree_root"))
    with locked(settings, key):
        cands = _candidates(folder)
        if sha not in cands:
            cands[sha] = {"status": AWAITING, "since": _now(), "why": f"imported from {provenance.get('source')}",
                          "label": provenance.get("label"), "editable": info["editable"], "flags": info["flags"],
                          "actor": actor}
            _write_json(folder / CANDIDATES, cands)
            _history(folder, "awaiting", sha=sha, source=provenance.get("source"), actor=actor)
        _note_provenance(folder, sha, provenance)
    return {"sha256": sha, "disposition": "imported", "status": AWAITING}


def qualify(settings, key: dict, sha: str, *, recheck: dict, why: str, actor: str = "coordinator") -> dict:
    """Admit an archived candidate to comparisons (it then appears in contenders()). Requires a passing recheck of
    its exact bytes against the key's CURRENT regression suite and the public cases (release.recheck), the hash not
    suspended and without a recorded failure, and a record under this key (the same specification, checker and
    environment: compatible specifications). Independent review and equal-budget validation follow in the comparison
    and C5. Bumps the generation: the contender set changed, so a running comparison must restart."""
    folder = home(settings, key)
    with locked(settings, key):
        data, cands = _eligibility(folder), _candidates(folder)
        entry = cands.get(sha)
        if entry is None or entry.get("status") not in (AWAITING, QUALIFIED):
            raise Refused(f"{key['problem']}: {sha[:12]} is not an archived candidate awaiting qualification")
        _refuse_blocked(key, folder, data, sha, "be qualified")
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]} under this key (incompatible specification?)")
        _check_recheck(key, folder, sha, recheck, "qualifying", settings)
        entry |= {"status": QUALIFIED, "qualification": {
            "time": _now(), "why": why, "actor": actor, "regression": int(recheck.get("regression", 0)),
            "recheck": {k: recheck.get(k) for k in ("ok", "cases", "public", "regression", "time")}}}
        cands[sha] = entry
        _write_json(folder / CANDIDATES, cands)
        _save_eligibility(folder, data, key)
        _history(folder, "qualified", sha=sha, why=why, actor=actor, generation=data["generation"])
        _authorize(settings, key, sha, kind="qualification", generation=data["generation"], token_before=None,
                   actor=actor, why=why, info=(record(settings, key, sha) or {}).get("info"),
                   extra={"recheck": {k: recheck.get(k) for k in ("ok", "regression", "regression_cases", "inputs",
                                                                  "required", "public", "cases", "time")}})
    attach(settings, key, sha, "qualification", recheck)
    return view(settings, key)


# ------------------------------------------------------------------------------------------ loader requalification
#
# Reviewer P0 (compact serialization). Until fora.engine.LOADER wrote compact JSON (LOADER_VERSION "compact-1"),
# every composed solver wrote its answer with the default separators ", " and ": " (loaders "legacy-1", "legacy-2"),
# so an answer that fits the 16 MiB limit compactly could exceed it: StockSim 14e906614129 wrote 20,709,117 bytes on a
# large adversarial case (too_large), 13,893,474 compactly. Such a solver may be sound: only the fixed harness text
# around it was at fault. It is NEVER repaired, un-suspended or made eligible in place (a suspended hash stays
# suspended for good: its bytes would fail the same witness again). Instead its editable source is recomposed with the
# current loader, mechanically, into NEW bytes (a new SHA-256), recorded as a candidate AWAITING QUALIFICATION with
# its provenance (recomposed from <sha> with loader <name>, and why). From there only the normal path decides: a
# comparison (the paired run's common comparison, which takes awaiting candidates through its rotation, or a release
# contest) measures it under every hard gate with the same limits as every contender and qualifies it
# (coordinator._Run.settle_archived; authorship is inherited from the original, so its reviewer is the model opposite
# those authors) or suspends it with its own failures; only a comparison win and C5 with that independent review
# publish it. Run by every paired run at pin time ([paired] requalify_loader, default true: requalify_at_pin) and by
# `python -m fora.registry requalify-loader [SLUG ...] [--dry-run]`.
# Plan task 9: the earlier pipeline's compositions (fora.wrappers legacy-generate-cuts-1: its generate_cuts hook, the
# body and the starter toolkit's spaced loader; StockSim f3246e824cc7) recompose too: their own hook and body kept
# verbatim after fora's fixed hooks, then the compact loader (fora.wrappers.recompose; refused when the changed fixed
# text binds a name the solver reads). verify_recomposition re-derives a recorded recomposition from the original's
# stored bytes: the exact-byte check without which no comparison measures it (coordinator.archived_versions).

TOO_LARGE_CLASS = "too_large"  # = fora.types.TOO_LARGE: an answer file over engine.MAX_SOLUTION_BYTES (never checked)
RECOMPOSED = "recomposition.json"  # the new record's evidence: what was recomposed, from what, with what, and why


def _status_of(folder: Path, sha: str) -> str:
    """A recorded hash's standing in its key: incumbent, suspended, eligible, its candidates.json status, or
    "recorded" (a record and nothing else). Read only."""
    elig, cands = _eligibility(folder), _candidates(folder)
    return ("incumbent" if elig["incumbent"] == sha else "suspended" if sha in elig["suspended"]
            else "eligible" if sha in elig["eligible"] else (cands.get(sha) or {}).get("status") or "recorded")


def _attachment_class(folder: Path, names: set[str]) -> tuple[str | None, str | None]:
    """The failure class that a run of these exact bytes, attached to their record (a replay or a recheck: "details"
    per failed case with its captured status, or "rows" with "case" and "status"), gives one of `names`, the latest
    attachment first: (class, attachment file name); (None, None) when no attachment names a failure of them."""
    files = sorted((folder / "attachments").glob("*.json"), reverse=True) if (folder / "attachments").is_dir() else []
    for path in files:
        data = _read_json(path, None)
        if not isinstance(data, dict):
            continue
        details = data.get("details") if isinstance(data.get("details"), dict) else {}
        for name in sorted(names):
            found = details.get(name)
            if isinstance(found, dict) and found.get("status"):
                return str(found["status"]), path.name
        for row in data.get("rows") or []:
            if isinstance(row, dict) and row.get("case") in names and row.get("status") not in (None, "ok"):
                return str(row["status"]), path.name
    return None, None


def failure_evidence(settings, key: dict, sha: str) -> list[dict]:
    """Every recorded failure of `sha` on the key's CURRENT regression suite (its failed_by entries) with the failure
    CLASS and where the class comes from, the most specific evidence first:
        detail          the failure's own captured detail (failed_by[].detail, issue 21): the status of that run
        attachment ...  a run of these exact bytes attached to their record (a replay or recheck naming the case)
        case            the class the case was recorded with when it joined the suite (expected.class, e.g. A6's
                        defeat of the incumbent that made it a regression case), for a failure that kept none itself
    [{"name", "case", "class", "source", "why"}]; "class" None when nothing recorded one. Read only."""
    folder = home(settings, key)
    out = []
    for row in _regression_rows(folder):
        for entry in row.get("failed_by") or []:
            if entry.get("sha256") != sha:
                continue
            detail = entry.get("detail") if isinstance(entry.get("detail"), dict) else {}
            klass, source = (str(detail["status"]), "detail") if detail.get("status") else (None, None)
            if klass is None:
                klass, found = _attachment_class(folder / "records" / sha,
                                                 {n for n in (row.get("name"), entry.get("case")) if n})
                source = f"attachment {found}" if klass else None
            if klass is None and (row.get("expected") or {}).get("class"):
                klass, source = str(row["expected"]["class"]), "case"
            out.append({"name": row.get("name"), "case": entry.get("case"), "class": klass, "source": source,
                        "why": entry.get("why")})
    return out


def _recomposition(settings, key: dict, sha: str, *, loader: str = "current") -> dict:
    """How the stored bytes of `sha` were assembled, and the same assembly with `loader` (an engine.LOADERS name,
    default the current one). Read only.
    {"outcome": "recomposable" | "current loader" | "not recoverable", "loader": the engine.LOADERS entry the bytes end
    with (None for a foreign format), "format": the wrapper table's format (fora.wrappers), "source": "recorded
    candidate" (the record's parent/candidate.json, with its A4 module, reproduces the exact bytes with that loader) |
    "recovered body" (no such candidate: fora.wrappers.recompose, the fixed text removed mechanically by the wrapper
    table, accepted only when composing the body again reproduces the exact bytes) | None, "candidate", "text"
    (engine.compose with `loader`), "prefix_sha256" (the original's bytes before its loader), "identical_before_loader",
    "prepended", "why"}. Only fixed framework text changes, never the solver: a fora format keeps every byte before its
    loader; a foreign one (plan task 9: the earlier pipeline's legacy-generate-cuts-1) keeps its own hook and body
    verbatim after fora's fixed hooks; and no name the changed text binds may be one the solver reads
    (wrappers.rebound)."""
    from fora import engine, wrappers
    from fora.types import Candidate

    out = {"outcome": "not recoverable", "loader": None, "format": None, "source": None, "candidate": None,
           "text": None, "identical_before_loader": None, "prepended": None, "why": ""}
    try:
        text = solver_bytes(settings, key, sha).decode()
    except (OSError, UnicodeDecodeError, Refused) as error:
        return out | {"why": f"its stored bytes cannot be read: {type(error).__name__}: {error}"}
    target = engine.loader_version(loader)
    cand, why = None, []
    path = record_dir(settings, key, sha) / "parent" / "candidate.json"
    if path.is_file():
        try:
            recorded = Candidate.from_dict(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError) as error:
            recorded = None
            why.append(f"its recorded candidate is unreadable ({type(error).__name__})")
        if recorded is not None and engine.has_loader(recorded.solver):
            why.append("its recorded solver body already holds a loader (never composed again)")
        elif recorded is not None:
            name = next((n for n in engine.LOADERS
                         if engine.compose(recorded.solver, recorded.strengthening, loader=n) == text), None)
            if name:
                cand, out["loader"], out["source"] = recorded, name, "recorded candidate"
                out["format"] = f"fora-{engine.loader_version(name)}"
            else:
                why.append("its recorded candidate reproduces the stored bytes with none of the known loaders")
    if cand is not None:
        out["candidate"] = cand
        if engine.loader_version(out["loader"]) == target:
            return out | {"outcome": "current loader", "why": f"its {out['source']} already ends with the {target} "
                          "loader: the answer's serialization cannot be the cause"}
        fresh = engine.compose(cand.solver, cand.strengthening, loader=loader)
        old_tail = engine.LOADERS[out["loader"]]
        prefix = text[:len(text) - len(old_tail)]
        if not (engine.loader_of(fresh) == loader and fresh[:len(fresh) - len(engine.LOADERS[loader])] == prefix):
            return out | {"why": "the recomposition would change more than the fixed loader: refused"}
        names = wrappers.rebound(prefix, prepended="", old_footer=old_tail, new_footer=engine.LOADERS[loader])
        if names:
            return out | {"why": f"the loaders bind name(s) {names} that the solver reads: refused"}
        return out | {"outcome": "recomposable", "text": fresh, "prefix_sha256": sha256(prefix),
                      "identical_before_loader": True,
                      "why": f"its {out['source']} reproduces the stored bytes with the {out['loader']} loader"}
    plan = wrappers.recompose(text, sha256=sha, loader=loader)
    out["format"] = plan["format"]
    if plan["outcome"] not in (wrappers.RECOMPOSABLE, wrappers.CURRENT):
        why.append(f"wrapper table v{plan['table']}: {plan['outcome']}: {plan['why']}"
                   + ("" if plan["format"] else ": no editable source to recompose"))
        return out | {"source": "recovered body" if plan["format"] else None, "why": "; ".join(why)}
    info = (record(settings, key, sha) or {}).get("info") or {}
    cand = Candidate(solver=plan["source"], origin=str(info.get("origin") or "archive"),
                     method=str(info.get("method") or "historical version"), parent=sha[:12],
                     notes=f"solver body recovered mechanically from {sha} by the wrapper table ({plan['format']}: "
                           "the fixed loader removed" + ("" if plan["loader"] else ", the original's own hook kept")
                           + ")")
    out |= {"candidate": cand, "loader": plan["loader"], "source": "recovered body"}
    if plan["outcome"] == wrappers.CURRENT:
        return out | {"outcome": "current loader", "why": f"its recovered body already ends with the {target} loader: "
                      "the answer's serialization cannot be the cause"}
    return out | {"outcome": "recomposable", "text": plan["text"], "prefix_sha256": plan["kept_sha256"],
                  "identical_before_loader": plan["identical_before_loader"], "prepended": plan["prepended"],
                  "why": f"its recovered body ({plan['why']})"}


def verify_recomposition(settings, key: dict, sha: str) -> dict:
    """The exact-byte check of a recorded recomposition (plan task 9): its bytes are derived AGAIN from the ORIGINAL's
    stored bytes (hash-checked) by the same mechanical route (_recomposition with the loader it recorded) and compared
    byte for byte with the stored bytes of `sha` (hash-checked); its recorded editable candidate must compose to them
    too. A comparison never measures a recomposition that fails it (coordinator.archived_versions). Read only.
    {"ok", "sha256", "original", "loader", "format", "source", "why"}"""
    from fora import engine
    from fora.types import Candidate

    info = (record(settings, key, sha) or {}).get("info") or {}
    original = info.get("recomposed_from")
    out = {"ok": False, "sha256": sha, "original": original, "loader": info.get("loader"), "format": None,
           "source": None, "why": ""}
    if not original:
        return out | {"why": f"{sha[:12]} is not a recorded recomposition (no recomposed_from)"}
    name = next((n for n in engine.LOADERS if engine.loader_version(n) == info.get("loader")), None)
    if name is None:
        return out | {"why": f"it names the loader {info.get('loader')!r}, which engine.LOADERS no longer holds"}
    try:
        stored = solver_bytes(settings, key, sha).decode()
    except (OSError, UnicodeDecodeError, Refused) as error:
        return out | {"why": f"its stored bytes cannot be read: {type(error).__name__}: {error}"}
    plan = _recomposition(settings, key, original, loader=name)
    out |= {"format": plan.get("format"), "source": plan.get("source")}
    if plan["outcome"] != "recomposable":
        return out | {"why": f"the original {original[:12]} does not recompose again: {plan['why']}"[:600]}
    if plan["text"] != stored:
        return out | {"why": f"the bytes derived again from {original[:12]} differ from the stored bytes"}
    try:
        cand = Candidate.from_dict(json.loads((record_dir(settings, key, sha) / "parent" / "candidate.json").read_text()))
    except (OSError, ValueError, TypeError) as error:
        return out | {"why": f"its recorded candidate is unreadable ({type(error).__name__})"}
    if engine.compose(cand.solver, cand.strengthening, loader=name) != stored:
        return out | {"why": "its recorded candidate does not compose to the stored bytes"}
    return out | {"ok": True, "why": f"derived again from {original[:12]} ({plan['source']}, {plan.get('format')}) "
                                     f"with the {info.get('loader')} loader: byte for byte the stored bytes"}


def released(settings, key: dict, sha: str) -> dict | None:
    """The registry's evidence that `sha` was once a RELEASE (published, made eligible or rolled back to), whatever it
    is now: its latest such history event, else its own publication record; None when it never was. Read only."""
    events = [e for e in history(settings, key)
              if e.get("sha") == sha and e.get("action") in ("publish", "eligible", "rollback")]
    if events:
        e = events[-1]
        return {"action": e["action"], "time": e.get("time"), "generation": e.get("generation"),
                "why": str(e.get("why") or "")[:300]}
    pubs = [p for p in publications(settings, key, sha) if p.get("status") == PUBLISHED]
    if pubs:
        return {"action": "publication", "time": pubs[-1].get("time"), "generation": pubs[-1].get("generation"),
                "why": str(pubs[-1].get("why") or "")[:300]}
    return None


def repaired_release(settings, key: dict, sha: str) -> dict:
    """Plan task 9, bullet 2: whether `sha` is a REPRODUCIBLY REPAIRED RELEASE CANDIDATE: a recorded recomposition
    (requalify_loader) that passes its exact-byte check (verify_recomposition), of an original the registry once
    released (released) and every one of whose recorded failures on the current regression suite is an answer over
    the size limit (failure_evidence class too_large: the framework's serialization, nothing else). The paired plan
    gives such a candidate a predeclared comparison slot (fora.paired.REPAIR_RULE). Read only: it changes no standing;
    the candidate still awaits qualification in a comparison. {"repaired", "original", "released", "failures",
    "exact", "why"}"""
    info = (record(settings, key, sha) or {}).get("info") or {}
    original = info.get("recomposed_from")
    out = {"repaired": False, "sha256": sha, "original": original, "released": None, "failures": [], "exact": None}
    if not original:
        return out | {"why": "not a recomposition"}
    out["released"] = released(settings, key, original)
    if out["released"] is None:
        return out | {"why": f"its original {original[:12]} was never released (never published or eligible)"}
    out["failures"] = [{k: e.get(k) for k in ("name", "case", "class", "source")}
                       for e in failure_evidence(settings, key, original)]
    if not out["failures"]:
        return out | {"why": f"its original {original[:12]} has no recorded failure on the current regression suite"}
    other = [e for e in out["failures"] if e["class"] != TOO_LARGE_CLASS]
    if other:
        return out | {"why": f"its original {original[:12]} did not fail solely on the answer's serialization: "
                             f"{[(e['name'], e['class']) for e in other]}"}
    check = verify_recomposition(settings, key, sha)
    out["exact"] = {k: check.get(k) for k in ("ok", "format", "source", "loader", "why")}
    if not check["ok"]:
        return out | {"why": f"its recomposition fails the exact-byte check: {check['why']}"}
    return out | {"repaired": True, "why": f"the release {original[:12]} ({out['released']['action']}) failed only "
                                          f"with answers over the size limit on {[e['name'] for e in out['failures']]};"
                                          f" its recomposition reproduces exactly ({check['why']})"}


def _inherited_authorship(settings, key: dict, sha: str) -> dict:
    """The recomposed bytes' authors are the original's (coordinator.recorded_authors: its review bindings, its run's
    author calls, its recorded provenance): the solver body is byte-identical and the loader is fixed framework text
    no model wrote. Unknown stays unknown (a comparison then measures it only, never qualifies it). Read only."""
    from fora.coordinator import recorded_authors

    found = recorded_authors(settings, key, sha)
    models = [str(m) for m in found.get("models") or [] if m]
    return _authorship(models, [f"inherited from {sha[:12]} (the same solver body; only the fixed loader differs): "
                                + "; ".join(found.get("sources") or [])] if models else [])


def requalify_loader(settings, key: dict, *, dry_run: bool = False, actor: str = "requalify-loader") -> list[dict]:
    """Reviewer P0 (the section comment above): every recorded solver of `key` whose failure evidence on the CURRENT
    regression suite is an answer over the size limit (failure_evidence class too_large: suspended or merely with a
    recorded failure), recomposed with the current loader as a NEW candidate awaiting qualification. One row per such
    solver: {"problem", "key_id", "sha256", "status" (its own standing, never changed), "evidence", "loader_from",
    "source", "authorship", "new_sha256", "outcome", "why"}, outcome one of
        recorded          the new bytes are a new immutable record (evidence RECOMPOSED, the original's candidate and
                          formulation as its editable parent, authorship inherited) and a candidates.json entry with
                          status awaiting; a history event "awaiting" with recomposed_from and loader; a sighting in
                          provenance.json; a "recomposed" attachment on the ORIGINAL record. Dry run: "would record"
        already recorded  the new bytes have a record already: their own standing stands (a recomposition that was
                          suspended in a comparison is never offered again; one awaiting or qualified stays so)
        current loader    the bytes already end with the current loader: serialization cannot be the fix
        not recoverable   no recorded candidate or mechanically recovered body reproduces the exact bytes
    Never eligible, never the incumbent, never qualified here; the original's eligibility, suspension and failures are
    untouched; the generation and the comparison token do not move (like an import). Idempotent. `dry_run` reads only
    (no lock, no file, no event): it lists what a run would record."""
    from fora import engine

    folder = home(settings, key)
    if not (folder / "records").is_dir():
        return []
    elig = _eligibility(folder)
    rows = []
    for sha in dict.fromkeys([*elig["suspended"], *sorted(_failed_hashes(folder))]):
        original = record(settings, key, sha)
        sized = [e for e in failure_evidence(settings, key, sha) if e["class"] == TOO_LARGE_CLASS]
        if original is None or not sized:
            continue
        plan = _recomposition(settings, key, sha)
        row = {"problem": key["problem"], "key_id": key_id(key), "sha256": sha, "status": _status_of(folder, sha),
               "evidence": sized, "loader_from": engine.loader_version(plan["loader"]) or plan.get("format"),
               "format": plan.get("format"), "source": plan["source"], "authorship": None, "new_sha256": None}
        if plan["outcome"] != "recomposable":
            rows.append(row | {"outcome": plan["outcome"], "why": plan["why"]})
            continue
        data = plan["text"].encode()
        new = sha256(data)
        authorship = _inherited_authorship(settings, key, sha)
        row |= {"new_sha256": new, "authorship": authorship}
        existing = record(settings, key, new)
        interrupted = existing is not None and (existing.get("info") or {}).get("recomposed_from") == sha \
            and _status_of(folder, new) == "recorded"  # a record whose candidate entry was never written: complete it
        if existing is not None and not interrupted:
            rows.append(row | {"outcome": "already recorded", "new_status": _status_of(folder, new),
                               "why": "the recomposed bytes are recorded already: their own standing stands"})
            continue
        cases = sorted({e["case"] or e["name"] for e in sized})
        why = (f"recorded failure(s) with an answer over the {engine.MAX_SOLUTION_BYTES:,}-byte limit on {cases} "
               f"(evidence: {sorted({str(e['source']) for e in sized})}) under the {row['loader_from']} loader, which "
               f"wrote JSON with the default separators; {plan['why']}; recomposed with the {engine.LOADER_VERSION} "
               "loader (compact JSON), " + ("the bytes before the loader identical" if plan["identical_before_loader"]
                                           else "the original's bytes before its loader kept verbatim after fora's "
                                                "fixed hooks"))
        if dry_run:
            rows.append(row | {"outcome": "would record", "why": why})
            continue
        info0 = original.get("info") or {}
        cand = plan["candidate"]
        source = f"recomposed from {sha} with the {engine.LOADER_VERSION} loader"
        flags = [f"recomposed from {sha[:12]} ({row['loader_from']} -> {engine.LOADER_VERSION} loader): awaits "
                 "qualification in a comparison; never eligible through recomposition"]
        if authorship["status"] != "known":
            flags.append("authorship unknown: a comparison measures it only, never qualifies it")
        info = {"origin": info0.get("origin") or cand.origin, "candidate": cand.id,
                "method": info0.get("method") or cand.method, "run": info0.get("run"),
                "imported_as": "awaiting qualification", "source": source,
                "label": f"{sha[:12]} recomposed with the {engine.LOADER_VERSION} loader",
                "recomposed_from": sha, "loader": engine.LOADER_VERSION, "loader_from": row["loader_from"],
                "why": why, "editable": True, "flags": flags, "authorship": authorship}
        parent_dir = record_dir(settings, key, sha) / "parent"
        parent = ({"candidate.json": parent_dir / "candidate.json"} if plan["source"] == "recorded candidate"
                  else {"candidate.json": cand.to_dict()})
        if (parent_dir / "formulation.json").is_file():
            parent["formulation.json"] = parent_dir / "formulation.json"
        evidence = {RECOMPOSED: {"recomposed_from": sha, "status_of_original": row["status"], "source": plan["source"],
                                 "loader_from": row["loader_from"], "loader": engine.LOADER_VERSION,
                                 "format": plan.get("format"), "prefix_sha256": plan["prefix_sha256"],
                                 "identical_before_loader": bool(plan["identical_before_loader"]),
                                 "prepended": plan.get("prepended"),
                                 "failures": sized, "why": why, "actor": actor, "time": _now(),
                                 "rule": "never eligible through recomposition: a comparison qualifies or suspends it "
                                         "under every hard gate; only a win and C5 with an independent review "
                                         "publish it"}}
        save_record(settings, key, data, info=info, evidence=evidence, parent=parent,
                    worktree=original.get("worktree"))
        with locked(settings, key):
            cands = _candidates(folder)
            if new not in cands and _status_of(folder, new) == "recorded":
                cands[new] = {"status": AWAITING, "since": _now(), "why": f"{source}: {why}"[:900],
                              "label": info["label"], "editable": True, "flags": flags, "actor": actor,
                              "recomposed_from": sha, "loader": engine.LOADER_VERSION}
                _write_json(folder / CANDIDATES, cands)
                _history(folder, "awaiting", sha=new, source=source, recomposed_from=sha, loader=engine.LOADER_VERSION,
                         loader_from=row["loader_from"], why=why, actor=actor)
            _note_provenance(folder, new, {"source": source, "recomposed_from": sha, "loader": engine.LOADER_VERSION,
                                           "label": info["label"], "actor": actor})
        attach(settings, key, sha, "recomposed", {"sha256": new, "loader": engine.LOADER_VERSION,
                                                  "loader_from": row["loader_from"], "why": why, "actor": actor})
        rows.append(row | {"outcome": "recorded", "why": why})
    return rows


def requalify_at_pin(settings, key: dict, *, actor: str, log=print) -> list[dict]:
    """The paired run's pin-time step (fora.paired.pin_incumbent; [paired] requalify_loader, default true):
    requalify_loader on the key before the pin and the budget read it, so a recomposition joins this run's rotation of
    awaiting candidates. Never stops a pin: an error is returned as a row. Returns the rows (empty: nothing to do)."""
    if not bool((getattr(settings, "paired", None) or {}).get("requalify_loader", True)):
        return []
    try:
        rows = requalify_loader(settings, key, actor=actor)
    except Exception as error:  # noqa: BLE001 - a requalification problem never stops the pin
        rows = [{"problem": key.get("problem"), "outcome": "error", "why": f"{type(error).__name__}: {error}"}]
    for row in rows:
        log(f"loader requalification: {str(row.get('sha256') or '')[:12]} {row.get('outcome')}"
            + (f" -> {row['new_sha256'][:12]}" if row.get("new_sha256") else "") + f": {str(row.get('why'))[:200]}")
    return rows


def _inventory_note(settings, row: dict) -> dict:
    """Upsert one archived hash's disposition in <registry>/inventory.json (keyed by source and hash)."""
    path = location(settings) / INVENTORY
    with _flock(location(settings) / ".inventory.lock"):
        rows = _read_json(path, [])
        ident = (row.get("source"), row.get("problem"), row.get("sha256"))
        rows = [r for r in rows if (r.get("source"), r.get("problem"), r.get("sha256")) != ident]
        rows.append(dict(row) | {"time": _now()})
        _write_json(path, rows)
    return row


def inventory(settings) -> list[dict]:
    return _read_json(location(settings) / INVENTORY, [])


def history(settings, key: dict) -> list[dict]:
    path = home(settings, key) / HISTORY
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def records(settings, key: dict) -> list[str]:
    """Every recorded hash of a key (suspended ones included), most recent record first."""
    folder = home(settings, key) / "records"
    if not folder.is_dir():
        return []
    rows = [(p.name, (_read_json(p / "record.json", {}) or {}).get("time") or 0.0) for p in folder.iterdir()
            if p.is_dir() and not p.name.startswith(".") and (p / "record.json").is_file()]
    return [sha for sha, _ in sorted(rows, key=lambda r: -float(r[1]))]


def keys(settings, slug: str) -> list[dict]:
    """Every key recorded for a problem (several when the specification, checker or image changed)."""
    folder = location(settings) / slug
    if not folder.is_dir():
        return []
    return [_read_json(p / "key.json", {}) for p in sorted(folder.iterdir()) if (p / "key.json").is_file()]


# ---------------------------------------------------------------------------------------------- snapshots


def package_regression_digest(settings, key: dict) -> dict:
    """Issue 24, bound to the issue-07 seal: what a staged package relies on in the key's REQUIRED regression evidence.
    The evidence must be "verified" against its seal or genuinely "empty" (_evidence; an index written before the seal
    is held whatever [registry] unsealed_regressions says). Anything else (a removed, truncated or corrupt index, a
    lost or damaged seal, a sealed case gone or changed, a required input or feasible solution that cannot be read) is
    "held": no count, no cases, and no package is built or verified on it (fora.submission). Otherwise one entry per
    index row, as the seal holds it: its canonical input id, the bytes of its input and of its feasible solution, and
    the checker version that judged it (`failed_by` is left out: a failure recorded against other bytes changes nothing
    a package carries; a package's own solver is rechecked apart); the digest is the SEAL'S formula over them, so with
    every row sealed it IS the seal's digest. {"count", "digest", "state" ("ok" | "empty" | "held"), "evidence" (the
    issue-07 state), "seal" (the seal's digest), "problems", "cases": [{"name", "canonical", "input", "witness",
    "checker"}]}."""
    folder = home(settings, key)
    evidence = _evidence(folder, unsealed="hold")
    out = {"evidence": evidence["state"], "seal": evidence["digest"], "problems": list(evidence["problems"])}
    if evidence["state"] in PACKAGE_EVIDENCE:
        _, rows, _ = _index_state(folder)
        entries = [_seal_entry(folder, row) for row in rows or []]
        digest = _seal_digest(entries)
        broken = [e["name"] for e in entries if e["content"] is None or e["witness"] == "missing"]
        if broken:
            out["problems"].append(f"required regression row(s) whose input or feasible solution cannot be read: "
                                   f"{broken[:8]}")
        elif evidence["sealed"] and not evidence["unsealed"] and digest != evidence["digest"]:
            out["problems"].append(f"the regression index and its seal {REGRESSION_SEAL} describe different evidence "
                                   f"(digest {digest[:12]}, sealed {str(evidence['digest'])[:12]})")
        else:
            cases = [{"name": e["name"], "canonical": e["canonical"], "input": e["content"], "witness": e["witness"],
                      **{k: e[k] for k in ("checker", "expected_checker", "feasible", "witness_objective", "time_limit")}}
                     for e in entries]
            return out | {"count": len(cases), "digest": digest, "state": "ok" if cases else "empty", "cases": cases}
    return out | {"count": None, "digest": _digest(["held", out["evidence"], out["problems"]]), "state": "held",
                  "cases": []}


def snapshot(settings, problems: dict[str, dict]) -> dict:
    """The eligibility of the requested problems at one moment ({slug: key}); its digest changes whenever any of
    them changes (publication, suspension, rollback, new eligible version, new regression evidence, a
    qualification: each moves the generation) and whenever the content of the required regression evidence changes
    (package_regression_digest, issue 24: a rewritten input moves no generation). "regression_state" ("ok", "empty" or
    "held") and "regression_evidence" (the issue-07 state) say whether that evidence can carry a package at all."""
    rows = {}
    for slug, key in sorted(problems.items()):
        v = view(settings, key)
        required = package_regression_digest(settings, key)
        rows[slug] = {"key": key, "key_id": v["key_id"], "generation": v["generation"], "incumbent": v["incumbent"],
                      "token": v["token"], "suspended": sorted(v["suspended"]), "fallback": v["fallback"],
                      "fallback_digest": v["fallback_digest"], "fallback_serial": v["fallback_serial"],
                      "regression": v["regression"], "regression_digest": required["digest"],
                      "regression_state": required["state"], "regression_evidence": required["evidence"]}
    return {"registry": str(location(settings)), "time": _now(), "problems": rows,
            "digest": _digest({s: [r["key_id"], r["generation"], r["incumbent"], r["fallback"], r["regression_digest"],
                                   r["fallback_digest"]] for s, r in rows.items()})}


def stale(settings, snap: dict) -> list[str]:
    """Problems whose eligibility, fallback designation (task 6: its whole content, by designation_digest, even with
    the same hash) or required regression evidence changed since `snap` was taken (empty: the snapshot is current)."""
    out = []
    for slug, row in (snap.get("problems") or {}).items():
        v = view(settings, row["key"])
        if v["generation"] != row["generation"] or v["incumbent"] != row["incumbent"] \
                or v["fallback"] != row.get("fallback", v["fallback"]):
            out.append(f"{slug}: generation {row['generation']} -> {v['generation']}, incumbent "
                       f"{(row['incumbent'] or '-')[:12]} -> {(v['incumbent'] or '-')[:12]}, fallback "
                       f"{(row.get('fallback') or '-')[:12]} -> {(v['fallback'] or '-')[:12]}")
        elif "fallback_digest" in row and v["fallback_digest"] != row["fallback_digest"]:
            out.append(f"{slug}: the fallback designation of {(v['fallback'] or '-')[:12]} changed (serial "
                       f"{row.get('fallback_serial')} -> {v['fallback_serial']}: its tier, evidence, unresolved cases "
                       "or warnings)")
        elif row.get("regression_digest") is not None:
            now = package_regression_digest(settings, row["key"])
            if now["digest"] != row["regression_digest"]:
                out.append(f"{slug}: the required regression evidence changed (its content digest moved)"
                           + (f"; it is now held ({now['evidence']}): " + "; ".join(now["problems"])[:300]
                              if now["state"] == "held" else ""))
    return out


PACKAGE_PENDING, PACKAGE_READY = "pending", "ready"


def register_package(settings, manifest: Path, entries: dict[str, str], digest: str, *,
                     status: str = PACKAGE_READY, designations: dict[str, str] | None = None) -> str:
    """Register a staged package (issue 24: the builder registers it PENDING before its last freshness check, so an
    invalidation that lands meanwhile marks it; package_ready then completes it). `designations`: problem ->
    designation_digest of each designated fallback entry it carries (task 6; verification compares them). Returns the
    package id."""
    pid = f"pkg-{int(time.time() * 1000)}-{os.getpid()}-{os.urandom(4).hex()}"
    with _flock(location(settings) / ".packages.lock"):
        path = location(settings) / PACKAGES
        rows = _read_json(path, [])
        rows.append({"id": pid, "manifest": str(manifest), "entries": entries, "snapshot": digest, "time": _now(),
                     "valid": True, "status": status, "designations": dict(designations or {})})
        _write_json(path, rows)
    return pid


def package_ready(settings, package_id: str, *, check=None, manifest_sha256: str | None = None) -> dict:
    """Issue 24: complete a PENDING package, atomically under the packages lock: refused (the row comes back with
    valid False) when an invalidation marked it after registration, or when `check()` (the freshness check against
    the snapshot) names a reason, which invalidates it here. A writer that changes the registry after this point either
    invalidates the ready row (new regression evidence, a suspension) or is caught by verification's recheck."""
    with _flock(location(settings) / ".packages.lock"):
        path = location(settings) / PACKAGES
        rows = _read_json(path, [])
        row = next((r for r in rows if r.get("id") == package_id), None)
        if row is None:
            return {"id": package_id, "valid": False, "invalidated": {"why": "the package is not registered"}}
        if row.get("valid"):
            reasons = list(check() if check else [])
            if reasons:
                row["valid"] = False
                row["invalidated"] = {"time": _now(), "package": package_id,
                                      "why": "stale before it was ready: " + "; ".join(reasons)}
            else:
                row |= {"status": PACKAGE_READY, "ready": _now(), "manifest_sha256": manifest_sha256}
            _write_json(path, rows)
        return dict(row)


def invalidate_package(settings, package_id: str, why: str) -> list[str]:
    """Mark one staged package invalid (issue 24: verification found it stale). Returns the manifests touched."""
    return _invalidate(settings, None, {"package": package_id}, why, package_id=package_id)


def packages(settings) -> list[dict]:
    return _read_json(location(settings) / PACKAGES, [])


def invalidate_packages(settings, sha: str, why: str) -> list[str]:
    """Mark every staged package containing `sha` invalid (packages.json, and INVALIDATED.json beside its
    manifest). Returns the manifests touched."""
    return _invalidate(settings, lambda entries: sha in entries.values(), {"sha256": sha}, why)


def invalidate_problem_packages(settings, slug: str, why: str) -> list[str]:
    """Mark every staged package carrying problem `slug` invalid: its required regression evidence changed, so the
    solver it carries was never checked against the current suite (rebuild from a fresh snapshot)."""
    return _invalidate(settings, lambda entries: slug in entries, {"problem": slug}, why)


def _invalidate(settings, hit, what: dict, why: str, *, package_id: str | None = None) -> list[str]:
    path = location(settings) / PACKAGES
    if not path.is_file():
        return []
    touched = []
    with _flock(location(settings) / ".packages.lock"):
        rows = _read_json(path, [])
        for row in rows:
            if row.get("valid") and (row.get("id") == package_id if package_id else hit(row.get("entries") or {})):
                row["valid"] = False
                # the package id travels into the marker beside the manifest: it names the package it is about
                row["invalidated"] = {"time": _now(), **what, "why": why, "package": row.get("id")}
                touched.append(row["manifest"])
                marker = Path(row["manifest"]).with_name(Path(row["manifest"]).stem + ".INVALIDATED.json")
                try:
                    marker.write_text(json.dumps(row["invalidated"], indent=2))
                except OSError:
                    pass
        if touched:
            _write_json(path, rows)
    return touched


# ---------------------------------------------------------------------------------------------- migration


def _run_artifacts(runs_dir: Path | None, run: str | None, candidate: str | None) -> tuple[dict, list, list]:
    """(parent artifacts, review paths, unresolved defects) of a recorded release from its run folder."""
    if not runs_dir or not run:
        return {}, [], []
    folder = Path(runs_dir) / run
    if not folder.is_dir():
        return {}, [], []
    parent = {}
    if candidate and (folder / "solutions" / candidate / "candidate.json").is_file():
        parent["candidate.json"] = folder / "solutions" / candidate / "candidate.json"
    if (folder / "formulation.json").is_file():
        parent["formulation.json"] = folder / "formulation.json"
    state = _read_json(folder / "state.json", {})
    defects = [{"source": "repair", "failing": r.get("failing"), "owner": r.get("owner"), "time": r.get("time")}
               for r in state.get("repairs") or []
               if r.get("outcome") == "unresolved" and r.get("incumbent") == candidate]
    return parent, [], defects


def _rerooted(raw, runs_dir: Path | None, run: str | None) -> Path | None:
    """A path recorded in a run folder, found again: first under `runs_dir`/<run>/ (the folder the import names, e.g.
    a copy), then as recorded."""
    if not raw:
        return None
    raw = str(raw)
    tries = []
    if runs_dir and run:
        marker = "/" + str(run).strip("/") + "/"
        at = raw.find(marker)
        if at >= 0:
            tries.append(Path(runs_dir) / run / raw[at + len(marker):])
    tries.append(Path(raw))
    return next((p for p in tries if p.is_file()), None)


def resolve_failures(runs_dir: Path | None, run: str | None, names: list[str]) -> tuple[list[dict], list[dict]]:
    """Each failing case name recorded by a run -> its original input, feasible solution and limit, from the run's
    frozen kit (a5_private/coordinator-kit.json: regression, stress, tiny) or else its state.json case lists.
    Returns (found: [{"name", "path", "time_limit", "expected", "origin"}], problems: [{"name", "why"}]); a missing
    input or feasible solution, and a case not known to be feasible, are problems (never a blocking regression)."""
    found, problems = [], []
    if not runs_dir or not run:
        return [], [{"name": n, "why": "the run folder is unknown (pass --runs)"} for n in names]
    folder = Path(runs_dir) / run
    kit_path = folder / KIT_FILE
    kit = _read_json(kit_path, {}) or {}
    state = _read_json(folder / "state.json", {}) or {}
    index: dict[str, tuple[dict, str]] = {}
    for part in ("regression", "stress", "tiny"):
        for row in kit.get(part) or []:
            index.setdefault(row.get("name"), (row, f"{KIT_FILE} ({part})"))
    for part, rows in (state.get("cases") or {}).items():
        for row in rows or []:
            index.setdefault(row.get("name"), (row, f"state.json cases ({part})"))
    for name in sorted(dict.fromkeys(names)):
        if name not in index:
            problems.append({"name": name, "why": f"not found in {kit_path} or {folder / 'state.json'}"})
            continue
        row, where = index[name]
        expected = dict(row.get("expected") or {})
        path = _rerooted(row.get("path"), runs_dir, run)
        if path is None:
            problems.append({"name": name, "why": f"input missing: {row.get('path')}"})
            continue
        if expected.get("feasible") is not True:
            problems.append({"name": name, "why": "no known feasible solution (feasibility unknown): not a blocking "
                                                  "regression case"})
            continue
        witness = _rerooted(expected.get("witness"), runs_dir, run)
        if witness is None:
            problems.append({"name": name, "why": f"feasible solution missing: {expected.get('witness')}"})
            continue
        expected["witness"] = str(witness)
        found.append({"name": name, "path": str(path), "time_limit": int(row.get("time_limit") or 60),
                      "expected": expected, "origin": {"run": str(run), "case": name, "where": where,
                                                       "input": str(row.get("path")),
                                                       "witness": str((row.get("expected") or {}).get("witness"))}})
    return found, problems


def verify_witness(problem, python: str | None, case: dict) -> dict:
    """The published checker's verdict on a case's feasible solution: {"ok", "status", "message", "objective",
    "expected_objective", "checker", "by", "time"}. Without a checker or an algorithm interpreter: ok None."""
    expected = case.get("expected") or {}
    out = {"checker": checker_digest(problem), "by": "the published checker", "time": _now(),
           "expected_objective": expected.get("witness_objective")}
    if not getattr(problem, "checker", None) or not python:
        return out | {"ok": None, "status": None, "message": "not verified: no published checker or no algorithm "
                                                              "interpreter (build .envs first)"}
    from fora import engine
    from fora.types import OK

    status, message, objective = engine.check(python, problem.checker, str(case["path"]), Path(expected["witness"]))
    out |= {"ok": status == OK, "status": status, "message": str(message)[:300], "objective": objective}
    target = expected.get("witness_objective")
    if out["ok"] and isinstance(target, (int, float)) and objective is not None \
            and abs(float(objective) - float(target)) > 1e-6 * max(1.0, abs(float(target))):
        out["note"] = f"the checker's objective {objective} differs from the recorded {target}: the checker's is kept"
    return out


def restore_failures(settings, key: dict, problem, sha: str, names: list[str], *, runs_dir: Path | None,
                     run: str | None, python: str | None, why: str, actor: str = "migration",
                     origin: dict | None = None) -> dict:
    """Issue 02: copy the evidence of `sha`'s recorded failures into the registry as regression cases. Each name is
    resolved to its original input, feasible solution and limit (resolve_failures), the solution is verified by the
    published checker under the key's checker version, and the verified cases are added with `failed_by` = sha
    (deduplicated by canonical input; a second migration adds nothing). Missing and invalid files are reported, never
    added. Returns {"failing", "added", "noted", "present", "missing", "invalid", "unverified"}."""
    report = {"failing": sorted(set(names)), "added": [], "noted": [], "present": [], "missing": [], "invalid": [],
              "unverified": []}
    found, problems = resolve_failures(runs_dir, run, names)
    report["missing"] = problems
    witnesses = []
    for case in found:
        verdict = verify_witness(problem, python, case)
        if verdict["ok"] is None:
            report["unverified"].append({"name": case["name"], "why": verdict["message"]})
            continue
        if not verdict["ok"]:
            report["invalid"].append({"name": case["name"], "why": f"the published checker rejects the feasible "
                                                                   f"solution: {verdict['message']}"})
            continue
        expected = dict(case["expected"])
        if verdict.get("note"):
            expected["witness_objective"] = verdict["objective"]
        expected["why"] = (f"restored regression: {case['name']} failed by {sha[:12]} ({why[:160]}); "
                           + str(expected.get("why") or ""))[:600]
        witnesses.append({"name": case["name"], "path": case["path"], "time_limit": case["time_limit"],
                          "kind": "regression", "expected": expected,
                          "registry": {"checker": verdict["checker"], "verified": verdict,
                                       "origin": dict(case["origin"]) | dict(origin or {})}})
    if witnesses:
        result = add_regressions(settings, key, witnesses, failed_by=sha, why=why, actor=actor)
        for k in ("added", "noted", "present"):
            report[k] = result[k]
        report["missing"] += [{"name": s.split(":")[0], "why": s} for s in result["skipped"]]
    return report


def _editable(runs_dir: Path | None, run: str | None, candidate: str | None, sha: str) -> dict:
    """Parent artifacts of a version ONLY when its recorded candidate recomposes to exactly `sha` with a known loader
    (issue 03: recover editable source only when it reproduces the archived hash)."""
    parent, _, _ = _run_artifacts(runs_dir, run, candidate)
    path = parent.get("candidate.json")
    if path is None:
        return {}
    try:
        from fora import engine
        from fora.types import Candidate

        cand = Candidate.from_dict(json.loads(Path(path).read_text()))
        if engine.has_loader(cand.solver):
            return {}
        if any(sha256(engine.compose(cand.solver, cand.strengthening, loader=name)) == sha for name in engine.LOADERS):
            return parent
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return {}


def _flags(entry: dict) -> list[str]:
    """What a ledger entry says about its own verification (Docker off, no C5 review, ...)."""
    flags = []
    scores = entry.get("scores") or {}
    c5 = entry.get("c5") or {}
    docker = ((scores.get("docker") or c5.get("docker") or {}) or {}).get("status")
    if docker != "pass":
        flags.append(f"docker: {docker or 'unknown'} (no passing Docker replay recorded)")
    review = scores.get("review") or c5.get("review")
    if review != "PASS":
        flags.append(f"C5 review: {review or 'unknown'}")
    return flags


def import_ledger(settings, source: Path, *, problems: dict, runs_dir: Path | None = None,
                  worktree: str | None = None, log=print, python: str | None = None, awaiting: bool = False,
                  data_dir: Path | None = None) -> dict:
    """Import a per-worktree state/releases folder (fora.release ledgers) into the registry. `problems`: slug ->
    fora.types.Problem (for the key). The source is only read. Idempotent: a second import adds no record, no
    regression case and no eligibility change.

    Migration (the worktree's own ledger): every version becomes an immutable record; "current" becomes the incumbent
    when the key has none (otherwise eligible, and the clash is reported: it needs a comparison); superseded and
    kept-out versions become eligible; rolled-back versions and versions with unresolved blocking failures (the run's
    repairs) are suspended, and the inputs of those failures are restored as regression cases (restore_failures:
    original input and feasible solution from the run's kit, verified by the published checker with `python`;
    hashes suspended by an earlier migration are backfilled the same way).

    `awaiting` (ANOTHER worktree's ledger, issue 03): versions the key does not know become archived candidates
    awaiting qualification (never eligible, never incumbent through import), with their ledger evidence, reviews and
    provenance; editable source only when it reproduces the hash; versions already known are duplicates; a version
    whose problem has no data is excluded. Every version's disposition is written to the registry inventory."""
    source = Path(source)
    report = {"source": str(source), "registry": str(location(settings)), "mode": "awaiting" if awaiting else "migration",
              "problems": {}}
    label = worktree or str(source)
    root = Path(runs_dir).parent if runs_dir else source.parent.parent  # the source worktree (its runs/ made the bytes)
    for ledger_path in sorted(source.glob("*/ledger.json")):
        slug = ledger_path.parent.name
        problem = problems.get(slug)
        ledger = _read_json(ledger_path, {})
        if problem is None:
            why = f"problem data not found for {slug} (pass --data): no specification to key it by"
            report["problems"][slug] = {"skipped": why}
            for entry in ledger.get("versions") or []:
                _inventory_note(settings, {"source": f"{ledger_path}#{entry.get('version')}", "label": label,
                                           "problem": slug, "sha256": entry.get("sha256"), "disposition": "excluded",
                                           "reason": why})
            log(f"{slug}: skipped ({why})")
            continue
        key = key_of(problem, settings)
        rows = []
        for entry in ledger.get("versions") or []:
            version_dir = ledger_path.parent / entry["version"]
            where = f"{ledger_path}#{entry['version']}"
            try:
                data = (version_dir / "solve.py").read_bytes()
            except OSError:
                rows.append({"version": entry["version"], "skipped": "solve.py missing"})
                _inventory_note(settings, {"source": where, "label": label, "problem": slug,
                                           "sha256": entry.get("sha256"), "disposition": "excluded",
                                           "reason": "solve.py missing"})
                continue
            if sha256(data) != entry.get("sha256"):
                rows.append({"version": entry["version"], "skipped": "stored bytes do not match the ledger hash"})
                _inventory_note(settings, {"source": where, "label": label, "problem": slug,
                                           "sha256": entry.get("sha256"), "disposition": "excluded",
                                           "reason": "stored bytes do not match the ledger hash"})
                continue
            sha = entry["sha256"]
            evidence = {Path(name).name: version_dir / name for name in entry.get("evidence") or []}
            if (version_dir / "release.json").is_file():
                evidence["ledger-entry.json"] = version_dir / "release.json"
            reviews = [version_dir / name for name in entry.get("reviews") or [] if ".binding" not in name]
            parent, _, defects = _run_artifacts(runs_dir, entry.get("run"), entry.get("candidate"))
            if "release.json" not in evidence and runs_dir and entry.get("run"):
                # an older coordinator kept its C5 record in the run folder: the run's passing release of these bytes
                c5 = Path(runs_dir) / entry["run"] / "release" / "release.json"
                if _read_json(c5, {}).get("sha256") == sha:
                    evidence["release.json"] = c5
            failing = sorted({n for d in defects for n in (d.get("failing") or [])})
            bindings = [version_dir / name for name in entry.get("reviews") or [] if name.endswith(".binding.json")]
            authors = authorship_from_bindings(bindings, sha, entry.get("candidate"))
            if authors["status"] != "known" and runs_dir and entry.get("run"):
                authors = authorship_from_run(Path(runs_dir) / entry["run"])
            if awaiting:
                row = _import_awaiting_version(settings, key, problem, data, entry, where=where, label=label,
                                               evidence=evidence, reviews=reviews, runs_dir=runs_dir, defects=defects,
                                               failing=failing, python=python, worktree=worktree, authors=authors,
                                               root=root)
                rows.append(row)
                continue
            info = {k: entry.get(k) for k in ("origin", "candidate", "method", "parent", "run", "phase", "why",
                                              "head_to_head", "scores")} | {
                "imported_from": str(ledger_path), "ledger_version": entry["version"],
                "ledger_status": entry.get("status"), "worktree": worktree, "authorship": authors}
            save_record(settings, key, data, info=info, evidence=evidence, reviews=reviews, parent=parent,
                        defects=defects, worktree=root)
            _ensure_authorship(settings, key, sha, authors)
            status = entry.get("status")
            restored = None
            if failing:
                restored = restore_failures(settings, key, problem, sha, failing, runs_dir=runs_dir,
                                            run=entry.get("run"), python=python, actor="migration",
                                            why=f"migrated: unresolved blocking failures of {entry['version']} "
                                                f"({status}) in {entry.get('run')}",
                                            origin={"ledger": str(ledger_path), "version": entry["version"],
                                                    "ledger_status": status, "candidate": entry.get("candidate")})
            v = view(settings, key)
            outcome = status
            recorded = failures(settings, key, sha)
            if recorded and not (status == "rolled_back" or defects) and sha not in v["suspended"]:
                outcome = (f"not eligible: recorded failure(s) on regression case(s) {[f['name'] for f in recorded]}"
                           " (a rollback or comparison can never make these bytes eligible)")
            elif status == "rolled_back" or defects:
                why = ("migrated: rolled back in " + str(ledger_path) + ": " + str((entry.get("rolled_back") or {}).get("why"))
                       if status == "rolled_back" else f"migrated: unresolved blocking failures {defects}")
                if sha not in v["suspended"]:
                    suspend(settings, key, sha, why=why, actor="migration")
                outcome = "suspended"
            elif sha in v["suspended"]:
                outcome = "suspended (earlier)"
            elif status == "current" and v["incumbent"] is None:
                publish(settings, key, sha, expected=v["token"], why=f"migrated from {ledger_path} "
                        f"({entry['version']}, current)", actor="migration", claim="imported; no comparison")
                outcome = "incumbent"
            elif status == "current" and v["incumbent"] != sha:
                add_eligible(settings, key, sha, why=f"migrated from {ledger_path} ({entry['version']}, current)",
                             actor="migration")
                outcome = f"eligible; CLASH with incumbent {v['incumbent'][:12]}: needs a comparison"
            elif status == "current":
                outcome = "incumbent (already)"
            else:
                add_eligible(settings, key, sha, why=f"migrated from {ledger_path} ({entry['version']}, {status})",
                             actor="migration")
                outcome = "eligible"
            row = {"version": entry["version"], "sha256": sha, "status": status, "outcome": outcome,
                   "defects": len(defects), "parent": sorted(parent), "authors": authors["families"] or "unknown"}
            if restored is not None:
                row["regression"] = restored
            rows.append(row)
            _inventory_note(settings, {"source": where, "label": label, "problem": slug, "sha256": sha,
                                       "disposition": f"migrated ({outcome})", "key_id": key_id(key),
                                       "reason": f"the worktree's own ledger ({entry['version']}, {status})"})
        report["problems"][slug] = {"key_id": key_id(key), "versions": rows, "incumbent": view(settings, key)["incumbent"],
                                    "regression": view(settings, key)["regression"]}
        log(f"{slug}: " + "; ".join(f"{r['version']} -> {r.get('outcome') or r.get('skipped')}"
                                    + (f" (regression +{len(r['regression']['added'])}, missing "
                                       f"{len(r['regression']['missing'])}, invalid {len(r['regression']['invalid'])}, "
                                       f"unverified {len(r['regression']['unverified'])})" if r.get("regression") else "")
                                    for r in rows))
    return report


def _import_awaiting_version(settings, key: dict, problem, data: bytes, entry: dict, *, where: str, label: str,
                             evidence: dict, reviews: list, runs_dir: Path | None, defects: list, failing: list,
                             python: str | None, worktree: str | None, authors: dict, root: Path | None) -> dict:
    sha = entry["sha256"]
    parent = _editable(runs_dir, entry.get("run"), entry.get("candidate"), sha)
    flags = _flags(entry)
    if not parent:
        flags.append("no editable source reproducing these bytes (a replay control only)")
    prov = {"source": where, "label": label, "kind": "ledger", "worktree": worktree, "origin": entry.get("origin"),
            "candidate": entry.get("candidate"), "method": entry.get("method"), "run": entry.get("run"),
            "ledger_version": entry.get("version"), "ledger_status": entry.get("status"),
            "ledger_why": str(entry.get("why") or "")[:300], "flags": flags, "authorship": authors,
            "worktree_root": str(root) if root else None}
    result = import_candidate(settings, key, data, provenance=prov, evidence=evidence, reviews=reviews,
                              parent=parent or None)
    row = {"version": entry["version"], "sha256": sha, "status": entry.get("status"),
           "outcome": ("awaiting qualification" if result["disposition"] == "imported"
                       else f"duplicate ({result['status']})"), "editable": bool(parent), "flags": flags,
           "authors": authors["families"] or "unknown"}
    reason = None
    if entry.get("status") == "rolled_back" or defects:
        if failing:
            row["regression"] = restore_failures(settings, key, problem, sha, failing, runs_dir=runs_dir,
                                                 run=entry.get("run"), python=python, actor="inventory",
                                                 why=f"imported: unresolved blocking failures in {entry.get('run')}",
                                                 origin={"ledger": where})
        why = (f"imported: rolled back in {where}: {(entry.get('rolled_back') or {}).get('why')}"
               if entry.get("status") == "rolled_back" else f"imported: unresolved blocking failures {defects}")
        if sha not in view(settings, key)["suspended"]:
            suspend(settings, key, sha, why=why, actor="inventory")
        row["outcome"] += "; suspended"
        reason = why
    _inventory_note(settings, {"source": where, "label": label, "problem": key["problem"], "sha256": sha,
                               "disposition": ("imported (awaiting qualification)" if result["disposition"] == "imported"
                                               else f"duplicate of a recorded {result['status']} hash"),
                               "reason": reason or "; ".join(flags) or None, "key_id": key_id(key),
                               "authors": authors["families"] or "unknown"})
    return row


def _manifest(path: Path | None) -> dict[str, str]:
    """slug -> recorded hash (full or prefix) from an archive manifest: manifest.json ({"solvers": {slug:
    {"sha256"}}}) or a text manifest of lines "<hash> <slug>" / "<hash>  algorithms/<slug>/solve.py"."""
    if path is None or not Path(path).is_file():
        return {}
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        return {slug: str((row or {}).get("sha256") or "") for slug, row in (data.get("solvers") or {}).items()}
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            target = parts[1]
            slug = Path(target).parent.name if target.endswith("solve.py") else target
            out[slug] = parts[0]
    return out


def _manifest_sources(path: Path | None) -> dict[str, str]:
    """slug -> the source folder a manifest.json names for each solver ({"solvers": {slug: {"source"}}})."""
    data = _read_json(path, None) if path else None
    rows = (data or {}).get("solvers") if isinstance(data, dict) else None
    return {slug: str(row.get("source")) for slug, row in (rows or {}).items() if isinstance(row, dict) and row.get("source")}


def _archive_authorship(archive: Path, source: str | None) -> dict:
    """Authorship from an archive's own records: the call record (calls.jsonl) of the folder its manifest names as
    the solver's source, looked up beside the archive and up to three folders above it. Unknown otherwise."""
    if not source:
        return _authorship([], [])
    for base in [Path(archive), *list(Path(archive).parents)[:3]]:
        folder = base / source
        folder = folder.parent if folder.suffix else folder
        if (folder / "calls.jsonl").is_file():
            return authorship_from_calls(folder / "calls.jsonl")
    return _authorship([], [])


def _spec_check(problem, archive: Path, slug: str) -> str | None:
    """None when the archive carries no problem data or carries the same specification and checker; otherwise why
    its specification is incompatible with the current key."""
    folder = Path(archive) / "data" / "problems" / slug
    if not (folder / "problem.json").is_file():
        return None
    try:
        theirs = _problem(Path(archive) / "data", slug)
    except Exception as error:  # noqa: BLE001 - an unreadable archive copy is reported, never fatal
        return f"the archive's problem data is unreadable ({type(error).__name__})"
    if theirs is None:
        return None
    if spec_digest(theirs) != spec_digest(problem):
        return "the archive's specification (statement, schemas, direction or limits) differs from the current one"
    if checker_digest(theirs) != checker_digest(problem):
        return "the archive's published checker differs from the current one"
    return None


def import_package(settings, folder: Path, *, problems: dict, label: str, manifest: Path | None = None,
                   log=print) -> list[dict]:
    """An archived submission package (algorithms/<slug>/solve.py; its manifest beside it or given): every solver as
    a candidate awaiting qualification (import_candidate), checked against the manifest's hash and, when the archive
    carries its own problem data, against the current specification and checker. Every hash gets a disposition in
    the inventory: imported (awaiting), duplicate, or excluded with the reason. The archive is only read."""
    folder = Path(folder)
    manifest = Path(manifest) if manifest else next((p for p in (folder / "manifest.json", folder / "MANIFEST.txt")
                                                     if p.is_file()), None)
    listed = _manifest(manifest)
    sources = _manifest_sources(manifest)
    rows = []
    files = {p.parent.name: p for p in sorted((folder / "algorithms").glob("*/solve.py"))}
    for slug in sorted(set(files) | set(listed)):
        source = f"{folder}/algorithms/{slug}/solve.py"
        base = {"source": source, "label": label, "problem": slug, "manifest": str(manifest) if manifest else None}
        path = files.get(slug)
        if path is None:
            rows.append(_inventory_note(settings, base | {"sha256": listed[slug], "disposition": "excluded",
                                                          "reason": "listed in the manifest, but the archive holds no "
                                                                    "solver file for it"}))
            continue
        data = path.read_bytes()
        sha = sha256(data)
        base["sha256"] = sha
        if slug in listed and listed[slug] and not sha.startswith(listed[slug]):
            rows.append(_inventory_note(settings, base | {"disposition": "excluded", "reason": f"the bytes ({sha[:12]}) "
                                                          f"differ from the manifest's {listed[slug][:12]}"}))
            continue
        if manifest and slug not in listed:
            rows.append(_inventory_note(settings, base | {"disposition": "excluded",
                                                          "reason": "not listed in the archive's manifest"}))
            continue
        rows.append(_import_file(settings, problems.get(slug), slug, data, base=base, archive=folder,
                                 authors=_archive_authorship(folder, sources.get(slug))))
    log(f"{label}: " + "; ".join(f"{r['problem']} {str(r.get('sha256'))[:12]} -> {r['disposition']}" for r in rows))
    return rows


def _import_file(settings, problem, slug: str, data: bytes, *, base: dict, archive: Path | None = None,
                 exclude: str | None = None, authors: dict | None = None) -> dict:
    sha = sha256(data)
    authors = authors or _authorship([], [])
    base = dict(base) | {"sha256": sha, "authors": authors["families"] or "unknown"}
    if exclude:
        return _inventory_note(settings, base | {"disposition": "excluded", "reason": exclude})
    if problem is None:
        return _inventory_note(settings, base | {"disposition": "excluded",
                                                 "reason": f"no problem data for {slug}: no specification to key it by"})
    clash = _spec_check(problem, archive, slug) if archive else None
    if clash:
        return _inventory_note(settings, base | {"disposition": "excluded", "reason": f"incompatible: {clash}"})
    key = key_of(problem, settings)
    prov = {"source": base["source"], "label": base.get("label"), "kind": "archive", "origin": "archive",
            "manifest": base.get("manifest"), "authorship": authors,
            "flags": ["no editable source (archived bytes only): a replay control after qualification",
                      "no fora review or C5 record on file"]
            + ([] if authors["status"] == "known" else ["authorship unknown: a release review would HOLD"])}
    result = import_candidate(settings, key, data, provenance=prov)
    disposition = ("imported (awaiting qualification)" if result["disposition"] == "imported"
                   else f"duplicate of a recorded {result['status']} hash")
    base["authors"] = authorship(settings, key, sha).get("families") or base["authors"]
    return _inventory_note(settings, base | {"disposition": disposition, "key_id": key_id(key),
                                             "reason": None if result["disposition"] == "imported" else
                                             "the registry already holds these exact bytes"})


def import_file(settings, problem, slug: str, path: Path, *, label: str, exclude: str | None = None) -> dict:
    """One archived solver file: imported awaiting qualification (or a duplicate), or its exclusion recorded with
    `exclude` as the reason."""
    path = Path(path)
    return _import_file(settings, problem, slug, path.read_bytes(), base={"source": str(path), "label": label,
                                                                         "problem": slug}, exclude=exclude)


# --------------------------------------------------------------------------------------------- CLI


def _problem(data_dir: Path, slug: str):
    from fora import problem as problem_loader

    for folder in (Path(data_dir) / "problems" / slug, Path(data_dir) / slug):
        if (folder / "problem.json").is_file():
            return problem_loader.load(folder)
    return None


def _resolve(settings, key: dict, prefix: str) -> str:
    """A full recorded hash from a prefix (SystemExit when unknown or ambiguous)."""
    found = [s for s in records(settings, key) if s.startswith(prefix)]
    if len(found) != 1:
        raise SystemExit(f"{key['problem']}: {prefix!r} matches {len(found)} recorded hash(es); give a longer prefix")
    return found[0]


def replay_hash(settings, problem, sha: str, *, python: str, suspend_on_failure: bool = False, public: bool = False,
                workers: int = 2, log=print) -> dict:
    """Run recorded bytes natively on the key's regression suite (and the public cases with `public`) with the
    published checker; attach the result to the record; record every confirmed feasibility failure on a regression
    case against the hash (failed_by); with `suspend_on_failure` suspend it (a confirmed blocking failure). A missing
    regression file is reported, never skipped silently."""
    from fora import release

    key = key_of(problem, settings)
    suite = regression_suite(settings, key)
    cases = [*(problem.public if public else ()), *suite["cases"]]
    text = solver_bytes(settings, key, sha).decode()
    result = release.replay(settings, problem.slug, problem, python, text, cases, workers=workers)
    result |= {"missing": suite["missing"], "regression": suite["size"]}
    attach(settings, key, sha, "replay", result)
    failing = [c for c in suite["cases"] if c.name in result["failed"]]
    why = (f"native replay with the published checker: {', '.join(f'{c.name}: ' + next((r['status'] + ' ' + r['message'][:80] for r in result['rows'] if r['case'] == c.name), '') for c in failing)}")
    from fora import failures as failure_details  # issue 21: each failed case with its captured detail

    failing = failure_details.witnesses(result, failing)
    if failing:
        if suspend_on_failure:
            suspend(settings, key, sha, why=why[:600], witnesses=failing, actor="replay")
        else:
            add_regressions(settings, key, failing, failed_by=sha, why=why[:600], actor="replay")
    log(f"{problem.slug} {sha[:12]}: {len(cases)} case(s), failed {result['failed']}, unmeasured {result['unmeasured']}"
        + (f", MISSING {[m['name'] for m in suite['missing']]}" if suite["missing"] else ""))
    return result


def main(argv=None) -> None:
    from fora import config

    parser = argparse.ArgumentParser(prog="python -m fora.registry", description="The shared solver registry.")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("where")
    p_list = sub.add_parser("list")
    p_list.add_argument("slugs", nargs="*")
    p_show = sub.add_parser("show")
    p_show.add_argument("slug")
    p_show.add_argument("sha", nargs="?")
    p_hist = sub.add_parser("history")
    p_hist.add_argument("slug")
    p_reg = sub.add_parser("regressions")
    p_reg.add_argument("slug")
    p_cnt = sub.add_parser("counts", help="plan task 14: every problem key's regression and restored-case counts "
                                          "(read-only)")
    p_cnt.add_argument("slugs", nargs="*")
    p_cnt.add_argument("--json", action="store_true", help="print the rows as JSON")
    p_seal = sub.add_parser("seal-regressions", help="issue 07 migration: seal regression indexes written before the seal")
    p_seal.add_argument("slugs", nargs="*")
    p_seal.add_argument("--dry-run", action="store_true", help="report what would be sealed; write nothing")
    p_mark = sub.add_parser("mark-probes", help="label A6 probes that an earlier run stored without their origin, so an "
                                                "extreme case advises instead of blocking")
    p_mark.add_argument("slugs", nargs="+")
    p_mark.add_argument("--dry-run", action="store_true", help="list the rows; write nothing")
    p_req = sub.add_parser("requalify-loader", help="reviewer P0: recompose solvers that failed with an answer over the "
                                                    "size limit with the compact loader, as new candidates awaiting "
                                                    "qualification")
    p_req.add_argument("slugs", nargs="*")
    p_req.add_argument("--dry-run", action="store_true", help="list what would be recomposed and recorded; write nothing")
    p_imp = sub.add_parser("import-ledger")
    p_imp.add_argument("source", help="a state/releases folder (read only)")
    p_imp.add_argument("--runs", help="the runs/ folder of the same worktree (parent artifacts, repair defects, the "
                                      "failing cases' inputs and feasible solutions)")
    p_imp.add_argument("--worktree", help="a label for the source worktree")
    p_imp.add_argument("--awaiting", action="store_true",
                       help="another worktree's ledger: import its versions as candidates awaiting qualification")
    p_pkg = sub.add_parser("import-package")
    p_pkg.add_argument("folder", help="an archived package: algorithms/<slug>/solve.py (read only)")
    p_pkg.add_argument("--label", required=True, help="what the archive is (e.g. 'submission 2')")
    p_pkg.add_argument("--manifest", help="its manifest (default: manifest.json or MANIFEST.txt in the folder)")
    p_file = sub.add_parser("import-file")
    p_file.add_argument("slug")
    p_file.add_argument("file")
    p_file.add_argument("--label", required=True)
    p_file.add_argument("--exclude", help="record the file's exclusion with this reason instead of importing it")
    p_inv = sub.add_parser("inventory")
    p_inv.add_argument("--report", help="also write the rows to this JSON file")
    p_dis = sub.add_parser("dispositions")
    p_dis.add_argument("slugs", nargs="*")
    p_dis.add_argument("--evidence", action="extend", nargs="+", help="worktree roots to read run records and ledgers "
                                                                      "from (read only; default: this worktree)")
    p_dis.add_argument("--inventory", help="an inventory report file (JSON rows) besides the registry's inventory")
    p_dis.add_argument("--record", action="store_true", help="write <key>/dispositions.json and recovered authorship")
    p_dis.add_argument("--dry-run", action="store_true", help="print what --record would write and attach; write nothing")
    p_dis.add_argument("--report", help="also write the rows to this JSON file")
    p_rep = sub.add_parser("replay")
    p_rep.add_argument("slug")
    p_rep.add_argument("shas", nargs="+", help="recorded hashes (prefixes)")
    p_rep.add_argument("--suspend", action="store_true", help="suspend a hash with a confirmed feasibility failure")
    p_rep.add_argument("--public", action="store_true", help="replay the public cases too")
    p_sus = sub.add_parser("suspend")
    p_sus.add_argument("slug")
    p_sus.add_argument("sha")
    p_sus.add_argument("--why", required=True)
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir

    def current_problem(slug: str):
        problem = _problem(data_dir, slug)
        if problem is None:
            raise SystemExit(f"{slug}: no problem data under {data_dir} (pass --data)")
        return problem

    def current_key(slug: str) -> dict:
        return key_of(current_problem(slug), settings)

    def python_of() -> str | None:
        from fora.coordinator import algorithm_python

        return algorithm_python(settings.root)

    if args.command == "where":
        print(location(settings))
    elif args.command == "list":
        root = location(settings)
        slugs = list(args.slugs) or (sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else [])
        for slug in slugs:
            for key in keys(settings, slug):
                v = view(settings, key)
                designated = fallback(settings, key) if v["incumbent"] is None else None
                print(f"{slug} [{v['key_id']}] generation {v['generation']}: incumbent {(v['incumbent'] or '-')[:12]}; "
                      f"eligible {[s[:12] for s in v['eligible']]}; suspended {[s[:12] for s in v['suspended']]}; "
                      f"regression {v['regression']}; awaiting {[s[:12] for s in v['awaiting']]}; "
                      f"qualified {[s[:12] for s in v['qualified']]}"
                      + (f"; FALLBACK ({designated['tier']}) {designated['sha256'][:12]} with "
                         f"{len(designated['unresolved'])} unresolved failure(s)" if designated else ""))
    elif args.command == "show":
        key = current_key(args.slug)
        sha = args.sha or view(settings, key)["incumbent"]
        found = [s for s in (p.name for p in (home(settings, key) / "records").glob("*")) if sha and s.startswith(sha)]
        entry = record(settings, key, found[0]) if len(found) == 1 else None
        if entry is None:
            raise SystemExit(f"{args.slug}: no such record")
        print(json.dumps(entry | {"eligibility": view(settings, key), "failures": failures(settings, key, found[0]),
                                  "candidate": _candidates(home(settings, key)).get(found[0]),
                                  "provenance": provenance(settings, key, found[0])}, indent=2, default=str))
    elif args.command == "history":
        for row in history(settings, current_key(args.slug)):
            print(json.dumps(row, default=str))
    elif args.command == "counts":
        root = location(settings)
        slugs = list(args.slugs) or (sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
                                     if root.is_dir() else [])
        known = {}
        for slug in slugs:
            try:
                found = _problem(data_dir, slug)
            except Exception:  # noqa: BLE001 - unreadable problem data: its current key stays unknown
                found = None
            if found is not None:
                known[slug] = found
        rows = regression_counts(settings, slugs, problems=known)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(f"{row['problem']} [{row['key_id']}]" + (" (current)" if row["current"] else "")
                      + f": {row['count']} required (index {row['index']}: {row['restored']} restored, {row['added']} "
                      f"other addition(s)); evidence {row['evidence']}")
            print(f"total: {sum(r['count'] for r in rows)} required, {sum(r['restored'] for r in rows)} restored, "
                  f"over {len(rows)} key(s)")
    elif args.command == "regressions":
        key = current_key(args.slug)
        suite = regression_suite(settings, key)
        print(json.dumps({"rows": regression_rows(settings, key), "missing": suite["missing"],
                          "evidence": suite["evidence"]}, indent=2, default=str))
    elif args.command == "seal-regressions":
        print(json.dumps(seal_regressions(settings, args.slugs, dry_run=args.dry_run, actor="cli"), indent=2))
    elif args.command == "mark-probes":
        print(json.dumps({s: mark_probes(settings, current_key(s), dry_run=args.dry_run) for s in args.slugs}, indent=2))
    elif args.command == "requalify-loader":
        root = location(settings)
        slugs = list(args.slugs) or (sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else [])
        rows = []
        for slug in slugs:  # the CURRENT key of each problem: only it is compared (a recomposition keeps the key)
            problem = _problem(data_dir, slug)
            if problem is None:
                rows.append({"problem": slug, "outcome": "skipped", "why": f"no problem data under {data_dir}: its "
                                                                           "current key is unknown (pass --data)"})
                continue
            rows += requalify_loader(settings, key_of(problem, settings), dry_run=args.dry_run, actor="cli")
        print(json.dumps(rows, indent=2, default=str))
    elif args.command == "import-ledger":
        source = Path(args.source).resolve()
        slugs = sorted(p.parent.name for p in source.glob("*/ledger.json"))
        problems = {s: p for s in slugs if (p := _problem(data_dir, s)) is not None}
        result = import_ledger(settings, source, problems=problems, runs_dir=Path(args.runs).resolve() if args.runs else None,
                               worktree=args.worktree, python=python_of(), awaiting=args.awaiting)
        print(json.dumps(result, indent=2, default=str))
    elif args.command == "import-package":
        folder = Path(args.folder).resolve()
        slugs = sorted({p.parent.name for p in (folder / "algorithms").glob("*/solve.py")})
        problems = {s: p for s in slugs if (p := _problem(data_dir, s)) is not None}
        rows = import_package(settings, folder, problems=problems, label=args.label,
                              manifest=Path(args.manifest).resolve() if args.manifest else None)
        print(json.dumps(rows, indent=2, default=str))
    elif args.command == "import-file":
        problem = _problem(data_dir, args.slug)
        print(json.dumps(import_file(settings, problem, args.slug, Path(args.file).resolve(), label=args.label,
                                     exclude=args.exclude), indent=2, default=str))
    elif args.command == "inventory":
        rows = sorted(inventory(settings), key=lambda r: (str(r.get("problem")), str(r.get("sha256")), str(r.get("source"))))
        for r in rows:
            print(f"{r.get('problem')} {str(r.get('sha256'))[:12]} {r.get('disposition')} <- {r.get('label')}: "
                  f"{r.get('source')}" + (f" ({r['reason']})" if r.get("reason") else ""))
        if args.report:
            Path(args.report).write_text(json.dumps(rows, indent=2, default=str))
    elif args.command == "dispositions":
        from fora import dispositions

        dispositions.cli(settings, args, data_dir=data_dir)
    elif args.command == "replay":
        problem = current_problem(args.slug)
        key = key_of(problem, settings)
        python = python_of()
        if not python:
            raise SystemExit("no algorithm interpreter under .envs/ (build it first, see README)")
        results = [replay_hash(settings, problem, _resolve(settings, key, prefix), python=python,
                               suspend_on_failure=args.suspend, public=args.public,
                               workers=int(settings.run.get("workers", 2)))
                   for prefix in args.shas]
        print(json.dumps(results, indent=2, default=str))
    elif args.command == "suspend":
        key = current_key(args.slug)
        matches = [s for s in view(settings, key)["eligible"] if s.startswith(args.sha)] or [args.sha]
        if len(matches) != 1 or len(matches[0]) != 64:
            raise SystemExit(f"{args.slug}: give the full SHA-256 or an unambiguous prefix of an eligible hash")
        print(json.dumps(suspend(settings, key, matches[0], why=args.why, actor="cli"), indent=2))


if __name__ == "__main__":
    main()
