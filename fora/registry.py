"""The shared solver registry (amendment section 5): release history and submission eligibility, kept apart,
in one place shared by every worktree. Standard library only.

Location: the environment variable FORA_REGISTRY, else fora.toml [registry] path, else DEFAULT_PATH ("../registry");
a relative path is resolved against the worktree root. The default is therefore the folder `registry` BESIDE the
worktree: every worktree checked out as a sibling under the same parent folder (frontierOR/AgenticOR-five,
frontierOR/AgenticOR-five-mod-d, ...) shares <parent>/registry without any setting. FORA_REGISTRY (absolute, or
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
    <registry>/<slug>/<key id>/eligibility.json            MUTABLE, under the key's lock: generation, incumbent,
                                                           eligible hashes, suspended hashes (with reasons)
    <registry>/<slug>/<key id>/fallback.json               MUTABLE, under the key's lock: the FALLBACK designation
                                                           (decision 3): the best available solver when nothing is
                                                           eligible, with its tier and unresolved failures
    <registry>/<slug>/<key id>/history.jsonl               every publish / eligible / suspend / rollback event
    <registry>/<slug>/<key id>/regression/                 witnesses of confirmed failures (cases.json + files):
                                                           every rollback target is rechecked against them
    <registry>/packages.json                               staged submission packages (fora.submission) and
                                                           their validity

Eligibility is separate from release history: a record stays forever; a SUSPENDED hash never becomes eligible
again (a failed repair cannot restore it; the same bytes would fail the same witness). The FALLBACK tier only makes
sure something is always submitted (fora.fallback): with no eligible incumbent, one recorded hash (suspended or not)
is designated `fallback` (it passes every public case) or `last-resort` (it does not), with its unresolved failures
listed; it is never eligible, never ranked as an incumbent, and a publication or rollback supersedes it. Publication is atomic:
it names the eligibility token (generation and incumbent) its comparison saw and fails with Conflict when anything
changed meanwhile (a concurrent update requires a new comparison). A rollback names a recheck of the target
against the current regression suite.

CLI (starter/.venv/bin/python -m fora.registry ...):
    where                                         the registry folder
    list [SLUG ...]                               keys, incumbents, eligible and suspended hashes
    show SLUG [SHA]  [--data DIR]                 one record (default: the incumbent of the current key)
    history SLUG [--data DIR]                     the events of the current key
    import-ledger SRC [--runs DIR] [--data DIR] [--worktree NAME]
                                                  import a per-worktree state/releases folder (migration)
    suspend SLUG SHA --why TEXT [--data DIR]      suspend a hash by hand (confirmed failure found outside a run)
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import stat
import time
from contextlib import contextmanager
from pathlib import Path

ENV_VAR = "FORA_REGISTRY"
SHARED_DEFAULT = "../registry"  # <parent of the worktree>/registry: shared by sibling worktrees
DEFAULT_PATH = SHARED_DEFAULT  # the test suite sets this to "state/registry" (a registry per temporary root)
ELIGIBILITY = "eligibility.json"
FALLBACK = "fallback.json"
FALLBACK_TIERS = ("fallback", "last-resort")
HISTORY = "history.jsonl"
PACKAGES = "packages.json"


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
    resolved against the worktree root (settings.root) and normalised, so the default "../registry" is the folder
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
    reason}, "token", "regression": count}."""
    folder = home(settings, key)
    data = _eligibility(folder)
    designated = _read_json(folder / FALLBACK, {}) or {}
    return {"key_id": key_id(key), "generation": data["generation"], "incumbent": data["incumbent"],
            "eligible": sorted(data["eligible"]), "suspended": dict(data["suspended"]), "token": token(data),
            "regression": len(_read_json(folder / "regression" / "cases.json", [])),
            "known": (folder / ELIGIBILITY).is_file(),
            "fallback": designated.get("sha256") if designated.get("active", True) else None}


def eligible(settings, key: dict) -> list[tuple[str, dict]]:
    """Eligible hashes that are not the incumbent, most recently eligible first (rollback candidates)."""
    data = _eligibility(home(settings, key))
    rows = [(sha, info) for sha, info in data["eligible"].items()
            if sha != data["incumbent"] and sha not in data["suspended"]]
    return sorted(rows, key=lambda row: -float((row[1] or {}).get("since") or 0.0))


def _save_eligibility(folder: Path, data: dict, key: dict) -> None:
    data["generation"] = int(data.get("generation", 0)) + 1
    data["time"] = _now()
    if not (folder / "key.json").is_file():
        _write_json(folder / "key.json", key | {"key_id": key_id(key)})
    _write_json(folder / ELIGIBILITY, data)


def fallback(settings, key: dict) -> dict | None:
    """The key's active FALLBACK designation ({"sha256", "tier", "why", "unresolved", "rank", "time", "actor",
    "serial"}), or None."""
    data = _read_json(home(settings, key) / FALLBACK, None)
    return data if isinstance(data, dict) and data.get("active", True) and data.get("sha256") else None


def set_fallback(settings, key: dict, sha: str, *, tier: str, why: str, unresolved: list | None = None,
                 rank: dict | None = None, actor: str = "coordinator") -> dict:
    """Designate a recorded hash as the problem's fallback (decision 3: nothing is eligible, but something must
    always be submitted). Suspended hashes may be designated: suspension removes a hash from eligibility and
    ranking, the fallback tier only keeps a solver to submit. Refused when the hash has no record. Eligibility (and
    so the comparison token) is unchanged."""
    if tier not in FALLBACK_TIERS:
        raise ValueError(f"fallback tier must be one of {FALLBACK_TIERS}, got {tier!r}")
    folder = home(settings, key)
    with locked(settings, key):
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}: save_record first")
        previous = _read_json(folder / FALLBACK, {}) or {}
        data = {"sha256": sha, "tier": tier, "why": why, "unresolved": list(unresolved or []), "rank": rank or {},
                "time": _now(), "actor": actor, "active": True, "serial": int(previous.get("serial", 0)) + 1,
                "replaces": previous.get("sha256") if previous.get("active", True) else None}
        if not (folder / "key.json").is_file():
            _write_json(folder / "key.json", key | {"key_id": key_id(key)})
        _write_json(folder / FALLBACK, data)
        _history(folder, "fallback", sha=sha, tier=tier, why=why, unresolved=len(data["unresolved"]), actor=actor,
                 replaces=data["replaces"])
    attach(settings, key, sha, "fallback", {k: data[k] for k in ("tier", "why", "unresolved", "rank", "actor")})
    return data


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
                reviews: list | None = None, parent: dict | None = None, defects: list | None = None) -> dict:
    """Store the exact bytes and their evidence as an immutable record (no eligibility change). The same bytes
    recorded again keep the first record; the new information is attached as a new file."""
    sha = sha256(data)
    folder = record_dir(settings, key, sha)
    with locked(settings, key):
        existing = record(settings, key, sha)
        if existing is not None:
            solver_bytes(settings, key, sha)
            attach(settings, key, sha, "record", {"info": info, "evidence": sorted(evidence or {}),
                                                   "defects": defects or []}, _locked=True)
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
        entry = {"sha256": sha, "key": key, "key_id": key_id(key), "time": _now(), "worktree": str(settings.root),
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


def publish(settings, key: dict, sha: str, *, expected: str, why: str, actor: str = "coordinator",
            claim: str | None = None) -> dict:
    """Make a recorded hash the incumbent, atomically: `expected` is the token the comparison saw (view()
    ["token"]); any change since then raises Conflict. A suspended or unrecorded hash is Refused."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        if token(data) != expected:
            raise Conflict(f"{key['problem']}: the registry changed since the comparison (now {token(data)}, "
                           f"the comparison saw {expected}): a new comparison is required")
        if sha in data["suspended"]:
            raise Refused(f"{key['problem']}: {sha[:12]} is suspended: {data['suspended'][sha].get('why')}")
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}: save_record first")
        previous = data["incumbent"]
        data["eligible"][sha] = {"since": data["eligible"].get(sha, {}).get("since", _now()), "why": why}
        data["incumbent"] = sha
        _save_eligibility(folder, data, key)
        _history(folder, "publish", sha=sha, replaces=previous, why=why, actor=actor, claim=claim,
                 generation=data["generation"])
        _supersede_fallback(folder, f"{sha[:12]} published")
    return view(settings, key)


def add_eligible(settings, key: dict, sha: str, *, why: str, actor: str = "coordinator") -> dict:
    """A verified version that is not published (kept out): eligible as a rollback target."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        if sha in data["suspended"]:
            raise Refused(f"{key['problem']}: {sha[:12]} is suspended: {data['suspended'][sha].get('why')}")
        if record(settings, key, sha) is None:
            raise Refused(f"{key['problem']}: no record of {sha[:12]}")
        if sha not in data["eligible"]:
            data["eligible"][sha] = {"since": _now(), "why": why}
            _save_eligibility(folder, data, key)
            _history(folder, "eligible", sha=sha, why=why, actor=actor, generation=data["generation"])
    return view(settings, key)


def _add_regression(folder: Path, witnesses: list) -> list[str]:
    """Copy witness cases (fora.types.Case or dicts) into the key's regression suite (deduplicated by content)."""
    index_path = folder / "regression" / "cases.json"
    index = _read_json(index_path, [])
    seen = {row.get("content") for row in index}
    added = []
    for item in witnesses or []:
        row = item.to_dict() if hasattr(item, "to_dict") else dict(item)
        source = Path(str(row.get("path") or ""))
        if not source.is_file():
            continue
        content = sha256(source.read_bytes())
        if content in seen:
            continue
        name = f"reg-{content[:12]}"
        target = folder / "regression" / f"{name}.json"
        _write(target, source.read_bytes())
        expected = dict(row.get("expected") or {})
        witness = expected.get("witness")
        if witness and Path(str(witness)).is_file():
            copy = folder / "regression" / f"{name}.witness.json"
            _write(copy, Path(str(witness)).read_bytes())
            expected["witness"] = str(copy)
        index.append({"name": name, "path": str(target), "time_limit": int(row.get("time_limit") or 60),
                      "kind": "regression", "reference": None, "expected": expected or None,
                      "source": row.get("name"), "content": content})
        seen.add(content)
        added.append(name)
    if added:
        _write_json(index_path, index)
    return added


def regression_cases(settings, key: dict) -> list:
    """The key's regression suite as fora.types.Case objects (every rollback target must pass them)."""
    from fora.types import Case

    rows = _read_json(home(settings, key) / "regression" / "cases.json", [])
    return [Case(name=r["name"], path=r["path"], time_limit=int(r["time_limit"]), kind="regression",
                 expected=r.get("expected")) for r in rows if Path(r["path"]).is_file()]


def suspend(settings, key: dict, sha: str, *, why: str, witnesses: list | None = None,
            actor: str = "coordinator") -> dict:
    """A confirmed blocking failure of `sha`: it leaves the eligible set for good (an incumbent leaves its post:
    no incumbent until a new comparison or a rechecked rollback), its witnesses join the key's regression suite,
    and staged packages containing it are invalidated. Idempotent."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        added = _add_regression(folder, list(witnesses or []))
        fresh = sha not in data["suspended"]
        if fresh or added:
            if fresh:
                data["suspended"][sha] = {"time": _now(), "why": why, "actor": actor,
                                          "was_incumbent": data["incumbent"] == sha}
            data["eligible"].pop(sha, None)
            if data["incumbent"] == sha:
                data["incumbent"] = None
            _save_eligibility(folder, data, key)
            _history(folder, "suspend" if fresh else "regression", sha=sha, why=why, actor=actor, witnesses=added,
                     generation=data["generation"])
    if record(settings, key, sha) is not None and fresh:
        attach(settings, key, sha, "suspension", {"why": why, "actor": actor, "witnesses": added})
    invalidate_packages(settings, sha, why)
    return view(settings, key)


def rollback(settings, key: dict, sha: str, *, expected: str, recheck: dict, why: str,
             actor: str = "coordinator") -> dict:
    """Make an earlier eligible hash the incumbent again. `recheck` must show that the exact bytes passed the
    key's CURRENT regression suite and the public cases ({"ok": True, "regression": <suite size seen>, ...})."""
    folder = home(settings, key)
    with locked(settings, key):
        data = _eligibility(folder)
        if token(data) != expected:
            raise Conflict(f"{key['problem']}: the registry changed since the recheck (now {token(data)})")
        if sha in data["suspended"]:
            raise Refused(f"{key['problem']}: {sha[:12]} is suspended and cannot return: "
                          f"{data['suspended'][sha].get('why')}")
        if sha not in data["eligible"]:
            raise Refused(f"{key['problem']}: {sha[:12]} is not an eligible version")
        suite = len(_read_json(folder / "regression" / "cases.json", []))
        if not recheck or recheck.get("ok") is not True or recheck.get("sha256") != sha \
                or int(recheck.get("regression", -1)) != suite:
            raise Refused(f"{key['problem']}: a rollback to {sha[:12]} needs a passing recheck of these bytes against "
                          f"the current regression suite ({suite} case(s)); got {recheck}")
        previous = data["incumbent"]
        data["incumbent"] = sha
        _save_eligibility(folder, data, key)
        _supersede_fallback(folder, f"rolled back to {sha[:12]}")
        _history(folder, "rollback", sha=sha, replaces=previous, why=why, actor=actor,
                 recheck={k: recheck.get(k) for k in ("ok", "regression", "public", "cases")},
                 generation=data["generation"])
    attach(settings, key, sha, "rollback-recheck", recheck)
    return view(settings, key)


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


def snapshot(settings, problems: dict[str, dict]) -> dict:
    """The eligibility of the requested problems at one moment ({slug: key}); its digest changes whenever any of
    them changes (publication, suspension, rollback, new eligible version)."""
    rows = {}
    for slug, key in sorted(problems.items()):
        v = view(settings, key)
        rows[slug] = {"key": key, "key_id": v["key_id"], "generation": v["generation"], "incumbent": v["incumbent"],
                      "token": v["token"], "suspended": sorted(v["suspended"]), "fallback": v["fallback"]}
    return {"registry": str(location(settings)), "time": _now(), "problems": rows,
            "digest": _digest({s: [r["key_id"], r["generation"], r["incumbent"], r["fallback"]] for s, r in rows.items()})}


def stale(settings, snap: dict) -> list[str]:
    """Problems whose eligibility changed since `snap` was taken (empty: the snapshot is current)."""
    out = []
    for slug, row in (snap.get("problems") or {}).items():
        v = view(settings, row["key"])
        if v["generation"] != row["generation"] or v["incumbent"] != row["incumbent"] \
                or v["fallback"] != row.get("fallback", v["fallback"]):
            out.append(f"{slug}: generation {row['generation']} -> {v['generation']}, incumbent "
                       f"{(row['incumbent'] or '-')[:12]} -> {(v['incumbent'] or '-')[:12]}, fallback "
                       f"{(row.get('fallback') or '-')[:12]} -> {(v['fallback'] or '-')[:12]}")
    return out


def register_package(settings, manifest: Path, entries: dict[str, str], digest: str) -> None:
    with _flock(location(settings) / ".packages.lock"):
        path = location(settings) / PACKAGES
        rows = _read_json(path, [])
        rows.append({"manifest": str(manifest), "entries": entries, "snapshot": digest, "time": _now(), "valid": True})
        _write_json(path, rows)


def packages(settings) -> list[dict]:
    return _read_json(location(settings) / PACKAGES, [])


def invalidate_packages(settings, sha: str, why: str) -> list[str]:
    """Mark every staged package containing `sha` invalid (packages.json, and INVALIDATED.json beside its
    manifest). Returns the manifests touched."""
    path = location(settings) / PACKAGES
    if not path.is_file():
        return []
    touched = []
    with _flock(location(settings) / ".packages.lock"):
        rows = _read_json(path, [])
        for row in rows:
            if row.get("valid") and sha in (row.get("entries") or {}).values():
                row["valid"] = False
                row["invalidated"] = {"time": _now(), "sha256": sha, "why": why}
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


def import_ledger(settings, source: Path, *, problems: dict, runs_dir: Path | None = None,
                  worktree: str | None = None, log=print) -> dict:
    """Import a per-worktree state/releases folder (fora.release ledgers) into the registry. `problems`: slug ->
    fora.types.Problem (for the key). Every version becomes an immutable record; "current" becomes the incumbent
    when the key has none (otherwise eligible, and the clash is reported: it needs a comparison); superseded and
    kept-out versions become eligible; rolled-back versions and versions with unresolved blocking failures (the
    run's repairs) are suspended. Idempotent. The source is only read."""
    source = Path(source)
    report = {"source": str(source), "registry": str(location(settings)), "problems": {}}
    for ledger_path in sorted(source.glob("*/ledger.json")):
        slug = ledger_path.parent.name
        problem = problems.get(slug)
        if problem is None:
            report["problems"][slug] = {"skipped": "problem data not found (pass --data)"}
            continue
        key = key_of(problem, settings)
        ledger = _read_json(ledger_path, {})
        rows = []
        for entry in ledger.get("versions") or []:
            version_dir = ledger_path.parent / entry["version"]
            try:
                data = (version_dir / "solve.py").read_bytes()
            except OSError:
                rows.append({"version": entry["version"], "skipped": "solve.py missing"})
                continue
            if sha256(data) != entry.get("sha256"):
                rows.append({"version": entry["version"], "skipped": "stored bytes do not match the ledger hash"})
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
            info = {k: entry.get(k) for k in ("origin", "candidate", "method", "parent", "run", "phase", "why",
                                              "head_to_head", "scores")} | {
                "imported_from": str(ledger_path), "ledger_version": entry["version"],
                "ledger_status": entry.get("status"), "worktree": worktree}
            save_record(settings, key, data, info=info, evidence=evidence, reviews=reviews, parent=parent,
                        defects=defects)
            status = entry.get("status")
            v = view(settings, key)
            outcome = status
            if status == "rolled_back" or defects:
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
            rows.append({"version": entry["version"], "sha256": sha, "status": status, "outcome": outcome,
                         "defects": len(defects), "parent": sorted(parent)})
        report["problems"][slug] = {"key_id": key_id(key), "versions": rows, "incumbent": view(settings, key)["incumbent"]}
        log(f"{slug}: " + "; ".join(f"{r['version']} -> {r.get('outcome') or r.get('skipped')}" for r in rows))
    return report


# --------------------------------------------------------------------------------------------- CLI


def _problem(data_dir: Path, slug: str):
    from fora import problem as problem_loader

    for folder in (Path(data_dir) / "problems" / slug, Path(data_dir) / slug):
        if (folder / "problem.json").is_file():
            return problem_loader.load(folder)
    return None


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
    p_imp = sub.add_parser("import-ledger")
    p_imp.add_argument("source", help="a state/releases folder (read only)")
    p_imp.add_argument("--runs", help="the runs/ folder of the same worktree (parent artifacts, repair defects)")
    p_imp.add_argument("--worktree", help="a label for the source worktree")
    p_sus = sub.add_parser("suspend")
    p_sus.add_argument("slug")
    p_sus.add_argument("sha")
    p_sus.add_argument("--why", required=True)
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir

    def current_key(slug: str) -> dict:
        problem = _problem(data_dir, slug)
        if problem is None:
            raise SystemExit(f"{slug}: no problem data under {data_dir} (pass --data)")
        return key_of(problem, settings)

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
                      f"regression {v['regression']}"
                      + (f"; FALLBACK ({designated['tier']}) {designated['sha256'][:12]} with "
                         f"{len(designated['unresolved'])} unresolved failure(s)" if designated else ""))
    elif args.command == "show":
        key = current_key(args.slug)
        sha = args.sha or view(settings, key)["incumbent"]
        found = [s for s in (p.name for p in (home(settings, key) / "records").glob("*")) if sha and s.startswith(sha)]
        entry = record(settings, key, found[0]) if len(found) == 1 else None
        if entry is None:
            raise SystemExit(f"{args.slug}: no such record")
        print(json.dumps(entry | {"eligibility": view(settings, key)}, indent=2, default=str))
    elif args.command == "history":
        for row in history(settings, current_key(args.slug)):
            print(json.dumps(row, default=str))
    elif args.command == "import-ledger":
        source = Path(args.source).resolve()
        slugs = sorted(p.parent.name for p in source.glob("*/ledger.json"))
        problems = {s: p for s in slugs if (p := _problem(data_dir, s)) is not None}
        result = import_ledger(settings, source, problems=problems, runs_dir=Path(args.runs).resolve() if args.runs else None,
                               worktree=args.worktree)
        print(json.dumps(result, indent=2, default=str))
    elif args.command == "suspend":
        key = current_key(args.slug)
        matches = [s for s in view(settings, key)["eligible"] if s.startswith(args.sha)] or [args.sha]
        if len(matches) != 1 or len(matches[0]) != 64:
            raise SystemExit(f"{args.slug}: give the full SHA-256 or an unambiguous prefix of an eligible hash")
        print(json.dumps(suspend(settings, key, matches[0], why=args.why, actor="cli"), indent=2))


if __name__ == "__main__":
    main()
