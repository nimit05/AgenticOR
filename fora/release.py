"""Versioned releases per problem and the submitted pointer (improvement items 5 and 20; amendment section 5).

Only verified versions enter the ledger: a version passed C5 (or was imported with `adopt` from an earlier
run's passing release). The published version stays the default: a newer verified version replaces it only
after winning a head-to-head on the same evidence (fora.selection; run by the coordinator) and is rolled back
automatically when the post-release check of the exact submitted file fails.

The SHARED REGISTRY (fora.registry) is authoritative: when a call names the `problem`, every version is also
stored there as an immutable record keyed by problem, specification, checker, environment and SHA-256, and
eligibility (the incumbent, eligible and suspended hashes) is decided there, across worktrees. `current()` then
returns the registry's incumbent (None when it was suspended and nothing replaced it), `publish()` is atomic
against the registry token its comparison saw, and `rollback()` needs a passing recheck of the target against
the registry's current regression suite. This per-worktree ledger stays as the local history and the pointer
algorithms/<slug>/solve.py (a convenience copy: submissions are built from the registry, fora.submission).

Layout (kept outside algorithms/, which the Main track zips whole):
    state/releases/<slug>/ledger.json      every verified version (status, scores, head-to-head, evidence and
                                           review files, post-release checks), the lineage of current versions,
                                           and every publish / keep-out / rollback / repair event
    state/releases/<slug>/v<N>/solve.py    the exact composed source, byte-identical to what was verified
    state/releases/<slug>/v<N>/release.json, evidence/*, reviews/*
    algorithms/<slug>/solve.py             a regular-file copy of the current version (what gets submitted)

Statuses: current | superseded (replaced by a version that won a head-to-head) | kept_out (verified, lost the
head-to-head against the published version) | rolled_back (failed a post-release check, or rolled back by hand).

CLI (starter/.venv/bin/python -m fora.release ...):
    list [SLUG ...]                         versions per problem, the current one marked
    show SLUG [VERSION]                     one version's record (default: the current one)
    rollback SLUG [--to VERSION|SHA256] [--why T] [--data D]
                                            back to the previous current version (or VERSION); with the problem's
                                            data the registry rolls back too, after rechecking the target against
                                            the current regression suite (a suspended hash never returns)
    verify SLUG [--repair] [--run]          the pointer's bytes against the ledger; --repair rewrites it from the
                                            stored version (or rolls back); --run replays the public cases
    adopt SLUG SOLVE_PY [--run-dir D] [--why T]   import a verified release of an earlier run
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

LEDGER = "ledger.json"
STATUSES = ("current", "superseded", "kept_out", "rolled_back")


class NoTarget(RuntimeError):
    """No earlier verified version to roll back to."""


class Conflict(RuntimeError):
    """The published version changed between the head-to-head and the publish."""


def _registry():
    from fora import registry  # local import: the ledger alone needs no registry

    return registry


def _key(settings, problem) -> dict | None:
    return _registry().key_of(problem, settings) if problem is not None else None


def _now() -> float:
    return round(time.time(), 3)


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def folder(settings, slug: str) -> Path:
    """The problem's ledger folder. Inside a track (fora.tracks) the track's own (its C5 only freezes its
    finalist, beside its redirected algorithms_dir); the cross step publishes to the shared one."""
    track = getattr(settings, "track", None)
    if track:
        return Path(settings.runs_dir) / "_tracks" / track / "releases" / slug
    return Path(settings.state_dir) / "releases" / slug


def pointer(settings, slug: str) -> Path:
    return Path(settings.algorithms_dir) / slug / "solve.py"


@contextmanager
def locked(settings, slug: str):
    """One writer per problem at a time (coordinator processes of several runs, the CLI)."""
    path = folder(settings, slug) / ".lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _empty(slug: str) -> dict:
    return {"slug": slug, "current": None, "lineage": [], "versions": [], "events": []}


def load(settings, slug: str) -> dict:
    path = folder(settings, slug) / LEDGER
    try:
        ledger = json.loads(path.read_text())
    except (OSError, ValueError):
        ledger = _empty(slug)
    for key, value in _empty(slug).items():
        ledger.setdefault(key, value)
    return ledger


def _save(settings, slug: str, ledger: dict) -> None:
    _write(folder(settings, slug) / LEDGER, json.dumps(ledger, indent=2, default=str).encode())


def _entry(ledger: dict, version: str | None) -> dict | None:
    return next((v for v in ledger["versions"] if v["version"] == version), None) if version else None


def current(settings, slug: str, problem=None) -> dict | None:
    """The published version's ledger entry. A pointer written before the ledger existed (by an older build)
    is adopted first as a legacy version, so it too must be beaten head-to-head before it is replaced.

    With `problem`: the shared registry's incumbent (an eligible hash), as the local ledger entry of the same
    bytes or, when another worktree published it, a registry entry {"version": "r-<sha12>", "registry": True};
    None when the registry has no eligible incumbent (e.g. it was suspended). A registry that has never seen this
    key first imports the local current version (first-touch migration)."""
    local = _current_local(settings, slug)
    if problem is None:
        return local
    reg, key = _registry(), _key(settings, problem)
    view = reg.view(settings, key)
    if not view["known"] and local is not None:
        _to_registry(settings, slug, key, local, why="first touch: the local published version", publish_it=True)
        view = reg.view(settings, key)
    sha = view["incumbent"]
    if sha is None:
        return None
    ledger = load(settings, slug)
    entry = next((v for v in reversed(ledger["versions"]) if v["sha256"] == sha), None)
    if entry is not None:
        return dict(entry) | {"registry_token": view["token"]}
    info = (reg.record(settings, key, sha) or {}).get("info") or {}
    return {k: info.get(k) for k in ("origin", "candidate", "method", "parent", "run", "why")} | {
        "version": f"r-{sha[:12]}", "sha256": sha, "status": "current", "registry": True,
        "registry_token": view["token"]}


def _to_registry(settings, slug: str, key: dict, entry: dict, *, why: str, publish_it: bool) -> None:
    """Copy a local ledger version into the registry (record; incumbent when `publish_it` and none exists)."""
    reg = _registry()
    home = folder(settings, slug) / entry["version"]
    data = (home / "solve.py").read_bytes()
    if sha256(data) != entry["sha256"]:
        return
    evidence = {Path(name).name: home / name for name in entry.get("evidence") or []}
    reviews = [home / name for name in entry.get("reviews") or [] if ".binding" not in name]
    info = {k: entry.get(k) for k in ("origin", "candidate", "method", "parent", "run", "phase", "why", "head_to_head",
                                      "scores")} | {"ledger_version": entry["version"], "ledger": str(folder(settings, slug))}
    reg.save_record(settings, key, data, info=info, evidence=evidence, reviews=reviews)
    view = reg.view(settings, key)
    if entry["sha256"] in view["suspended"] or reg.failures(settings, key, entry["sha256"]):
        return  # a recorded failure keeps these bytes out of eligibility, whatever the local ledger says
    try:
        if publish_it and view["incumbent"] is None:
            reg.publish(settings, key, entry["sha256"], expected=view["token"], why=why, actor="ledger",
                        claim="imported; no comparison")
        else:
            reg.add_eligible(settings, key, entry["sha256"], why=why, actor="ledger")
    except reg.Refused:
        return  # e.g. bytes the registry holds as an archived candidate awaiting qualification


def _current_local(settings, slug: str) -> dict | None:
    ledger = load(settings, slug)
    if not ledger["versions"] and pointer(settings, slug).is_file():
        with locked(settings, slug):
            ledger = load(settings, slug)
            if not ledger["versions"] and pointer(settings, slug).is_file():
                data = pointer(settings, slug).read_bytes()
                _add(settings, slug, ledger, data, status="current", info={
                    "origin": "legacy", "why": "algorithms/<slug>/solve.py was present before the release ledger"},
                    evidence={}, reviews=[], make_current=True, write_pointer=False)
                _save(settings, slug, ledger)
    return _entry(ledger, ledger["current"])


def get(settings, slug: str, version: str | None = None) -> dict | None:
    ledger = load(settings, slug)
    return _entry(ledger, version or ledger["current"])


def source(settings, slug: str, version: str, problem=None, sha: str | None = None) -> str:
    """The stored text of a version; a registry entry ("r-<sha12>", with `problem` and its `sha`) is read from
    the registry (bytes checked against the hash)."""
    if version.startswith("r-") and problem is not None and sha:
        return _registry().solver_bytes(settings, _key(settings, problem), sha).decode()
    return (folder(settings, slug) / version / "solve.py").read_bytes().decode()


def _event(ledger: dict, action: str, **data) -> None:
    ledger["events"].append({"time": _now(), "action": action, **data})


def _add(settings, slug: str, ledger: dict, data: bytes, *, status: str, info: dict, evidence: dict,
         reviews: list, make_current: bool, write_pointer: bool = True) -> dict:
    n = 1 + max((int(v["version"][1:]) for v in ledger["versions"]), default=0)
    version = f"v{n}"
    home = folder(settings, slug) / version
    _write(home / "solve.py", data)
    stored = []
    for name, item in (evidence or {}).items():
        target = home / "evidence" / name
        if isinstance(item, Path):
            if item.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target)
                stored.append(f"evidence/{name}")
        else:
            _write(target, json.dumps(item, indent=2, default=str).encode())
            stored.append(f"evidence/{name}")
    copied = []
    for path in reviews or []:
        path = Path(path)
        for item in (path, path.with_name(path.stem + ".binding.json")):
            if item.is_file():
                target = home / "reviews" / item.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target)
                copied.append(f"reviews/{item.name}")
    entry = dict(info) | {"version": version, "sha256": sha256(data), "time": _now(), "status": status,
                          "evidence": stored, "reviews": copied}
    _write(home / "release.json", json.dumps(entry, indent=2, default=str).encode())
    ledger["versions"].append(entry)
    if make_current:
        previous = _entry(ledger, ledger["current"])
        if previous is not None and previous["status"] == "current":
            previous["status"] = "superseded"
            previous["superseded_by"] = version
        ledger["current"] = version
        ledger["lineage"].append(version)
        if write_pointer:
            _write(pointer(settings, slug), data)
        _event(ledger, "publish", version=version, replaces=previous["version"] if previous else None,
               why=info.get("why"))
    else:
        _event(ledger, "keep_out", version=version, kept=ledger["current"], why=info.get("why"))
    return entry


def publish(settings, slug: str, text: str, *, info: dict, evidence: dict | None = None,
            reviews: list | None = None, expected: str | None = None, problem=None, token: str | None = None,
            parent: dict | None = None, defects: list | None = None, claim: str | None = None) -> dict:
    """Add a verified version and make it the current one: algorithms/<slug>/solve.py gets its exact bytes.
    `expected` is the current version the head-to-head was won against (None: there was none); a different
    current version raises Conflict, so a concurrent publish is never overwritten unseen.

    With `problem`: the registry decides. The bytes are stored as an immutable record (with `parent` artifacts,
    reviews, evidence and `defects`) and published against `token`, the registry token the comparison saw
    (fora.registry.view()["token"]); any change since raises Conflict, a suspended hash is refused. The local
    ledger then records the version as current (its own `expected` is not checked: it is the local history)."""
    data = text.encode()
    with locked(settings, slug):
        ledger = load(settings, slug)
        if problem is None and ledger["current"] != expected:
            raise Conflict(f"the published version is {ledger['current']}, not {expected}")
        if problem is not None:
            reg, key = _registry(), _key(settings, problem)
            reg.save_record(settings, key, data, info=dict(info), evidence=dict(evidence or {}),
                            reviews=list(reviews or []), parent=parent, defects=defects)
            try:  # issue 17: this publication's own record, with ITS evidence (never an earlier one of the same bytes)
                reg.publish(settings, key, sha256(data), expected=token if token is not None else
                            reg.view(settings, key)["token"], why=str(info.get("why") or "published"), claim=claim,
                            publication={"info": dict(info), "evidence": dict(evidence or {}),
                                         "reviews": list(reviews or []), "parent": parent, "defects": defects})
            except reg.Conflict as error:
                raise Conflict(str(error)) from error
            except reg.Refused as error:
                raise Conflict(f"refused by the registry: {error}") from error
        entry = _add(settings, slug, ledger, data, status="current", info=info, evidence=evidence or {},
                     reviews=reviews or [], make_current=True)
        _save(settings, slug, ledger)
    return entry


def keep_out(settings, slug: str, text: str, *, info: dict, evidence: dict | None = None,
             reviews: list | None = None, problem=None, parent: dict | None = None) -> dict:
    """Record a verified version that lost the head-to-head: in the ledger, never in algorithms/. With `problem`
    also in the registry: an immutable record, eligible (a rollback target) unless suspended."""
    if problem is not None:
        reg, key = _registry(), _key(settings, problem)
        data = text.encode()
        reg.save_record(settings, key, data, info=dict(info), evidence=dict(evidence or {}), reviews=list(reviews or []),
                        parent=parent)
        if sha256(data) not in reg.view(settings, key)["suspended"]:
            try:
                reg.add_eligible(settings, key, sha256(data), why=str(info.get("why") or "kept out"))
            except reg.Refused:
                pass  # a recorded failure (or an archived candidate never qualified) stays out of eligibility
    with locked(settings, slug):
        ledger = load(settings, slug)
        entry = _add(settings, slug, ledger, text.encode(), status="kept_out", info=info, evidence=evidence or {},
                     reviews=reviews or [], make_current=False)
        _save(settings, slug, ledger)
    return entry


def _previous(ledger: dict) -> str | None:
    """The most recent earlier current version that was not rolled back."""
    for version in reversed(ledger["lineage"]):
        entry = _entry(ledger, version)
        if version != ledger["current"] and entry is not None and entry["status"] != "rolled_back":
            return version
    return None


def rollback(settings, slug: str, *, why: str, to: str | None = None, actor: str = "coordinator",
             expected: str | None = None, problem=None, recheck: dict | None = None,
             token: str | None = None) -> dict:
    """Make an earlier verified version current again (the previous current one by default) and mark the
    current one rolled back. With `to` naming a verified version that was never current (kept out), it is put
    in front by hand and the current one is marked superseded. Raises NoTarget when there is no target.
    `expected`: roll back only from this version (another process may have moved on).

    With `problem`: the registry decides first. `to` may name a local version or a full SHA-256 (a version only
    the registry holds is copied into the local ledger); the target must be eligible there (a suspended hash
    never returns) and `recheck` must show these exact bytes passing the registry's CURRENT regression suite
    (fora.registry.rollback); otherwise NoTarget. `token` is REQUIRED with `problem` (issue 08): the registry token
    read before the recheck replay (advanced only by the caller's own changes); it is never read here, after the
    replay, so a version published, an eligible solver or a regression case added meanwhile is never replaced or
    skipped (NoTarget; the newer decision stays). No token: Conflict."""
    if problem is not None and token is None:
        raise Conflict(f"{slug}: a registry rollback needs the registry token read before its recheck (issue 08)")
    with locked(settings, slug):
        ledger = load(settings, slug)
        if expected is not None and ledger["current"] != expected:
            raise Conflict(f"the published version is {ledger['current']}, not {expected}")
        target = to or _previous(ledger)
        if problem is not None:
            reg, key = _registry(), _key(settings, problem)
            local = _entry(ledger, target) or next((v for v in reversed(ledger["versions"]) if v["sha256"] == target), None)
            sha = local["sha256"] if local else (target if target and len(target) == 64 else None)
            if sha is None:
                raise NoTarget(f"{slug}: no eligible version to roll back to")
            try:
                reg.rollback(settings, key, sha, expected=token, recheck=recheck or {}, why=why, actor=actor)
            except (reg.Refused, reg.Conflict) as error:
                raise NoTarget(f"{slug}: {error}") from error
            if local is None:  # held only by the registry (published by another worktree): copy it here
                data = reg.solver_bytes(settings, key, sha)
                info = ((reg.record(settings, key, sha) or {}).get("info") or {}) | {"origin_registry": True}
                local = _add(settings, slug, ledger, data, status="superseded", info=info, evidence={}, reviews=[],
                             make_current=False)
                ledger["events"].pop()  # the keep_out event of the copy
            target = local["version"]
            if target == ledger["current"]:  # already the local current version: the registry moved back to it
                _write(pointer(settings, slug), (folder(settings, slug) / target / "solve.py").read_bytes())
                _event(ledger, "rollback", version=target, replaces=None, why=why, actor=actor)
                _save(settings, slug, ledger)
                return local
        entry = _entry(ledger, target)
        if entry is None or target == ledger["current"]:
            raise NoTarget(f"{slug}: no earlier verified version to roll back to"
                           + (f" ({target} unknown)" if to and entry is None else ""))
        data = (folder(settings, slug) / target / "solve.py").read_bytes()
        if sha256(data) != entry["sha256"]:
            raise NoTarget(f"{slug}: the stored bytes of {target} do not match its recorded hash")
        old = _entry(ledger, ledger["current"])
        back = target in ledger["lineage"]  # it was current before: a rollback; else a verified kept-out version
        if old is not None:              # is put in front by hand, and the old one is superseded, not condemned
            old["status"] = "rolled_back" if back else "superseded"
            old["rolled_back" if back else "superseded_by"] = (
                {"time": _now(), "why": why, "actor": actor, "to": target} if back else target)
        entry["status"] = "current"
        ledger["current"] = target
        ledger["lineage"].append(target)
        _write(pointer(settings, slug), data)
        _event(ledger, "rollback" if back else "promote", version=target, replaces=old["version"] if old else None,
               why=why, actor=actor)
        _save(settings, slug, ledger)
    return entry


def verify(settings, slug: str, *, repair: bool = False) -> dict:
    """The submitted file against the ledger: it exists and its bytes hash to the current version's recorded
    sha256, as do the stored bytes. With `repair`, a damaged pointer is rewritten from the stored version
    (or, if those bytes are damaged too, rolled back to the previous version)."""
    ledger = load(settings, slug)
    entry = _entry(ledger, ledger["current"])
    if entry is None:
        return {"ok": False, "problems": ["no current version in the ledger"], "repaired": None}
    problems = []
    target = pointer(settings, slug)
    stored = folder(settings, slug) / entry["version"] / "solve.py"
    stored_ok = stored.is_file() and sha256(stored.read_bytes()) == entry["sha256"]
    if not stored_ok:
        problems.append(f"the stored bytes of {entry['version']} do not match its recorded hash")
    if not target.is_file():
        problems.append(f"{target} is missing")
    elif sha256(target.read_bytes()) != entry["sha256"]:
        problems.append(f"{target} differs from {entry['version']} (sha256 {sha256(target.read_bytes())[:12]} "
                        f"vs {entry['sha256'][:12]})")
    repaired = None
    if problems and repair:
        why = "; ".join(problems)
        if stored_ok:
            with locked(settings, slug):
                _write(target, stored.read_bytes())
                ledger = load(settings, slug)
                _event(ledger, "repair", version=entry["version"], why=why)
                _save(settings, slug, ledger)
            repaired = f"rewrote {target} from {entry['version']}"
        else:
            repaired = f"rolled back to {rollback(settings, slug, why=why, actor='verify')['version']}"
    return {"ok": not problems, "version": entry["version"], "problems": problems, "repaired": repaired}


def post_check(settings, slug: str, problem, python: str, *, mode: str = "public", workers: int = 2) -> dict:
    """The post-release check of the submitted file itself: its bytes match the ledger, and (mode "public")
    it solves every public case with the published checker. Rows that are not measurements (the host slept through
    them, or the published checker could not judge the answer: fora.types.RunResult.measured) make the check
    inconclusive, never failed. Recorded on the version's ledger entry."""
    from fora import engine, recompute  # local import: the CLI's list/show need no engine

    check = verify(settings, slug)
    result = {"time": _now(), "mode": mode, "version": check.get("version"), "bytes": check["ok"],
              "problems": list(check["problems"]), "ok": check["ok"], "inconclusive": False}
    if check["ok"] and mode == "public":
        text = pointer(settings, slug).read_bytes().decode()
        report = engine.evaluate(text, list(problem.public), slug=slug, python=python,
                                 checker=recompute.latest(settings, problem, python), workers=workers)
        failed = [r for r in report.results if r.measured and not r.ok]
        result["public"] = {r.case: (r.objective if r.ok else r.status) for r in report.results}
        result["inconclusive"] = any(not r.measured for r in report.results) and not failed
        if failed:
            from fora import failures

            result["ok"] = False
            result["problems"] += [f"{r.case}: {r.status}: {r.message[:160]}" for r in failed]
            result["failed"] = [r.case for r in failed]  # issue 21: the exact failed cases and their details
            result["details"] = failures.capture(report, list(problem.public), names=result["failed"],
                                                 checker_version=(_key(settings, problem) or {}).get("checker"))
    if check.get("version"):
        with locked(settings, slug):
            ledger = load(settings, slug)
            entry = _entry(ledger, check["version"])
            if entry is not None:
                entry.setdefault("post_checks", []).append(result)
                _event(ledger, "post_check", version=check["version"], ok=result["ok"],
                       why="; ".join(result["problems"])[:500] or None)
                _save(settings, slug, ledger)
    return result


def adopt(settings, slug: str, path: Path, *, why: str, run_dir: Path | None = None, problem=None) -> dict:
    """Import a verified version from an earlier run (its release/solve.py; with `run_dir`, its
    release/release.json must record a passing C5 of these exact bytes). Current if the ledger has none,
    otherwise kept out (it must win a head-to-head to be published)."""
    data = Path(path).read_bytes()
    info = {"origin": "adopted", "source": str(path), "why": why}
    evidence, reviews = {}, []
    if run_dir is not None:
        record_path = Path(run_dir) / "release" / "release.json"
        record = json.loads(record_path.read_text())
        if not record.get("passed") or record.get("sha256") != sha256(data):
            raise ValueError(f"{record_path} does not record a passing release of these bytes")
        info |= {"candidate": record.get("candidate"), "origin": record.get("origin"), "method": record.get("method"),
                 "run": f"{slug}/{Path(run_dir).name}", "c5": {k: record.get(k) for k in (
                     "review", "public", "stress", "regression", "docker", "final_stress")}}
        evidence = {"release.json": record_path, "docker.json": Path(run_dir) / "release" / "docker.json"}
        if record.get("review_record"):
            reviews = [Path(run_dir) / record["review_record"]]
    with locked(settings, slug):
        ledger = load(settings, slug)
        first = ledger["current"] is None
        entry = _add(settings, slug, ledger, data, status="current" if first else "kept_out", info=info,
                     evidence=evidence, reviews=reviews, make_current=first)
        _save(settings, slug, ledger)
    if problem is not None:  # the registry: a record, eligible; the incumbent only when it has none
        _to_registry(settings, slug, _key(settings, problem), entry | {"version": entry["version"]},
                     why=why, publish_it=True)
    return entry


def recheck(settings, slug: str, problem, python: str, text: str, *, extra=(), workers: int = 2,
            keep: Path | None = None, required: tuple | None = None) -> dict:
    """A rollback target's (or a pinned incumbent's) recheck: the exact bytes on the public cases and the ONE required
    regression list (issue 07; fora.required): `required` = (cases, record) as built for the comparison or C5, run
    exactly as given; without it, built here from `extra` (cases known to be feasible) and the registry's CURRENT
    regression suite, deduplicated by canonical CONTENT (a case is never dropped because another input has its name).
    Any feasibility failure or missing measurement fails it ("ok" False); only a measured failure of the SOLVER is
    listed in "failed" (what a caller may suspend on): a row the host slept through, or whose answer the published
    checker could not judge (timed out, crashed, unavailable: CHECKER_ERROR), is "unmeasured". Required evidence that is
    unavailable (a corrupt, truncated, removed or unsealed registry index, a missing input or witness) HOLDS it before
    anything runs ("held").
    The result is what fora.registry.rollback requires; "inputs" lists the canonical input digests it executed.
    `keep`: where the outputs and logs are kept (the run folder); "details" holds the captured failure detail of every
    failed or unmeasured case (issue 21; fora.failures: termination, output path, SHA-256 and size, the checker's
    message).

    A given list is a FROZEN one (fora.required): it is refreshed against the registry with its ids kept
    (required.build(base=)), so its every case is rehashed against what it froze and a registry case added since is
    appended; the cases are rehashed again right before and right after the replay (required.verify: an input,
    witness, expectation, checker version or limit changed, a case gone, or a required case with no result HOLDS:
    "held", nothing suspended on it)."""
    from fora import engine, failures, feasibility, recompute, selection
    from fora import required as required_list
    from fora.types import Kit

    reg, key = _registry(), _key(settings, problem)
    reserved = {c.name for c in problem.public}
    if required is None:
        given = Kit(invariants=[], verifier="", tiny=[], stress=[], regression=list(extra))
        required = required_list.build(problem, settings, [("extra", given)], reserved=reserved)
    else:  # the frozen list, rehashed and refreshed (registry cases added since), ids kept
        required = required_list.build(problem, settings, [], reserved=reserved, base=required)
    suite, record = tuple(required[0]), required[1]
    out = {"sha256": sha256(text), "regression": len(reg.regression_rows(settings, key)), "public": len(problem.public),
           "regression_cases": required_list.registry_names(record),
           "required": {k: record.get(k) for k in ("count", "digest", "inputs_digest", "seal", "version")},
           "regression_digest": record["registry"]["digest"], "inputs": required_list.inputs(suite)}
    before = list(record.get("problems") or []) + required_list.verify(suite, record)
    if before:
        return out | {"ok": False, "held": before, "failed": [], "unmeasured": [], "cases": 0,
                      "time": _now(), "details": {}}
    cases = [*problem.public, *suite]
    report = engine.evaluate(text, cases, slug=slug, python=python,
                             checker=recompute.latest(settings, problem, python), workers=workers, keep=keep)
    after = required_list.verify(suite, record, ran=report)  # rehashed at execution: the executed set is the frozen one
    if after:
        return out | {"ok": False, "held": after, "failed": [], "unmeasured": [], "cases": len(cases),
                      "time": _now(), "details": {}}
    # what must be answered feasibly: the strict public cases, every registry witness and every known-feasible case
    from_registry = {e["id"] for e in record.get("cases") or []
                     if any(str(x).startswith(required_list.REGISTRY + ":") for x in e.get("sources") or [])}
    must = selection.required_feasible(cases, strict=True) | from_registry | \
        {c.name for c in suite if (c.expected or {}).get("feasible") is True}
    must -= {c.name for c in suite if feasibility.advisory(c)}  # a combined run's extreme cases: run, never a veto
    unmeasured = sorted(r.case for r in report.results if not r.measured)
    failed = sorted(set(selection.feasibility_failures([report], cases, known_feasible=must,
                                                       direction=problem.direction))
                    | {r.case for r in report.results if r.measured and not r.ok and r.case in must})
    return out | {"ok": not failed and not unmeasured, "cases": len(cases), "failed": failed, "unmeasured": unmeasured,
                  "time": _now(),
                  "details": failures.capture(report, cases, names=[*failed, *unmeasured],
                                              checker_version=(key or {}).get("checker"))}


def replay(settings, slug: str, problem, python: str, text: str, cases, *, workers: int = 2,
           keep: Path | None = None) -> dict:
    """Run exact bytes on `cases` natively with the published checker (the evidence behind a recorded failure, e.g.
    a registry regression suite). Feasibility failures are judged as recheck() judges them (public cases and cases
    with a checker-accepted feasible solution; fora.selection.feasibility_failures); a row the host slept through, or
    whose answer the published checker could not judge (CHECKER_ERROR), is unmeasured, never a failure. Returns
    {"sha256", "ok", "failed", "unmeasured", "rows", "cases", "time"}."""
    from fora import engine, failures, recompute, selection

    cases = list(cases)
    report = engine.evaluate(text, cases, slug=slug, python=python,
                             checker=recompute.latest(settings, problem, python), workers=workers, keep=keep)
    required = selection.required_feasible(cases, strict=True)
    unmeasured = sorted(r.case for r in report.results if not r.measured)
    failed = sorted(set(selection.feasibility_failures([report], cases, known_feasible=required,
                                                       direction=problem.direction))
                    | {r.case for r in report.results if r.measured and not r.ok and r.case in required})
    rows = [{"case": r.case, "kind": r.kind, "status": r.status, "objective": r.objective, "seconds": round(r.seconds, 2),
             "limit": r.limit, "message": str(r.message)[:300], "measured": r.measured, "exit_code": r.exit_code,
             "signal": r.signal, "peak_mb": r.peak_mb, "output_bytes": r.output_bytes,
             "output_sha256": r.output_sha256} for r in report.results]
    key = _key(settings, problem)
    return {"sha256": sha256(text), "ok": not failed and not unmeasured, "failed": failed, "unmeasured": unmeasured,
            "rows": rows, "cases": len(cases), "time": _now(),
            "details": failures.capture(report, cases, names=[*failed, *unmeasured],
                                        checker_version=(key or {}).get("checker"))}


def note_suspension(settings, slug: str, sha: str, why: str) -> None:
    """Mirror a registry suspension in the local ledger (an event and a flag on every entry of those bytes)."""
    with locked(settings, slug):
        ledger = load(settings, slug)
        hit = [v for v in ledger["versions"] if v["sha256"] == sha]
        for entry in hit:
            entry["suspended"] = {"time": _now(), "why": why}
        if hit:
            _event(ledger, "suspend", version=hit[-1]["version"], why=why)
            _save(settings, slug, ledger)


# --------------------------------------------------------------------------------------------- CLI


def _line(entry: dict, current: str | None) -> str:
    mark = "*" if entry["version"] == current else " "
    h2h = entry.get("head_to_head") or {}
    return (f"{mark} {entry['version']:<4} {entry['status']:<11} {entry.get('origin') or '-':<6} "
            f"{(entry.get('candidate') or '-'):<12} {entry['sha256'][:12]} "
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(entry['time']))} "
            f"{(entry.get('run') or '-')}  {(h2h.get('decision') or '')} {(entry.get('why') or '')[:70]}")


def main(argv=None) -> None:
    from fora import config

    parser = argparse.ArgumentParser(prog="python -m fora.release", description="Release ledger per problem.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("slugs", nargs="*")
    p_show = sub.add_parser("show")
    p_show.add_argument("slug")
    p_show.add_argument("version", nargs="?")
    p_back = sub.add_parser("rollback")
    p_back.add_argument("slug")
    p_back.add_argument("--to")
    p_back.add_argument("--why", default="manual rollback")
    p_back.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/): the registry rollback "
                                       "rechecks the target against the current regression suite")
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("slug")
    p_verify.add_argument("--repair", action="store_true")
    p_verify.add_argument("--run", action="store_true", help="also replay the public cases (post-release check)")
    p_verify.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    p_adopt = sub.add_parser("adopt")
    p_adopt.add_argument("slug")
    p_adopt.add_argument("path")
    p_adopt.add_argument("--run-dir")
    p_adopt.add_argument("--why", default="imported from an earlier run")
    p_adopt.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    args = parser.parse_args(argv)
    settings = config.load()

    def problem_of(slug: str):
        from fora.registry import _problem

        data_dir = Path(args.data).resolve() if getattr(args, "data", None) else settings.data_dir
        return _problem(data_dir, slug)

    def python_of() -> str | None:
        from fora.coordinator import algorithm_python

        return algorithm_python(settings.root)

    if args.command == "list":
        root = Path(settings.state_dir) / "releases"
        slugs = list(args.slugs)
        if not slugs and root.is_dir():
            slugs = sorted(p.name for p in root.iterdir() if (p / LEDGER).is_file())
        for slug in slugs:
            ledger = load(settings, slug)
            check = verify(settings, slug) if ledger["current"] else {"ok": False}
            print(f"{slug}: current {ledger['current'] or '-'}"
                  + ("" if check["ok"] or not ledger["current"] else f"  POINTER MISMATCH: {check['problems']}"))
            for entry in ledger["versions"]:
                print("  " + _line(entry, ledger["current"]))
    elif args.command == "show":
        entry = get(settings, args.slug, args.version)
        if entry is None:
            raise SystemExit(f"{args.slug}: no such version")
        print(json.dumps(entry, indent=2, default=str))
    elif args.command == "rollback":
        prob = problem_of(args.slug)
        try:
            if prob is None:  # no problem data: the local ledger only (the registry, hence submissions, unchanged)
                print(f"{args.slug}: no problem data: local ledger rollback only; the shared registry is unchanged")
                entry = rollback(settings, args.slug, why=args.why, to=args.to, actor="cli")
            else:
                ledger = load(settings, args.slug)
                target = args.to or _previous(ledger)
                local = _entry(ledger, target)
                if local is None and not (target and len(target) == 64):
                    raise NoTarget(f"{args.slug}: no earlier version to roll back to")
                text = source(settings, args.slug, local["version"]) if local else \
                    _registry().solver_bytes(settings, _key(settings, prob), target).decode()
                token = _registry().view(settings, _key(settings, prob))["token"]  # before the replay (issue 08)
                check = recheck(settings, args.slug, prob, python_of(), text,
                                workers=int(settings.run.get("workers", 2)))
                print(json.dumps({"recheck": check}, indent=2, default=str))
                entry = rollback(settings, args.slug, why=args.why, to=target, actor="cli", problem=prob, recheck=check,
                                 token=token)
        except (NoTarget, Conflict) as error:
            raise SystemExit(str(error))
        print(f"{args.slug}: current is now {entry['version']} ({entry['sha256'][:12]}) -> {pointer(settings, args.slug)}")
    elif args.command == "verify":
        result = verify(settings, args.slug, repair=args.repair)
        print(json.dumps(result, indent=2))
        if args.run and (result["ok"] or result.get("repaired")):
            from fora import problem as problem_loader
            from fora.coordinator import algorithm_python, problem_dir

            data_dir = Path(args.data).resolve() if args.data else settings.data_dir
            prob = problem_loader.load(problem_dir(data_dir, args.slug))
            check = post_check(settings, args.slug, prob, algorithm_python(settings.root),
                               workers=int(settings.run.get("workers", 2)))
            print(json.dumps(check, indent=2, default=str))
            if not check["ok"] and not check["inconclusive"]:
                why = "post-release check failed: " + "; ".join(check["problems"])[:300]
                failed = get(settings, args.slug)
                reg, key = _registry(), _key(settings, prob)
                reg.suspend(settings, key, failed["sha256"], why=why, actor="verify")
                note_suspension(settings, args.slug, failed["sha256"], why)
                target = _previous(load(settings, args.slug))
                try:
                    if target is None:
                        raise NoTarget(f"{args.slug}: no earlier version")
                    seen = reg.view(settings, key)  # after our own suspension, before the replay (issue 08)
                    if seen["incumbent"] is not None:
                        raise NoTarget(f"{args.slug}: {seen['incumbent'][:12]} was published meanwhile; it stays")
                    back = recheck(settings, args.slug, prob, python_of(), source(settings, args.slug, target),
                                   workers=int(settings.run.get("workers", 2)))
                    entry = rollback(settings, args.slug, why=why, to=target, actor="verify", problem=prob, recheck=back,
                                     token=seen["token"])
                    print(f"{args.slug}: rolled back to {entry['version']}")
                except NoTarget as error:
                    print(f"{args.slug}: suspended {failed['sha256'][:12]}; no eligible earlier version ({error}): run "
                          f"`python -m fora.coordinator {args.slug} --phase rescue --run-id <run>` (the guaranteed chain "
                          "designates the best available solver); a package build picks the best recorded one meanwhile")
        if not result["ok"] and not result.get("repaired"):
            raise SystemExit(1)
    elif args.command == "adopt":
        entry = adopt(settings, args.slug, Path(args.path), why=args.why,
                      run_dir=Path(args.run_dir) if args.run_dir else None, problem=problem_of(args.slug))
        print(f"{args.slug}: adopted as {entry['version']} ({entry['status']})")


if __name__ == "__main__":
    main()
