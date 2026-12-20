"""Versioned releases per problem and the submitted pointer (improvement items 5 and 20).

Only verified versions enter the ledger: a version passed C5 (or was imported with `adopt` from an earlier
run's passing release). The published version stays the default: a newer verified version replaces it only
after winning a head-to-head on the same evidence (fora.selection; run by the coordinator) and is rolled back
automatically when the post-release check of the exact submitted file fails.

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
    rollback SLUG [--to VERSION] [--why T]  back to the previous current version (or VERSION)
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


def current(settings, slug: str) -> dict | None:
    """The published version's ledger entry. A pointer written before the ledger existed (by an older build)
    is adopted first as a legacy version, so it too must be beaten head-to-head before it is replaced."""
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


def source(settings, slug: str, version: str) -> str:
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
            reviews: list | None = None, expected: str | None = None) -> dict:
    """Add a verified version and make it the current one: algorithms/<slug>/solve.py gets its exact bytes.
    `expected` is the current version the head-to-head was won against (None: there was none); a different
    current version raises Conflict, so a concurrent publish is never overwritten unseen."""
    with locked(settings, slug):
        ledger = load(settings, slug)
        if ledger["current"] != expected:
            raise Conflict(f"the published version is {ledger['current']}, not {expected}")
        entry = _add(settings, slug, ledger, text.encode(), status="current", info=info, evidence=evidence or {},
                     reviews=reviews or [], make_current=True)
        _save(settings, slug, ledger)
    return entry


def keep_out(settings, slug: str, text: str, *, info: dict, evidence: dict | None = None,
             reviews: list | None = None) -> dict:
    """Record a verified version that lost the head-to-head: in the ledger, never in algorithms/."""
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
             expected: str | None = None) -> dict:
    """Make an earlier verified version current again (the previous current one by default) and mark the
    current one rolled back. With `to` naming a verified version that was never current (kept out), it is put
    in front by hand and the current one is marked superseded. Raises NoTarget when there is no target.
    `expected`: roll back only from this version (another process may have moved on)."""
    with locked(settings, slug):
        ledger = load(settings, slug)
        if expected is not None and ledger["current"] != expected:
            raise Conflict(f"the published version is {ledger['current']}, not {expected}")
        target = to or _previous(ledger)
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
    it solves every public case with the published checker. Rows the host slept through make the check
    inconclusive, never failed. Recorded on the version's ledger entry."""
    from fora import engine  # local import: the CLI's list/show need no engine

    check = verify(settings, slug)
    result = {"time": _now(), "mode": mode, "version": check.get("version"), "bytes": check["ok"],
              "problems": list(check["problems"]), "ok": check["ok"], "inconclusive": False}
    if check["ok"] and mode == "public":
        text = pointer(settings, slug).read_bytes().decode()
        report = engine.evaluate(text, list(problem.public), slug=slug, python=python, checker=problem.checker,
                                 workers=workers)
        failed = [r for r in report.results if r.measured and not r.ok]
        result["public"] = {r.case: (r.objective if r.ok else r.status) for r in report.results}
        result["inconclusive"] = any(not r.measured for r in report.results) and not failed
        if failed:
            result["ok"] = False
            result["problems"] += [f"{r.case}: {r.status}: {r.message[:160]}" for r in failed]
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


def adopt(settings, slug: str, path: Path, *, why: str, run_dir: Path | None = None) -> dict:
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
    return entry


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
    args = parser.parse_args(argv)
    settings = config.load()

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
        try:
            entry = rollback(settings, args.slug, why=args.why, to=args.to, actor="cli")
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
                entry = rollback(settings, args.slug, why="post-release check failed: " + "; ".join(check["problems"])[:300],
                                 actor="verify")
                print(f"{args.slug}: rolled back to {entry['version']}")
        if not result["ok"] and not result.get("repaired"):
            raise SystemExit(1)
    elif args.command == "adopt":
        entry = adopt(settings, args.slug, Path(args.path), why=args.why,
                      run_dir=Path(args.run_dir) if args.run_dir else None)
        print(f"{args.slug}: adopted as {entry['version']} ({entry['status']})")


if __name__ == "__main__":
    main()
