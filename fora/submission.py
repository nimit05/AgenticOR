"""Submission builder (amendment section 5). Builds a local package from ONE registry snapshot. It never
uploads: the upload stays a separate action the user authorizes.

    starter/.venv/bin/python -m fora.submission snapshot SLUG ... --out SNAP.json [--data DIR]
    starter/.venv/bin/python -m fora.submission build SLUG ... --out DIR [--snapshot SNAP.json] [--data DIR]
                                                     [--toml FRONTIEROR_TOML]
    starter/.venv/bin/python -m fora.submission verify DIR

build
  1. Reads one registry snapshot: the one given (refused when stale: any requested problem's eligibility or fallback
     designation changed since) or a fresh one.
  2. EVERY requested problem gets an entry (decision 3: no problem is ever missing from a package), by the guaranteed
     chain (fora.fallback):
       a. the eligible incumbent (status "incumbent"); evidence that is incomplete (no passing C5 record of these
          bytes, no passing Docker replay, no review record, recorded defects) is FLAGGED, no longer a refusal;
       b. no incumbent: the registry's fallback designation (status "fallback" or "last-resort"), with its unresolved
          failures;
       c. no designation: the best record of the key by the fallback criteria from recorded evidence alone
          (fora.fallback.rank_records; suspended hashes take part), flagged "chosen by the builder";
       d. no record under the current key: the best record under an earlier key of the problem (the specification,
          checker or environment changed), flagged.
     Every non-incumbent entry is flagged LOUDLY in the manifest ("status", "flags", "unresolved",
     "fallback_entries", "warning") and on the console. The only refusals: changed bytes (staged bytes differ from
     the recorded ones), a stale snapshot, tampered registry bytes (they do not hash to their record), and a problem
     with no solver bytes recorded under any key (it never produced code).
  3. Stages them in a fresh directory beside DIR, in the starter layout: algorithms/<slug>/solve.py and
     frontieror.toml. Every staged file's full SHA-256 is checked against the recorded bytes.
  4. Rechecks the registry (no change since the snapshot) and the staged bytes, then moves the directory to DIR.
  5. Writes the manifest DIR.manifest.json BESIDE the directory (outside the archive): problem, run, parent,
     version, solver hash, environment digest, review ids, gate results, status and flags; and registers the package,
     so that a later suspension of one of its hashes invalidates it (DIR.manifest.INVALIDATED.json).
  A refusal stops the whole build (exit 1); nothing is left at DIR.

verify
  Rechecks a staged package before hand-off: exactly the manifest's files with the manifest's hashes; an incumbent
  entry still the eligible incumbent of its key; a fallback entry still the choice (no eligible incumbent appeared,
  the designation unchanged); the package not invalidated.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from fora import fallback as fallbacks
from fora import registry

TOML = "frontieror.toml"


class Refused(RuntimeError):
    """The package cannot be built or handed off: the reasons are in the message."""


def manifest_path(out: Path) -> Path:
    out = Path(out)
    return out.with_name(out.name + ".manifest.json")


def _problems(settings, slugs: list[str], data_dir: Path) -> dict:
    found, missing = {}, []
    for slug in slugs:
        problem = registry._problem(data_dir, slug)
        if problem is None:
            missing.append(slug)
        else:
            found[slug] = problem
    if missing:
        raise Refused(f"no problem data under {data_dir} for {missing}")
    return found


def take_snapshot(settings, slugs: list[str], data_dir: Path) -> dict:
    problems = _problems(settings, slugs, data_dir)
    return registry.snapshot(settings, {s: registry.key_of(p, settings) for s, p in problems.items()})


def _json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def check_entry(settings, slug: str, key: dict, sha: str | None) -> tuple[dict, list[str]]:
    """(manifest row, reasons for refusal) of one problem's incumbent: refusals are missing or tampered bytes only;
    incomplete evidence is listed in the row's "flags"."""
    if not sha:
        return {}, [f"{slug}: no eligible incumbent"]
    row, refusals = _row(settings, slug, key, sha)
    if refusals:
        return row, refusals
    view = registry.view(settings, key)
    if view["incumbent"] != sha or sha not in view["eligible"]:
        return row, [f"{slug}: {sha[:12]} is not the eligible incumbent (now {(view['incumbent'] or '-')[:12]})"]
    row["status"] = "incumbent"
    return row, []


def _row(settings, slug: str, key: dict, sha: str) -> tuple[dict, list[str]]:
    """The manifest row of recorded bytes and (refusals, flags): a missing record or tampered bytes refuse; every
    gap in the evidence (C5, Docker, reviews, defects, suspension) is a flag."""
    entry = registry.record(settings, key, sha)
    if entry is None:
        return {}, [f"{slug}: no registry record of {sha[:12]}"]
    try:
        registry.solver_bytes(settings, key, sha)
    except (OSError, registry.Refused) as error:
        return {}, [f"{slug}: tampered or unreadable bytes: {error}"]
    flags = []
    folder = registry.record_dir(settings, key, sha)
    c5 = _json(folder / "evidence" / "release.json")
    docker = _json(folder / "evidence" / "docker.json")
    if not c5:
        flags.append(f"incomplete: no C5 record (evidence/release.json) for {sha[:12]}")
    else:
        if c5.get("sha256") != sha:
            flags.append(f"the C5 record is of other bytes ({str(c5.get('sha256'))[:12]}, not {sha[:12]})")
        if c5.get("review") != "PASS" or c5.get("passed") is False or c5.get("gate"):
            flags.append(f"incomplete: the C5 record of {sha[:12]} did not pass (review {c5.get('review')}, "
                         f"gate {c5.get('gate')})")
        if (c5.get("docker") or {}).get("status") != "pass":
            flags.append(f"incomplete: no passing Docker replay of {sha[:12]} in its C5 record "
                         f"(status {(c5.get('docker') or {}).get('status')})")
    if docker.get("status") != "pass":
        flags.append(f"incomplete: Docker evidence of {sha[:12]} is {docker.get('status') or 'missing'}")
    reviews = [n for n in entry.get("reviews") or [] if not n.endswith(".binding.json")]
    if not reviews:
        flags.append(f"incomplete: no review record kept with {sha[:12]}")
    if entry.get("defects"):
        flags.append(f"{sha[:12]} has unresolved defects: {entry['defects']}")
    view = registry.view(settings, key)
    if sha in view["suspended"]:
        flags.append(f"SUSPENDED (not eligible): {view['suspended'][sha].get('why')}")
    info = entry.get("info") or {}
    row = {"problem": slug, "sha256": sha, "key": key, "key_id": registry.key_id(key), "environment": key.get("env"),
           "run": info.get("run"), "candidate": info.get("candidate"), "parent": info.get("parent"),
           "origin": info.get("origin"), "method": info.get("method"),
           "version": info.get("ledger_version") or info.get("version"), "recorded": entry.get("time"),
           "reviews": reviews, "parent_artifacts": entry.get("parent") or [],
           "gates": {"c5_review": c5.get("review"), "c5_public": c5.get("public"), "regression": c5.get("regression"),
                     "final_stress": c5.get("final_stress"), "docker": (c5.get("docker") or {}).get("status"),
                     "docker_evidence": docker.get("status")},
           "flags": flags, "unresolved": []}
    return row, []


def choose(settings, slug: str, key: dict, snap_row: dict) -> tuple[dict, list[str]]:
    """The entry of one problem by the guaranteed chain (module docstring, step 2): (row, refusals)."""
    incumbent = (snap_row or {}).get("incumbent")
    if incumbent:
        return check_entry(settings, slug, key, incumbent)
    designated = registry.fallback(settings, key)
    if designated and designated["sha256"] == (snap_row or {}).get("fallback", designated["sha256"]):
        row, refusals = _row(settings, slug, key, designated["sha256"])
        if refusals:
            return row, refusals
        row |= {"status": designated["tier"], "unresolved": list(designated.get("unresolved") or []),
                "fallback": {k: designated.get(k) for k in ("tier", "why", "time", "actor", "serial", "rank")}}
        row["flags"] = [f"{designated['tier'].upper()}: no eligible incumbent; the registry's designated "
                        f"{designated['tier']} ({designated.get('why')})"] + row["flags"]
        return row, []
    skipped = []
    candidates = [(key, False)] + [(k, True) for k in registry.keys(settings, slug)
                                   if registry.key_id(k) != registry.key_id(key)]
    for other_key, other in candidates:
        for ranked in fallbacks.rank_records(settings, other_key):
            row, refusals = _row(settings, slug, other_key, ranked["sha256"])
            if refusals:
                skipped += refusals
                continue
            row |= {"status": ranked["tier"], "unresolved": list(ranked.get("unresolved") or []),
                    "fallback": {"tier": ranked["tier"], "why": "chosen by the submission builder from recorded "
                                 "evidence (no designation)", "rank": {k: ranked.get(k) for k in (
                                     "public_native", "public_docker", "public_failed", "blocking_count", "Q")}}}
            row["flags"] = [f"{ranked['tier'].upper()}: no eligible incumbent and no designation; chosen by the "
                            "builder from recorded evidence"] \
                + ([f"recorded under an EARLIER KEY {registry.key_id(other_key)} (the specification, checker or "
                    "environment changed since)"] if other else []) \
                + [f"skipped: {s}" for s in skipped] + row["flags"]
            return row, []
    return {}, [f"{slug}: no solver bytes are recorded for it under any key (it never produced code): run the "
                "coordinator for it"] + skipped


def _files(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): registry.sha256(p.read_bytes())
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def build(settings, slugs: list[str], out: Path, *, data_dir: Path, snapshot: dict | None = None,
          toml: Path | None = None, log=print) -> dict:
    """Stage the requested problems (see the module docstring). Returns the manifest; raises Refused."""
    out = Path(out).resolve()
    slugs = list(dict.fromkeys(slugs))
    if not slugs:
        raise Refused("name the problems to stage")
    if out.exists() and any(out.iterdir()) if out.is_dir() else out.exists():
        raise Refused(f"{out} exists: the package goes into a clean directory")
    problems = _problems(settings, slugs, data_dir)
    keys = {s: registry.key_of(p, settings) for s, p in problems.items()}
    snap = snapshot if snapshot is not None else registry.snapshot(settings, keys)
    reasons = []
    for slug in slugs:
        row = (snap.get("problems") or {}).get(slug)
        if row is None:
            reasons.append(f"{slug}: not in the snapshot")
        elif row.get("key_id") != registry.key_id(keys[slug]):
            reasons.append(f"{slug}: the snapshot is of another key (specification, checker or environment changed)")
    reasons += [f"stale snapshot: {s}" for s in registry.stale(settings, {"problems": {
        s: r for s, r in (snap.get("problems") or {}).items() if s in slugs}})]
    rows = []
    for slug in slugs:
        if any(r.startswith(f"{slug}:") for r in reasons):
            continue
        row, problems_ = choose(settings, slug, keys[slug], snap["problems"][slug] or {})
        reasons += problems_
        if row:
            rows.append(row)
    if reasons:
        raise Refused("refused: " + "; ".join(reasons))
    missing = [s for s in slugs if s not in {r["problem"] for r in rows}]
    if missing:  # never: every requested problem has an entry or a refusal
        raise Refused(f"refused: no entry for {missing}")
    toml = Path(toml) if toml else next((p for p in (Path(settings.root) / "starter" / TOML,
                                                     Path(__file__).resolve().parent.parent / "starter" / TOML)
                                         if p.is_file()), None)
    if toml is None or not toml.is_file():
        raise Refused("no frontieror.toml to stage (pass --toml)")
    stage = out.with_name(f".{out.name}.staging-{os.getpid()}")
    shutil.rmtree(stage, ignore_errors=True)
    try:
        for row in rows:
            data = registry.solver_bytes(settings, row["key"], row["sha256"])
            target = stage / "algorithms" / row["problem"] / "solve.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        shutil.copyfile(toml, stage / TOML)
        files = _files(stage)
        bad = [r["problem"] for r in rows if files.get(f"algorithms/{r['problem']}/solve.py") != r["sha256"]]
        if bad:
            raise Refused(f"refused: staged bytes differ from the reviewed, Docker-tested bytes for {bad}")
        late = registry.stale(settings, {"problems": {s: snap["problems"][s] for s in slugs}})
        if late:
            raise Refused("refused: the registry changed while staging: " + "; ".join(late))
        flagged = [r["problem"] for r in rows if r.get("status") != "incumbent"]
        manifest = {"package": str(out), "built": registry._now(), "registry": snap.get("registry"),
                    "snapshot": {"digest": snap.get("digest"), "time": snap.get("time"),
                                 "problems": {s: {k: snap["problems"][s].get(k) for k in ("key_id", "generation",
                                                                                          "incumbent", "fallback")}
                                              for s in slugs}},
                    "problems": [{k: v for k, v in r.items() if k != "key"} | {"key_of_entry": registry.key_id(r["key"])}
                                 for r in rows],
                    "fallback_entries": flagged,
                    "warning": (f"FALLBACK ENTRIES: {flagged} have no eligible incumbent; each carries the best "
                                "available solver with its unresolved failures (decision 3)") if flagged else None,
                    "files": files, "frontieror_toml": str(toml),
                    "upload": "not done: uploading is a separate action the user authorizes"}
        os.replace(stage, out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    path = manifest_path(out)
    path.write_text(json.dumps(manifest, indent=2, default=str))
    registry.register_package(settings, path, {r["problem"]: r["sha256"] for r in rows}, snap.get("digest"))
    for row in rows:
        if row.get("status") != "incumbent":
            log(f"!!! {row['problem']}: {str(row.get('status')).upper()} ENTRY {row['sha256'][:12]} (not an eligible "
                f"incumbent): " + "; ".join(row.get("flags") or [])[:600]
                + (f"; unresolved: {'; '.join(row.get('unresolved') or [])[:400]}" if row.get("unresolved") else ""))
        elif row.get("flags"):
            log(f"!   {row['problem']}: incumbent {row['sha256'][:12]} with incomplete evidence: "
                + "; ".join(row["flags"])[:400])
    log(f"staged {len(rows)} problem(s) in {out}"
        + (f" ({len(manifest['fallback_entries'])} FALLBACK entr{'y' if len(manifest['fallback_entries']) == 1 else 'ies'}: "
           f"{manifest['fallback_entries']})" if manifest["fallback_entries"] else "")
        + f"; manifest {path}. Nothing was uploaded.")
    return manifest


def verify(settings, out: Path) -> dict:
    """Recheck a staged package before hand-off. Returns {"ok", "problems"}."""
    out = Path(out).resolve()
    path = manifest_path(out)
    manifest = _json(path)
    if not manifest:
        return {"ok": False, "problems": [f"no manifest at {path}"]}
    problems = []
    marker = path.with_name(path.stem + ".INVALIDATED.json")
    if marker.is_file():
        problems.append(f"invalidated: {marker.read_text()[:300]}")
    staged = _files(out) if out.is_dir() else {}
    for name, digest in manifest.get("files", {}).items():
        if staged.get(name) != digest:
            problems.append(f"{name}: changed or missing (sha256 {str(staged.get(name))[:12]} vs {digest[:12]})")
    extra = sorted(set(staged) - set(manifest.get("files", {})))
    if extra:
        problems.append(f"unexpected files in the package: {extra}")
    for row in manifest.get("problems", []):
        key = {"problem": row["problem"], **{k: v for k, v in _key_of_row(settings, row).items()}}
        if not key.get("spec"):
            problems.append(f"{row['problem']}: its registry key {row['key_id']} is gone")
            continue
        view = registry.view(settings, key)
        if row.get("status", "incumbent") == "incumbent":
            if row["sha256"] in view["suspended"]:
                problems.append(f"{row['problem']}: {row['sha256'][:12]} is suspended: "
                                f"{view['suspended'][row['sha256']].get('why')}")
            elif view["incumbent"] != row["sha256"]:
                problems.append(f"{row['problem']}: stale: the eligible incumbent is now {(view['incumbent'] or '-')[:12]}")
            continue
        # a fallback entry stays right while nothing became eligible and the designation did not move
        current = _key_of_row(settings, {"problem": row["problem"], "key_id": (manifest.get("snapshot") or {}).get(
            "problems", {}).get(row["problem"], {}).get("key_id") or row["key_id"]})
        now = registry.view(settings, {"problem": row["problem"], **current}) if current else view
        if now["incumbent"]:
            problems.append(f"{row['problem']}: stale: an eligible incumbent exists now ({now['incumbent'][:12]}); rebuild")
        elif (row.get("fallback") or {}).get("serial") is not None and now["fallback"] != row["sha256"]:
            problems.append(f"{row['problem']}: stale: the fallback designation is now {(now['fallback'] or '-')[:12]}")
    for entry in registry.packages(settings):
        if entry.get("manifest") == str(path) and entry.get("valid") is False:
            problems.append(f"invalidated in the registry: {entry.get('invalidated')}")
    return {"ok": not problems, "problems": problems}


def _key_of_row(settings, row: dict) -> dict:
    for key in registry.keys(settings, row["problem"]):
        if registry.key_id(key) == (row.get("key_of_entry") or row.get("key_id")):
            return {k: key[k] for k in ("spec", "checker", "env")}
    return {}


def main(argv=None) -> None:
    from fora import config

    parser = argparse.ArgumentParser(prog="python -m fora.submission",
                                     description="Build a local submission package from the registry (never uploads).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_snap = sub.add_parser("snapshot")
    p_snap.add_argument("slugs", nargs="+")
    p_snap.add_argument("--out", required=True)
    p_snap.add_argument("--data")
    p_build = sub.add_parser("build")
    p_build.add_argument("slugs", nargs="+")
    p_build.add_argument("--out", required=True, help="a new directory for the package")
    p_build.add_argument("--snapshot", help="a snapshot file from `snapshot` (refused when stale)")
    p_build.add_argument("--data")
    p_build.add_argument("--toml", help="the frontieror.toml to stage (default: the starter's)")
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("out")
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if getattr(args, "data", None) else settings.data_dir
    try:
        if args.command == "snapshot":
            snap = take_snapshot(settings, args.slugs, data_dir)
            Path(args.out).write_text(json.dumps(snap, indent=2))
            print(f"snapshot {snap['digest'][:12]} of {len(snap['problems'])} problem(s) -> {args.out}")
        elif args.command == "build":
            snap = json.loads(Path(args.snapshot).read_text()) if args.snapshot else None
            build(settings, args.slugs, Path(args.out), data_dir=data_dir, snapshot=snap,
                  toml=Path(args.toml) if args.toml else None)
            print("Upload is a separate action you authorize; this tool never uploads.")
        elif args.command == "verify":
            result = verify(settings, Path(args.out))
            print(json.dumps(result, indent=2))
            if not result["ok"]:
                sys.exit(1)
    except Refused as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
