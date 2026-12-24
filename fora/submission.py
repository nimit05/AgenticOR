"""Submission builder (amendment section 5). Builds a local package from ONE registry snapshot. It never
uploads: the upload stays a separate action the user authorizes.

    starter/.venv/bin/python -m fora.submission snapshot SLUG ... --out SNAP.json [--data DIR]
    starter/.venv/bin/python -m fora.submission build SLUG ... --out DIR [--snapshot SNAP.json] [--data DIR]
                                                     [--toml FRONTIEROR_TOML]
    starter/.venv/bin/python -m fora.submission verify DIR [--data DIR]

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
     "fallback_entries", "warning") and on the console. An entry whose authorization (the publication of an
     incumbent, the active designation of a fallback) carries a quality_regression note (fora.paired finalize 5b: it
     replaced a suspended incumbent that scores better on ordinary validation) is never refused either: its row
     carries "quality_regression", the manifest "quality_regressions" lists it and a "!!!" line is printed. The only refusals: changed bytes (staged bytes differ from
     the recorded ones), a stale snapshot, tampered registry bytes (they do not hash to their record), a problem
     with no solver bytes recorded under any key (it never produced code), and required regression evidence that is
     neither verified against its seal nor genuinely empty (registry.package_regression_digest "held": a removed,
     truncated, corrupt or unsealed index, a lost seal; a snapshot taken before that binding is refused too).
  3. Stages them in a fresh directory beside DIR, in the starter layout: algorithms/<slug>/solve.py and
     frontieror.toml. Every staged file's full SHA-256 is checked against the recorded bytes.
  4. Rechecks the registry (no change since the snapshot) and the staged bytes; REGISTERS THE PACKAGE PENDING
     (issue 24: from now on an invalidation marks it), checks the snapshot again, moves the directory to DIR, writes
     the manifest DIR.manifest.json BESIDE it (outside the archive: problem, run, parent, version, solver hash,
     environment digest, review ids, gate results, status, flags, the package id, the data folder) and completes the
     registration under the packages lock only if nothing moved (registry.package_ready). A regression or any other
     registry change before that point refuses the build; a later one invalidates the package or fails verify.
  5. Each row names the publication that authorized its bytes and its evidence (issue 17: "publication", "gates",
     "provenance" release fields) beside their original generation ("generation", the "provenance" generating
     fields), and the evidence covering the problem's current required regression cases ("coverage"; missing coverage
     is flagged). Task 6: "authorization" is the latest successful applicable authorization of the bytes
     (registry.authorization: an incumbent's publication or rechecked rollback, a fallback's designation) with the
     packaging revision; verify fails a row whose authorization is no longer the latest.
  A refusal stops the whole build (exit 1); nothing is left at DIR.

verify
  Rechecks a staged package before hand-off (issues 22 and 24; see verify()): exactly the manifest's files with the
  manifest's hashes; exactly one row and one algorithms/<slug>/solve.py per requested problem, matching the snapshot
  and the registered entries in both directions; fallback_entries exactly the flagged non-incumbent rows; the
  registration completed and valid with this manifest; each problem's key, generation, incumbent, fallback
  designation (task 6: its digest over the whole designation, so the same hash redesignated with another warning is
  stale) and required regression digest unchanged since the snapshot, on evidence that is still verified or empty. A
  stale package is invalidated: rebuild.
  Malformed data fails with its reason, never an exception. The archive's size, the solvers' imports and, with
  --complete, a solver for every problem of the data folder are checked too (archive_problems).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

from fora import fallback as fallbacks
from fora import problem as problem_loader
from fora import changes, registry, safety, selection

TOML = "frontieror.toml"
MAX_ARCHIVE_BYTES = 4 * 1024 * 1024  # the starter toolkit's limit (frontieror.constants.MAX_ARCHIVE_BYTES)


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


def quality_regression(note) -> str | None:
    """The quality-regression note an authorization carries (fora.paired finalize 5b: a solver adopted in place of a
    suspended incumbent that scores better on ordinary validation; marker selection.QUALITY_REGRESSION), from the
    "why" of the publication that authorized an incumbent or of the active fallback designation; None without one.
    Never a refusal: the suspended solver fails a blocking case, so the replacement stays, flagged LOUDLY."""
    text = str(note or "")
    if selection.QUALITY_REGRESSION not in text:
        return None
    start = text.find("QUALITY REGRESSION")
    return text[max(0, start):][:600]


def authorization_of(settings, key: dict, sha: str, status: str, designated: dict | None = None) -> dict | None:
    """Task 6: the manifest's summary of the LATEST SUCCESSFUL APPLICABLE authorization of a row's bytes
    (registry.authorization): an incumbent's latest publication or rechecked rollback, a designated fallback's
    designation of the current serial. None for a fallback the builder chose (nothing authorized it)."""
    if status == "incumbent":
        found = registry.authorization(settings, key, sha, kinds=registry.APPLICABLE["incumbent"])
    elif designated:
        found = registry.authorization(settings, key, sha, kinds=registry.APPLICABLE["fallback"],
                                       serial=designated.get("serial")) or {
            "id": None, "kind": "designation", "legacy": True, "sha256": sha,
            "designation": {"serial": designated.get("serial"), "digest": designated.get("digest")}}
    else:
        return None
    if not found:
        return None
    return {k: found.get(k) for k in ("id", "kind", "time", "generation", "token_before", "publication", "actor",
                                      "generating", "authors", "parent", "candidate", "comparison", "protocol",
                                      "native", "docker", "c5a", "review_status", "recheck", "designation", "legacy")
            if k in found}


def check_entry(settings, slug: str, key: dict, sha: str | None) -> tuple[dict, list[str]]:
    """(manifest row, reasons for refusal) of one problem's incumbent: refusals are missing or tampered bytes, and
    accepted changes that no longer support its approval (a combined release); incomplete evidence is listed in the
    row's "flags"."""
    if not sha:
        return {}, [f"{slug}: no eligible incumbent"]
    row, refusals = _row(settings, slug, key, sha)
    if refusals:
        return row, refusals
    view = registry.view(settings, key)
    if view["incumbent"] != sha or sha not in view["eligible"]:
        return row, [f"{slug}: {sha[:12]} is not the eligible incumbent (now {(view['incumbent'] or '-')[:12]})"]
    broken = changes.unverified(settings, key, sha)
    if broken:
        return row, [f"{slug}: {broken}: its release approval does not stand; suspend it (fora.registry "
                     "suspend), and the fallback chain fills the entry, flagged"]
    row["status"] = "incumbent"
    row["quality_regression"] = quality_regression((row.get("publication") or {}).get("why"))
    row["authorization"] = authorization_of(settings, key, sha, "incumbent")
    if row["authorization"] is None:
        row["flags"].append(f"incomplete: no recorded authorization of {sha[:12]} (published before authorizations "
                            "and publication records were kept)")
    return row, []


def provenance_of(settings, key: dict, sha: str) -> tuple[dict, list[str]]:
    """(lineage, flags) of recorded bytes, from their registry record ALONE (never the current branch, worktree or
    commit): the generating commit and run, the run mode, the comparison-protocol digest and the qualification
    status the coordinator recorded at release (fora.coordinator._Run.provenance), and the review identities of
    every review binding kept with the bytes (checkpoint, decision, the models that wrote and reviewed them,
    independence). A record made before provenance was recorded is flagged, not guessed.

    Issue 17: the GENERATION fields (commit, dirty flag, code digest, run, phase) come from the bytes' original,
    immutable record; the RELEASE fields (release commit and run, run mode, protocol, qualification, review
    identities) from the publication that authorized these bytes (registry.publication, named in "publication"),
    else from the original record (published before publication records were kept)."""
    entry = registry.record(settings, key, sha) or {}
    info = entry.get("info") or {}
    pub = registry.publication(settings, key, sha)
    original = dict(info.get("provenance") or {})
    released = dict(((pub or {}).get("info") or {}).get("provenance") or {}) or original
    made = original or released  # an import has none of its own: the release names what is known of its origin
    prov = made | released
    if pub and pub.get("reviews"):
        entry = {"reviews": pub["reviews"]}
        folder = registry.record_dir(settings, key, sha) / registry.PUBLICATIONS / pub["id"] / "reviews"
    else:
        folder = registry.record_dir(settings, key, sha) / "reviews"
    reviews = []
    for name in sorted(entry.get("reviews") or []):
        if not str(name).endswith(".binding.json"):
            continue
        binding = _json(folder / name)
        reviews.append({"record": str(name)[: -len(".binding.json")] + ".json", "checkpoint": binding.get("checkpoint"),
                        "decision": binding.get("decision"), "artifact_sha256": binding.get("artifact_sha256"),
                        "author_models_used": binding.get("author_models_used"),
                        "reviewer_models_used": binding.get("reviewer_models_used"),
                        "independent": binding.get("independent"), "same_family": binding.get("same_family")})
    qual = released.get("qualification") if isinstance(released.get("qualification"), dict) else None
    out = {"generating_commit": made.get("generating_commit"), "generating_dirty": made.get("generating_dirty"),
           "generating_code_digest": made.get("generating_code_digest"),
           "generating_phase": made.get("generating_phase"), "protocol_source": released.get("protocol_source"),
           "generating_run": made.get("generating_run") or info.get("run"), "run_mode": released.get("run_mode"),
           "protocol_digest": released.get("protocol_digest"), "release_commit": released.get("release_commit"),
           "release_run": released.get("release_run"), "historical": bool(released.get("historical")),
           "original_run_mode": released.get("original_run_mode"),
           "qualification": {k: qual.get(k) for k in ("qualified", "source", "counts", "scores")} if qual else None,
           "reviews": reviews, "publication": (pub or {}).get("id")}
    if "review_status" in prov:  # issue 23: only "independent" is an independently verified release
        out["review_status"] = registry.kept_status(settings, key, sha, prov["review_status"])
    if out.get("review_status") == registry.CROSS_REVIEWED:  # its changes, verified again (fora.changes)
        out["changes"] = changes.recorded(settings, key, sha).summary()
    flags = []
    if not prov:
        flags.append(f"provenance unknown for {sha[:12]}: its record carries no generating commit, run mode, protocol "
                     "digest or qualification (recorded before provenance was kept); lineage is its run field only")
    else:
        missing = [k for k in ("generating_commit", "run_mode", "protocol_digest") if not out[k]]
        if missing:
            flags.append(f"provenance incomplete for {sha[:12]}: no {', '.join(missing)} recorded")
        if out["generating_dirty"]:
            flags.append(f"{sha[:12]} was generated from a worktree with uncommitted changes to tracked files")
        if qual is None:
            flags.append(f"qualification status of {sha[:12]} not recorded")
        elif qual.get("qualified") is False:
            flags.append(f"{sha[:12]} is NOT qualified: {str(qual.get('why') or qual.get('source'))[:200]}")
        broken = changes.unverified(settings, key, sha)
        if broken:
            flags.append(broken)
        if out.get("review_status") != "independent":  # issue 23: never presented as independently verified
            flags.append(f"{sha[:12]} is NOT independently verified: its release approval is "
                         f"{out.get('review_status') or 'of unrecorded independence (released before issue 23)'}")
    return out, flags


def evidence_held(required: dict) -> str | None:
    """Why a key's required regression evidence (registry.package_regression_digest) cannot carry a package: it is
    "held" (anything but verified against its seal or genuinely empty); None when it can."""
    if required.get("state") != "held":
        return None
    return (f"held ({required.get('evidence')}): " + "; ".join(required.get("problems") or [])[:400]
            + "; a package needs verified or genuinely empty regression evidence")


def coverage_of(settings, required_key: dict, key: dict, sha: str, c5: dict) -> dict:
    """Issue 24: the evidence that links recorded bytes to the CURRENT required regression cases of the problem
    (registry.package_regression_digest of `required_key`): the passing C5 record of the authorizing publication
    (its required list, by canonical input) and every passing recheck of these exact bytes kept with the record
    (rollback and qualification rechecks, by case name). {"required", "digest", "covered_by", "missing"}."""
    required = registry.package_regression_digest(settings, required_key)
    passed = c5.get("sha256") == sha and c5.get("review") == "PASS" and c5.get("passed") is not False \
        and not c5.get("gate")
    contents = {str(c.get("content")) for c in ((c5.get("required_regressions") or {}).get("cases") or [])
                if isinstance(c, dict)} if passed else set()
    rechecks = {}
    for path in sorted((registry.record_dir(settings, key, sha) / "attachments").glob("*.json")):
        data = _json(path)
        if data.get("ok") is True and data.get("sha256") == sha and isinstance(data.get("regression_cases"), list):
            rechecks[f"recheck {path.name}"] = {str(n) for n in data["regression_cases"]}
    covered_by, missing = [], []
    for case in required["cases"]:
        source = ("the C5 record of the authorizing release" if case["canonical"] in contents else
                  next((name for name, names in rechecks.items() if case["name"] in names), None))
        if source is None:
            missing.append(case["name"])
        elif source not in covered_by:
            covered_by.append(source)
    return {"required": required["count"], "digest": required["digest"], "covered_by": covered_by,
            "missing": missing}


def _row(settings, slug: str, key: dict, sha: str, *, required_key: dict | None = None) -> tuple[dict, list[str]]:
    """The manifest row of recorded bytes and (refusals, flags): a missing record or tampered bytes refuse; every
    gap in the evidence (C5, Docker, reviews, defects, suspension, coverage of the current required regression
    cases of `required_key`, default `key`) is a flag. Issue 17: the release, Docker and review evidence is that of
    the publication that authorized these bytes (registry.publication; "publication"), never of an earlier or a later
    failed attempt; "generation" keeps the original record's run, origin and authorship."""
    entry = registry.record(settings, key, sha)
    if entry is None:
        return {}, [f"{slug}: no registry record of {sha[:12]}"]
    try:
        registry.solver_bytes(settings, key, sha)
    except (OSError, registry.Refused) as error:
        return {}, [f"{slug}: tampered or unreadable bytes: {error}"]
    flags = []
    folder = registry.record_dir(settings, key, sha)
    pub = registry.publication(settings, key, sha)
    released = folder / registry.PUBLICATIONS / pub["id"] if pub and "release.json" in (pub.get("evidence") or []) \
        else folder  # published before publication records were kept, or without evidence: the record's own
    c5 = _json(released / "evidence" / "release.json")
    docker = _json(released / "evidence" / "docker.json")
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
    reviews = [n for n in (pub or {}).get("reviews") or entry.get("reviews") or [] if not n.endswith(".binding.json")]
    if not reviews:
        flags.append(f"incomplete: no review record kept with {sha[:12]}")
    if entry.get("defects"):
        flags.append(f"{sha[:12]} has unresolved defects: {entry['defects']}")
    view = registry.view(settings, key)
    if sha in view["suspended"]:
        flags.append(f"SUSPENDED (not eligible): {view['suspended'][sha].get('why')}")
    info = entry.get("info") or {}
    lineage, lineage_flags = provenance_of(settings, key, sha)
    flags += lineage_flags
    coverage = coverage_of(settings, required_key or key, key, sha, c5)
    if coverage["required"] is None:
        flags.append(f"incomplete: the required regression index of {slug} is unreadable: coverage of {sha[:12]} unknown")
    elif coverage["missing"]:
        flags.append(f"incomplete: the release evidence of {sha[:12]} does not cover {len(coverage['missing'])} of "
                     f"{coverage['required']} current required regression case(s): {coverage['missing'][:8]}")
    later = [p for p in registry.publications(settings, key, sha)
             if pub and float(p.get("time") or 0.0) > float(pub.get("time") or 0.0)]
    publication = {k: pub.get(k) for k in ("id", "time", "kind", "why", "claim", "actor", "restored_by")} | {
        "run": (pub.get("info") or {}).get("run"), "candidate": (pub.get("info") or {}).get("candidate"),
        "later_attempts": [p["id"] for p in later]} if pub else None
    generation = {"recorded": entry.get("time"), "worktree": entry.get("worktree"),
                  **{k: info.get(k) for k in ("run", "candidate", "origin", "method", "source", "label")},
                  "commit": lineage["generating_commit"], "generating_phase": lineage["generating_phase"],
                  "authorship": registry.authorship(settings, key, sha)}
    row = {"problem": slug, "sha256": sha, "key": key, "key_id": registry.key_id(key), "environment": key.get("env"),
           "run": info.get("run"), "candidate": info.get("candidate"), "parent": info.get("parent"),
           "origin": info.get("origin"), "method": info.get("method"),
           "version": info.get("ledger_version") or info.get("version"), "recorded": entry.get("time"),
           "reviews": reviews, "parent_artifacts": entry.get("parent") or [],
           "gates": {"c5_review": c5.get("review"), "c5_approval": (c5.get("approval") or {}).get("decision"),
                     "c5_public": c5.get("public"), "regression": c5.get("regression"),
                     "required_regressions": (c5.get("required_regressions") or {}).get("digest"),
                     "final_stress": c5.get("final_stress"), "docker": (c5.get("docker") or {}).get("status"),
                     "docker_evidence": docker.get("status")},
           "provenance": lineage, "generation": generation, "publication": publication, "coverage": coverage,
           "recorded_failures": sorted(str(f.get("name")) for f in registry.failures(settings, key, sha)),
           "flags": flags, "unresolved": []}
    return row, []


def choose(settings, slug: str, key: dict, snap_row: dict) -> tuple[dict, list[str]]:
    """The entry of one problem by the guaranteed chain (module docstring, step 2): (row, refusals)."""
    incumbent = (snap_row or {}).get("incumbent")
    if incumbent:
        return check_entry(settings, slug, key, incumbent)
    designated = registry.fallback(settings, key)
    if designated and designated["sha256"] == (snap_row or {}).get("fallback", designated["sha256"]):
        if (snap_row or {}).get("fallback_digest", designated["digest"]) != designated["digest"]:
            return {}, [f"{slug}: the fallback designation of {designated['sha256'][:12]} changed since the snapshot "
                        "(the same hash, another content): take a fresh snapshot"]
        row, refusals = _row(settings, slug, key, designated["sha256"])
        if refusals:
            return row, refusals
        # task 6: the designation is bound by its digest over its WHOLE content (tier, evidence, unresolved cases,
        # warnings and any field it gains), kept in the row as it was designated
        row |= {"status": designated["tier"], "unresolved": list(designated.get("unresolved") or []),
                "fallback": {k: designated.get(k) for k in ("tier", "why", "time", "actor", "serial", "rank", "digest")},
                "designation": {k: v for k, v in designated.items() if k != "digest"},
                "quality_regression": quality_regression(designated.get("why")),
                "authorization": authorization_of(settings, key, designated["sha256"], designated["tier"], designated)}
        row["flags"] = [f"{designated['tier'].upper()}: no eligible incumbent; the registry's designated "
                        f"{designated['tier']} ({designated.get('why')})"] + row["flags"]
        return row, []
    skipped = []
    candidates = [(key, False)] + [(k, True) for k in registry.keys(settings, slug)
                                   if registry.key_id(k) != registry.key_id(key)]
    for other_key, other in candidates:
        for ranked in fallbacks.rank_records(settings, other_key):
            row, refusals = _row(settings, slug, other_key, ranked["sha256"], required_key=key)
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


def _builder_changes(settings, row: dict, snap: dict) -> list[str]:
    """Saving a new candidate or attaching evidence need not advance the eligibility generation.
    Recheck the builder's own choice, including its reported coverage gaps, before hand-off."""
    if row.get("status") not in registry.FALLBACK_TIERS or (row.get("fallback") or {}).get("serial") is not None:
        return []
    slug = row["problem"]
    current, refused = choose(settings, slug, snap["key"], snap)
    if refused:
        return [f"{slug}: stale: the builder cannot reproduce its fallback choice: " + "; ".join(refused)]
    if any(current.get(k) != row.get(k) for k in ("key_id", "sha256", "status", "fallback", "unresolved")):
        return [f"{slug}: stale: the builder's fallback choice or its evidence changed "
                f"({row['sha256'][:12]} -> {current['sha256'][:12]}): rebuild"]
    return []


def packaging_revision(settings) -> dict:
    """The commit of the code that builds the package (a commit hash and a dirty flag; never a branch name). It says
    nothing about the solvers inside: each one's lineage is its own row's "provenance"."""
    from fora.coordinator import code_revision

    return code_revision(settings.root) | {"tool": "fora.submission build"}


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
        elif row.get("regression_digest") is None:  # issue 24: verification rechecks the required evidence by it
            reasons.append(f"{slug}: the snapshot records no required regression digest (taken before issue 24): "
                           "take a fresh snapshot")
        elif row.get("regression_state") is None:  # its digest is of the form before the issue-07 seal binding
            reasons.append(f"{slug}: the snapshot predates the binding of packages to the regression seal (no "
                           "regression state): take a fresh snapshot")
        elif "fallback_digest" not in row and (row.get("fallback") or registry.view(settings, keys[slug])["fallback"]):
            reasons.append(f"{slug}: the snapshot predates the binding of fallback designations (no designation "
                           "digest): take a fresh snapshot")
        else:
            held = evidence_held(registry.package_regression_digest(settings, keys[slug]))
            if held:
                reasons.append(f"{slug}: the required regression evidence is {held}")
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
    packaging = packaging_revision(settings)
    for row in rows:  # task 6: each authorization names the packaging revision that carried it
        if isinstance(row.get("authorization"), dict):
            row["authorization"]["packaging"] = packaging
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
        counts = tiers(rows)
        manifest = {"package": str(out), "built": registry._now(), "registry": snap.get("registry"),
                    # the code that PACKAGED, kept apart from each solver's generating commit (row "provenance")
                    "packaging": packaging,
                    "data": str(Path(data_dir).resolve()),  # where verify recomputes each problem's key (issue 24)
                    "snapshot": {"digest": snap.get("digest"), "time": snap.get("time"),
                                 "problems": {s: {k: snap["problems"][s].get(k) for k in (
                                     "key", "key_id", "generation", "incumbent", "fallback", "fallback_digest",
                                     "fallback_serial", "regression", "regression_digest", "regression_state",
                                     "regression_evidence")} for s in slugs}},
                    "problems": [{k: v for k, v in r.items() if k != "key"} | {"key_of_entry": registry.key_id(r["key"])}
                                 for r in rows],
                    "fallback_entries": flagged,
                    # task 6: eligible, fallback and last-resort entries counted apart (and how many the builder chose)
                    "counts": counts,
                    "warning": (f"FALLBACK ENTRIES: {flagged} have no eligible incumbent; each carries the best "
                                "available solver with its unresolved failures (decision 3)") if flagged else None,
                    # fora.paired 5b: entries adopted in place of a suspended incumbent that scored better on ordinary
                    # validation (flagged in their row's "quality_regression"; never refused)
                    "quality_regressions": [r["problem"] for r in rows if r.get("quality_regression")],
                    "files": files, "frontieror_toml": str(toml),
                    "upload": "not done: uploading is a separate action the user authorizes"}
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    # Issue 24: register the package PENDING first, so that an invalidation from here on marks it; then check the
    # snapshot again and complete the registration (package_ready, under the packages lock) only if nothing moved.
    path = manifest_path(out)
    marker = path.with_name(path.stem + ".INVALIDATED.json")

    def moved() -> list[str]:
        stale = registry.stale(settings, {"problems": {s: snap["problems"][s] for s in slugs}})
        if not stale:
            for row in rows:
                stale.extend(_builder_changes(settings, row, snap["problems"][row["problem"]]))
        return stale

    package = registry.register_package(settings, path, {r["problem"]: r["sha256"] for r in rows}, snap.get("digest"),
                                        status=registry.PACKAGE_PENDING, designations={
                                            r["problem"]: r["fallback"]["digest"] for r in rows
                                            if (r.get("fallback") or {}).get("digest")})
    manifest["package_id"] = package
    placed = False
    try:
        late = moved()
        if late:
            raise Refused("refused: the registry changed while the package was registered: " + "; ".join(late)
                          + "; rebuild from a fresh snapshot")
        os.replace(stage, out)
        placed = True
        text = json.dumps(manifest, indent=2, default=str)
        path.write_text(text)
        entry = registry.package_ready(settings, package, check=moved, manifest_sha256=registry.sha256(text))
        if not entry.get("valid"):
            raise Refused("refused: the package was invalidated before it was ready: "
                          f"{(entry.get('invalidated') or {}).get('why')}; rebuild from a fresh snapshot")
    except BaseException as error:  # nothing is left: no package, no manifest, no valid pending registration
        registry.invalidate_package(settings, package, f"the build stopped: {str(error)[:300]}")
        shutil.rmtree(stage, ignore_errors=True)
        if placed:
            shutil.rmtree(out, ignore_errors=True)
        path.unlink(missing_ok=True)
        if marker.is_file() and _json(marker).get("package") == package:
            marker.unlink(missing_ok=True)
        raise
    for row in rows:
        if row.get("quality_regression"):  # fora.paired 5b: worse than the suspended solver it replaced (never refused)
            log(f"!!! {row['problem']}: {row['sha256'][:12]} {row['quality_regression']}")
        if row.get("status") != "incumbent":
            log(f"!!! {row['problem']}: {str(row.get('status')).upper()} ENTRY {row['sha256'][:12]} (not an eligible "
                f"incumbent): " + "; ".join(row.get("flags") or [])[:600]
                + (f"; unresolved: {'; '.join(row.get('unresolved') or [])[:400]}" if row.get("unresolved") else ""))
        elif row.get("flags"):
            log(f"!   {row['problem']}: incumbent {row['sha256'][:12]} with incomplete evidence: "
                + "; ".join(row["flags"])[:400])
    log(f"entries: {counts['incumbent']} eligible incumbent(s), {counts['fallback']} fallback(s), "
        f"{counts['last-resort']} last-resort; {counts['chosen_by_builder']} chosen by the builder without a designation")
    log(f"staged {len(rows)} problem(s) in {out}"
        + (f" ({len(manifest['fallback_entries'])} FALLBACK entr{'y' if len(manifest['fallback_entries']) == 1 else 'ies'}: "
           f"{manifest['fallback_entries']})" if manifest["fallback_entries"] else "")
        + f"; manifest {path}. Nothing was uploaded.")
    return manifest


STATUSES = ("incumbent",) + tuple(registry.FALLBACK_TIERS)  # the only statuses a manifest row may carry


def tiers(rows: list[dict]) -> dict:
    """Task 6: the package's entries counted by status (incumbent, fallback, last-resort, others) and how many of the
    non-incumbent ones the builder chose itself (no registry designation: fallback without a serial)."""
    out = {s: sum(1 for r in rows if r.get("status") == s) for s in STATUSES}
    out["other"] = sum(1 for r in rows if r.get("status") not in STATUSES)
    out["chosen_by_builder"] = sum(1 for r in rows if r.get("status") != "incumbent"
                                   and (r.get("fallback") or {}).get("serial") is None)
    return out
_SOLVER_FILE = re.compile(r"algorithms/([^/]+)/solve\.py")


def _full_sha(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def archive_problems(out: Path, slugs: list[str]) -> list[str]:
    """What the upload itself would refuse: an archive over the size limit (packed as the starter's toolkit packs it:
    each problem's folder at the root), or a solver whose imports the official image cannot serve (a package outside
    fora.safety.ALLOWED_PACKAGES, or highspy and ortools in one process)."""
    problems = []
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for slug in slugs:
            code = (out / "algorithms" / slug / "solve.py").read_bytes()
            archive.writestr(f"{slug}/solve.py", code)
            try:
                used = safety.imports(code.decode())
            except (UnicodeDecodeError, safety.Unsafe) as error:
                problems.append(f"{slug}: its solver cannot be parsed: {str(error)[:200]}")
                continue
            foreign = sorted(used - safety.ALLOWED_PACKAGES - set(sys.stdlib_module_names))
            if foreign:
                problems.append(f"{slug}: imports {foreign}, which the official image does not provide")
            if {"highspy", "ortools"} <= used:
                problems.append(f"{slug}: imports both highspy and ortools, which cannot load in one process")
    size = len(packed.getvalue())
    if size > MAX_ARCHIVE_BYTES:
        problems.append(f"the archive has {size} bytes, over the limit of {MAX_ARCHIVE_BYTES}")
    return problems


def verify(settings, out: Path, *, data_dir: Path | None = None, complete: bool = False) -> dict:
    """Recheck a staged package before hand-off. Returns {"ok", "problems"}; malformed data is a failure with its
    reason, never an exception and never ok. Checks (issues 22 and 24):
      - files: exactly the manifest's files with their full SHA-256, in the starter layout only;
      - coverage: the problems of the package's snapshot (what was requested), the manifest rows (exactly one per
        problem, each with a full SHA-256 and a status in STATUSES), the entries registered with the package and the
        staged algorithms/<slug>/solve.py files are the same set, in both directions, with the same hash per problem;
        fallback_entries is exactly the set of non-incumbent rows, each flagged; a row's status agrees with the snapshot;
      - registration: the package is registered (by its package id), completed (not pending), valid, and its manifest
        is the registered one;
      - freshness: each problem's registry key (recomputed from the problem data, `data_dir`, else the manifest's),
        generation, incumbent, fallback designation and required regression digest are still the snapshot's; each
        solver's recorded failures and lineage are unchanged; an incumbent is still eligible. A stale package is
        invalidated in the registry: rebuild it from a fresh snapshot;
      - archive (archive_problems): the size limit and the solvers' imports; with `complete`, one solver for every
        problem of the data folder."""
    out = Path(out).resolve()
    path = manifest_path(out)
    try:
        raw = path.read_bytes()
    except OSError:
        return {"ok": False, "problems": [f"no manifest at {path}"]}
    try:
        problems = _verify(settings, out, path, raw, data_dir)
        staged = sorted(p.parent.name for p in out.glob("algorithms/*/solve.py"))
        problems += archive_problems(out, staged)
        if complete:
            folder = Path(data_dir or json.loads(raw)["data"])
            absent = sorted({p.slug for p in problem_loader.load_all(folder)} - set(staged))
            problems += [f"no solver for {absent}: the archive is not complete"] if absent else []
    except Exception as error:  # noqa: BLE001 - malformed data fails verification with its reason, never raises
        problems = [f"malformed manifest or registry data: {type(error).__name__}: {error}"]
    return {"ok": not problems, "problems": problems}


def _registered(settings, manifest: dict, path: Path) -> dict | None:
    """The registry's row of this package: by its package id; a manifest written before package ids, by its path."""
    rows = [r for r in registry.packages(settings) if isinstance(r, dict)]
    if manifest.get("package_id"):
        return next((r for r in rows if r.get("id") == manifest["package_id"]), None)
    found = [r for r in rows if r.get("manifest") == str(path)]
    if not found:
        return None
    return next((r for r in found if r.get("valid") is False), found[-1])


def _verify(settings, out: Path, path: Path, raw: bytes, data_dir: Path | None) -> list[str]:
    try:
        manifest = json.loads(raw)
    except ValueError:
        return [f"malformed manifest {path}: not JSON"]
    if not isinstance(manifest, dict):
        return [f"malformed manifest {path}: not an object"]
    problems: list[str] = []
    # --- files: exactly the manifest's, with their hashes
    staged = _files(out) if out.is_dir() else {}
    files = manifest.get("files")
    if not isinstance(files, dict) or not all(isinstance(k, str) and _full_sha(v) for k, v in files.items()):
        problems.append("malformed manifest: files is not a mapping of path to full SHA-256")
        files = {}
    for name, digest in files.items():
        if staged.get(name) != digest:
            problems.append(f"{name}: changed or missing (sha256 {str(staged.get(name))[:12]} vs {digest[:12]})")
    extra = sorted(set(staged) - set(files))
    if extra:
        problems.append(f"unexpected files in the package: {extra}")
    # --- registration: the package the registry knows, completed, valid, with this manifest
    registered = _registered(settings, manifest, path)
    marker = path.with_name(path.stem + ".INVALIDATED.json")
    if marker.is_file() and _json(marker).get("package") in (None, manifest.get("package_id")):
        problems.append(f"invalidated: {marker.read_text()[:300]}")
    if registered is None:
        problems.append("the package is not registered in the registry (fora.submission build registers every "
                        "package): rebuild it from a fresh snapshot")
    elif registered.get("valid") is False:
        problems.append(f"invalidated in the registry: {registered.get('invalidated')}")
    elif registered.get("status", registry.PACKAGE_READY) != registry.PACKAGE_READY:
        problems.append(f"its registration never completed (status {registered.get('status')}): rebuild it")
    if registered is not None and registered.get("manifest_sha256") \
            and registered["manifest_sha256"] != registry.sha256(raw):
        problems.append("the manifest differs from the one registered with the package")
    entries = (registered or {}).get("entries") if registered is not None else None
    if registered is not None and not (isinstance(entries, dict) and all(
            isinstance(k, str) and _full_sha(v) for k, v in entries.items())):
        problems.append("the registered package names no valid entries (problem -> full SHA-256)")
        entries = {}
    # --- coverage (issue 22): snapshot problems = manifest rows = registered entries = staged solvers
    snapshot = manifest.get("snapshot")
    snap_rows = snapshot.get("problems") if isinstance(snapshot, dict) else None
    if not isinstance(snap_rows, dict) or not all(isinstance(v, dict) for v in snap_rows.values()):
        problems.append("malformed manifest: no snapshot of the requested problems")
        snap_rows = {}
    requested = set(snap_rows)
    if not requested:
        problems.append("the package's snapshot names no problem")
    raw_rows = manifest.get("problems")
    if not isinstance(raw_rows, list):
        problems.append("malformed manifest: problems is not a list of rows")
        raw_rows = []
    rows: list[dict] = []
    for i, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            problems.append(f"malformed manifest: row {i} is not an object")
        elif not isinstance(row.get("problem"), str) or not row.get("problem"):
            problems.append(f"malformed manifest: row {i} names no problem")
        else:
            rows.append(row)
    by_slug: dict[str, list[dict]] = {}
    for row in rows:
        by_slug.setdefault(row["problem"], []).append(row)
    problems += [f"{slug}: {len(found)} manifest rows (exactly one per problem)"
                 for slug, found in sorted(by_slug.items()) if len(found) > 1]
    problems += [f"{slug}: no manifest row for a requested problem" for slug in sorted(requested - set(by_slug))]
    problems += [f"{slug}: a manifest row for a problem not in the package's snapshot (not requested)"
                 for slug in sorted(set(by_slug) - requested)]
    if entries is not None:
        problems += [f"{slug}: requested but not registered with the package" for slug in sorted(requested - set(entries))]
        problems += [f"{slug}: registered with the package but not in its snapshot"
                     for slug in sorted(set(entries) - requested)]
    solvers = {}
    for name, digest in staged.items():
        found = _SOLVER_FILE.fullmatch(name)
        if found:
            solvers[found.group(1)] = digest
        elif name != TOML:
            problems.append(f"{name}: a file outside the starter layout (algorithms/<slug>/solve.py, {TOML})")
    if TOML not in staged:
        problems.append(f"no {TOML} in the package")
    problems += [f"{slug}: no staged algorithms/{slug}/solve.py" for slug in sorted(requested - set(solvers))]
    problems += [f"{slug}: a staged solver for a problem not in the package's snapshot"
                 for slug in sorted(set(solvers) - requested)]
    listed = manifest.get("fallback_entries", [])
    if not isinstance(listed, list) or not all(isinstance(s, str) for s in listed):
        problems.append("malformed manifest: fallback_entries is not a list of problem slugs")
        listed = []
    problems += [f"{slug}: listed more than once in fallback_entries" for slug in sorted(set(listed))
                 if listed.count(slug) > 1]
    problems += [f"{slug}: listed in fallback_entries but has no manifest row" for slug in sorted(set(listed) - set(by_slug))]
    if "counts" in manifest and manifest.get("counts") != tiers(rows):
        problems.append(f"the manifest's entry counts {manifest.get('counts')} disagree with its rows {tiers(rows)}")
    # --- each row: its hash, status, flags, snapshot agreement, lineage and recorded failures
    stale: list[str] = []
    for row in rows:
        slug, sha, status = row["problem"], row.get("sha256"), row.get("status")
        if status not in STATUSES:
            problems.append(f"{slug}: status {status!r} is not one of {', '.join(STATUSES)}")
        # the full SHA-256 of every solver, against the staged bytes (a prefix never identifies a solver)
        if not _full_sha(sha):
            problems.append(f"{slug}: the manifest's solver hash {str(sha)[:16]!r} is not a full SHA-256")
            continue
        if slug in solvers and solvers[slug] != sha:
            problems.append(f"{slug}: the staged solve.py is not {sha[:12]} (sha256 {str(solvers[slug])[:12]})")
        if entries and slug in entries and entries[slug] != sha:
            problems.append(f"{slug}: {sha[:12]} is not the registered solver of the package ({entries[slug][:12]})")
        # fallback flags: every non-incumbent entry is listed and flagged loudly; an incumbent is not
        if status in registry.FALLBACK_TIERS and (slug not in listed or not any(
                str(status).upper() in str(f) for f in row.get("flags") or [])):
            problems.append(f"{slug}: a {status} entry that is not flagged as one")
        if status == "incumbent" and slug in listed:
            problems.append(f"{slug}: listed as a fallback entry but staged as the incumbent")
        snap = snap_rows.get(slug) if isinstance(snap_rows.get(slug), dict) else None
        if snap is not None:
            if snap.get("incumbent") and (status != "incumbent" or sha != snap["incumbent"]):
                problems.append(f"{slug}: the snapshot's eligible incumbent is {str(snap['incumbent'])[:12]}; the "
                                f"package carries {sha[:12]} as {status}")
            elif not snap.get("incumbent") and status == "incumbent":
                problems.append(f"{slug}: staged as incumbent but its snapshot had no eligible incumbent")
        key = {"problem": slug, **_key_of_row(settings, row)}
        if not key.get("spec"):
            problems.append(f"{slug}: its registry key {row.get('key_of_entry') or row.get('key_id')} is gone")
            continue
        # lineage: what the manifest says about each solver must be what the registry recorded with its bytes
        lineage, _flags = provenance_of(settings, key, sha)
        if row.get("provenance") != json.loads(json.dumps(lineage, default=str)):
            differ = sorted(k for k in set(lineage) | set(row.get("provenance") or {})
                            if (row.get("provenance") or {}).get(k) != json.loads(json.dumps(lineage.get(k), default=str)))
            problems.append(f"{slug}: the manifest's lineage of {sha[:12]} differs from its registry record ({differ})")
        broken = changes.unverified(settings, key, sha) if status == "incumbent" else None
        if broken:
            problems.append(f"{slug}: {broken}")
        auth = row.get("authorization")
        if isinstance(auth, dict) and auth.get("id") and not auth.get("legacy"):  # task 6 (older rows carry none)
            kinds = registry.APPLICABLE["incumbent" if status == "incumbent" else "fallback"]
            serial = (auth.get("designation") or {}).get("serial") if status != "incumbent" else None
            latest = registry.authorization(settings, key, sha, kinds=kinds, serial=serial)
            if latest is None or latest.get("id") != auth["id"]:
                stale.append(f"{slug}: stale: the latest authorization of {sha[:12]} is now "
                             f"{(latest or {}).get('id') or 'none'}, not the package's {auth['id']}: rebuild")
        failed = sorted(str(f.get("name")) for f in registry.failures(settings, key, sha))
        if failed != list(row.get("recorded_failures") or []):
            stale.append(f"{slug}: stale: the recorded failures of {sha[:12]} changed "
                         f"({row.get('recorded_failures') or []} -> {failed})")
        view = registry.view(settings, key)
        if status == "incumbent":
            if sha in view["suspended"]:
                stale.append(f"{slug}: {sha[:12]} is suspended: {view['suspended'][sha].get('why')}")
            elif view["incumbent"] != sha:
                stale.append(f"{slug}: stale: the eligible incumbent is now {(view['incumbent'] or '-')[:12]}")
            continue
        # a fallback entry stays right while nothing became eligible and the designation did not move
        current = _key_of_row(settings, {"problem": slug, "key_id": (snap or {}).get("key_id") or row.get("key_id")})
        now = registry.view(settings, {"problem": slug, **current}) if current else view
        designated = (row.get("fallback") or {}).get("serial") is not None
        if now["incumbent"]:
            stale.append(f"{slug}: stale: an eligible incumbent exists now ({now['incumbent'][:12]}); rebuild")
        elif designated and now["fallback"] != sha:
            stale.append(f"{slug}: stale: the fallback designation is now {(now['fallback'] or '-')[:12]}")
        elif designated:  # task 6: the designation's whole content, rechecked even when the hash is the same
            digest = row["fallback"].get("digest")
            if digest is None:
                stale.append(f"{slug}: the manifest predates the binding of fallback designations (no designation "
                             "digest): rebuild from a fresh snapshot")
            elif now["fallback_digest"] != digest:
                stale.append(f"{slug}: stale: the fallback designation of {sha[:12]} changed since the package was "
                             "built (the same hash; its tier, evidence, unresolved cases or warnings): rebuild")
            if digest is not None and isinstance(row.get("designation"), dict) \
                    and registry.designation_digest(row["designation"]) != digest:
                problems.append(f"{slug}: the manifest's designation of {sha[:12]} does not match its digest")
            if digest is not None and registered is not None and "designations" in registered \
                    and (registered.get("designations") or {}).get(slug) != digest:
                problems.append(f"{slug}: the designation digest is not the one registered with the package")
        elif snap and snap.get("key"):
            stale.extend(_builder_changes(settings, row, snap))
    # --- freshness (issue 24): each requested problem's key, generation, incumbent, designation, required evidence
    data = Path(data_dir or manifest.get("data") or settings.data_dir)
    for slug in sorted(requested):
        snap = snap_rows[slug]
        problem = registry._problem(data, slug)
        if problem is None:
            problems.append(f"{slug}: no problem data under {data} to recheck its registry key (pass --data)")
            key = snap.get("key") if isinstance(snap.get("key"), dict) else None
        else:
            key = registry.key_of(problem, settings)
            if registry.key_id(key) != snap.get("key_id"):
                stale.append(f"{slug}: stale: its registry key is now {registry.key_id(key)}, the snapshot's "
                             f"{snap.get('key_id')} (the specification, checker or environment changed)")
        if not key or not key.get("spec"):
            problems.append(f"{slug}: the snapshot names no registry key")
            continue
        view = registry.view(settings, key)
        if view["generation"] != snap.get("generation"):
            stale.append(f"{slug}: stale: generation {snap.get('generation')} -> {view['generation']} (the registry "
                         "changed since the snapshot)")
        if view["incumbent"] != snap.get("incumbent"):
            stale.append(f"{slug}: stale: the incumbent moved from {str(snap.get('incumbent') or '-')[:12]} to "
                         f"{(view['incumbent'] or '-')[:12]}")
        if view["fallback"] != snap.get("fallback"):
            stale.append(f"{slug}: stale: the fallback designation moved from {str(snap.get('fallback') or '-')[:12]} "
                         f"to {(view['fallback'] or '-')[:12]}")
        elif "fallback_digest" in snap and view["fallback_digest"] != snap["fallback_digest"]:
            stale.append(f"{slug}: stale: the fallback designation of {(view['fallback'] or '-')[:12]} changed since "
                         "the snapshot (the same hash; its tier, evidence, unresolved cases or warnings)")
        elif "fallback_digest" not in snap and snap.get("fallback"):
            stale.append(f"{slug}: the snapshot predates the binding of fallback designations: rebuild from a fresh "
                         "snapshot")
        if snap.get("regression_digest") is None:
            stale.append(f"{slug}: the snapshot records no required regression digest (built before issue 24)")
        elif snap.get("regression_state") is None:
            stale.append(f"{slug}: the snapshot predates the binding of packages to the regression seal (built before "
                         "it): rebuild from a fresh snapshot")
        else:
            required = registry.package_regression_digest(settings, key)
            held = evidence_held(required)
            if held or required["digest"] != snap["regression_digest"]:
                stale.append(f"{slug}: stale: the required regression evidence changed since the snapshot"
                             + (f" and is {held}" if held else ""))
    problems += list(dict.fromkeys(stale))
    # a stale package is invalidated for good (rebuild from a fresh snapshot); only on the evidence of the manifest
    # that was registered with it, never of an edited one
    authentic = registered is not None and registered.get("manifest_sha256") == registry.sha256(raw)
    if stale and authentic and registered.get("valid") is not False and registered.get("id"):
        registry.invalidate_package(settings, registered["id"], "stale at verification: " + "; ".join(stale)[:600])
    return problems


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
    p_verify.add_argument("--data", help="the problem data to recompute each key from (default: the manifest's)")
    p_verify.add_argument("--complete", action="store_true", help="also require a solver for every problem of the data")
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if getattr(args, "data", None) else settings.data_dir
    given_data = Path(args.data).resolve() if getattr(args, "data", None) else None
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
            result = verify(settings, Path(args.out), data_dir=given_data, complete=args.complete)
            print(json.dumps(result, indent=2))
            if not result["ok"]:
                sys.exit(1)
    except Refused as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
