"""The lineage of a designated solver (plan task 2, bullet 2; issue register 03, 17). Standard library only.
Generic: nothing here names a problem.

Why: a fallback designation made by a step without development of its own (a paired run's finalize, the cross step)
recorded only "<slug>/<that step's folder>" as the run ("hoffman1993/final"), no review and no authorship. The author
of the bytes was lost, so the author-family rule of the feasibility-repair seed (coordinator._Run.seed_allowed) refused
the designated solver in BOTH tracks of the next run, also in the track of its own author family.

lineage_of() reconstructs, from the run folder that GENERATED a candidate (the folder under runs/<slug>/ whose
solutions/<candidate>/ holds these exact bytes and whose state.json "born" first recorded it):

    source_run          the run key of that folder ("<slug>/<run id>" or "<slug>/<run id>/<track>")
    paired_run, track   a paired run's folder and track (a folder beside the run's pin.json), else None
    phase, generation   the phase that first recorded the candidate and that phase's code revision (state "born")
    candidate, parent, origin, method, formulation_version, how
    authors             the models that ACTUALLY answered the author roles: the author_models_used of every review
                        binding bound to these exact bytes (artifact_sha256), checked against the run's author calls
                        (calls.jsonl), else those calls alone when they name one model family; families; status
    reviews             every hash-bound review binding with its own verdict, as recorded (a REVISE stays a REVISE:
                        an authorship record never upgrades a verdict, and nothing here changes eligibility, a
                        suspension or a qualification)
    rejected            bindings refused: bound to other bytes, naming the candidate without a full hash, or whose
                        authors are of another family than the run's author calls (a mismatched author binding)

coordinator._Run.designate saves it with every NEW record of a designated solver (info "run" is the source run, info
"lineage", info "authorship", info "provenance" with the generating_* fields the package manifest reads, the
hash-bound review records copied into the record) and attaches it to an existing record. backfill() does the same for
records designated before this module existed, through new attachments only (records are immutable); it defaults to a
DRY RUN and is idempotent:

    starter/.venv/bin/python -m fora.lineage backfill [SLUG ...] [--apply] [--report FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from fora import combined

VERSION = 1
LINEAGE = "lineage"  # the attachment name (<record>/attachments/<time>-lineage.json)
STEP_FOLDERS = ("final", "cross")  # folders of steps without development of their own: never a generating folder
AUTHOR_ROLES = ("a1", "literature", "a2", "a3", "a4", "a6", "generator")  # = fora.registry.AUTHOR_ROLES


def _read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _family(model: str) -> str:
    from fora import config

    return config.family(model)


def _run_key(runs_dir: Path, folder: Path) -> str:
    try:
        return str(Path(folder).resolve().relative_to(Path(runs_dir).resolve()))
    except (ValueError, OSError):
        return Path(folder).name


def _composes_to(path: Path, sha: str) -> bool:
    """Whether solutions/<candidate>/ holds exactly these bytes: its solve.py, else its candidate.json composed with
    one of engine.LOADERS."""
    folder = path.parent
    try:
        if (folder / "solve.py").is_file() and _sha((folder / "solve.py").read_bytes()) == sha:
            return True
    except OSError:
        pass
    data = _read(path)
    if not isinstance(data, dict):
        return False
    from fora import engine
    from fora.types import Candidate

    try:
        cand = Candidate.from_dict(data)
    except TypeError:
        return False
    return any(_sha(engine.compose(cand.solver, cand.strengthening, loader=n).encode()) == sha for n in engine.LOADERS)


def _first_seen(folder: Path, candidate: str) -> float:
    """When a run folder first recorded `candidate`: state "born", else its earliest state entry, else the run's
    creation (a state written before "born" existed); infinity when nothing says."""
    state = _read(folder / "state.json", {}) or {}
    born = (state.get("born") or {}).get(candidate) or {}
    if isinstance(born.get("time"), (int, float)):
        return float(born["time"])
    entries = [*(state.get("candidates") or []), state.get("baseline"), state.get("incumbent"),
               *(state.get("verified") or [])]
    times = [float(e["time"]) for e in entries if isinstance(e, dict) and e.get("id") == candidate
             and isinstance(e.get("time"), (int, float))]
    if times:
        return min(times)
    created = state.get("created")
    return float(created) if isinstance(created, (int, float)) else float("inf")


def locate(runs_dir: Path, slug: str, candidate: str | None, sha: str, *, hint: str | None = None) -> list[Path]:
    """Run folders under <runs>/<slug>/ (a run, or a paired run's track) that hold `candidate` with exactly these
    bytes: the `hint` run key first (the run a record names, unless it is a step without development of its own),
    then the folder that recorded it first; steps without development (final, cross) last. A later paired run's
    pinned copy of the same candidate comes after the run that made it."""
    if not candidate:
        return []
    root = Path(runs_dir) / slug
    found = []
    for path in [*root.glob(f"*/solutions/{candidate}/candidate.json"),
                 *root.glob(f"*/*/solutions/{candidate}/candidate.json")]:
        if _composes_to(path, sha):
            found.append(path.parent.parent.parent)
    hinted = (Path(runs_dir) / hint).resolve() if hint else None

    def order(folder: Path):
        step = folder.name in STEP_FOLDERS
        return (step, hinted is None or folder.resolve() != hinted, _first_seen(folder, candidate), str(folder))

    return sorted(dict.fromkeys(found), key=order)


def _bindings(folder: Path, sha: str, candidate: str | None) -> tuple[list[tuple[Path, dict]], list[dict]]:
    """(bindings bound to these exact bytes, rejected bindings with why) of a run folder's reviews/."""
    bound, rejected = [], []
    for path in sorted((folder / "reviews").glob("*.binding.json")):
        data = _read(path)
        if not isinstance(data, dict):
            continue
        artifact = str(data.get("artifact_sha256") or "")
        if artifact == sha:
            bound.append((path, data))
        elif data.get("subject") == candidate and candidate:
            rejected.append({"binding": path.name, "decision": data.get("decision"),
                             "why": "bound to other bytes" if artifact else
                                    "names the candidate without the full SHA-256 of its bytes"})
    return bound, rejected


def lineage_of(settings, slug: str, sha: str, candidate: str | None, *, runs_dir: Path | None = None,
               hint: str | None = None) -> dict:
    """The lineage of exact bytes `sha` made as `candidate` (module docstring). `hint`: a run key that should have made
    it (a record's "run", the designating step's source folder). {"version", "status": "found" | "not found", "why",
    ...}. Read only."""
    from fora import tracks

    runs_dir = Path(runs_dir or settings.runs_dir)
    folders = locate(runs_dir, slug, candidate, sha, hint=hint)
    if not folders:
        return {"version": VERSION, "status": "not found", "sha256": sha, "candidate": candidate,
                "why": f"no run folder under {runs_dir}/{slug} holds candidate {candidate} with these exact bytes"}
    folder = folders[0]
    state = _read(folder / "state.json", {}) or {}
    born = (state.get("born") or {}).get(candidate) or {}
    cand = _read(folder / "solutions" / str(candidate) / "candidate.json", {}) or {}
    entries = [*(state.get("candidates") or []), state.get("baseline"), state.get("incumbent"),
               *(state.get("verified") or [])]
    entry = next((e for e in entries if isinstance(e, dict) and e.get("id") == candidate), {}) or {}
    paired = (folder.parent / "pin.json").is_file() or (folder.parent / "protocol.json").is_file()
    bound, rejected = _bindings(folder, sha, candidate)
    calls = []
    try:
        calls = tracks.models_used(folder, AUTHOR_ROLES)
    except Exception:  # noqa: BLE001 - an unreadable call record establishes nothing
        calls = []
    call_families = {_family(m) for m in calls}
    models, sources = [], []
    for path, data in bound:
        if data.get("scope") == "change":  # a combined run's change review names one change's writer (fora.changes)
            continue
        used = [str(m) for m in data.get("author_models_used") or [] if m]
        if used and call_families and not {_family(m) for m in used} <= call_families:
            rejected.append({"binding": path.name, "decision": data.get("decision"),
                             "why": f"mismatched author binding: its authors {used} are not of the run's author "
                                    f"families {sorted(call_families)}"})
            continue
        if used:
            models += [m for m in used if m not in models]
            sources.append(f"review binding {path.name} of {_run_key(runs_dir, folder)}")
    if not models and calls and (len(call_families) == 1 or folder.name == combined.TEAM):  # a team's: both families
        models, sources = list(calls), [f"author calls of run {_run_key(runs_dir, folder)}"]
    mismatch = any("mismatched" in r["why"] for r in rejected)
    if mismatch:  # one binding contradicts the run: nothing is established from this folder
        models, sources = [], []
    families = sorted({_family(m) for m in models})
    status = "known" if models else "unknown"
    why = (f"generated in {_run_key(runs_dir, folder)} (phase {born.get('phase')}); authors {models} from "
           + "; ".join(sources) if models else
           f"generated in {_run_key(runs_dir, folder)}; its authors cannot be established"
           + (" (a mismatched author binding)" if mismatch else ""))
    reviews = [{"record": data.get("record") or path.name.replace(".binding.json", ".json"), "binding": path.name,
                "checkpoint": data.get("checkpoint"), "decision": data.get("decision"),
                "artifact_sha256": data.get("artifact_sha256"), "subject": data.get("subject"),
                "author_models_used": data.get("author_models_used"),
                "reviewer_models_used": data.get("reviewer_models_used"), "independent": data.get("independent"),
                "same_family": data.get("same_family"), "phase": data.get("phase"), "track": data.get("track")}
               for path, data in bound]
    code = dict(born.get("code") or (state.get("code") or {}).get(born.get("phase")) or {})
    return {"version": VERSION, "status": "found", "sha256": sha, "candidate": candidate,
            "source_run": _run_key(runs_dir, folder), "folder": str(folder),
            "paired_run": _run_key(runs_dir, folder.parent) if paired else None,
            "track": folder.name if paired else None,
            "phase": born.get("phase"), "born": born.get("time"),
            "generation": {"phase": born.get("phase"), "commit": code.get("commit"), "dirty": code.get("dirty"),
                           "code_digest": code.get("code_digest")},
            "parent": cand.get("parent") or entry.get("parent"), "origin": cand.get("origin") or entry.get("origin"),
            "method": cand.get("method") or entry.get("method"),
            "formulation_version": cand.get("formulation_version"), "how": entry.get("source"),
            "authors": {"models": models, "families": families, "sources": sources, "status": status},
            "reviews": reviews, "review_files": [str(path.with_name(path.name.replace(".binding.json", ".json")))
                                                 for path, _ in bound],
            "rejected": rejected, "other_folders": [_run_key(runs_dir, f) for f in folders[1:]], "why": why}


def provenance(found: dict) -> dict:
    """The generating_* fields of a found lineage, as a release's provenance names them (issue 17; the package
    manifest's generation fields read them). Never a review status: a designation is not a release approval."""
    gen = found.get("generation") or {}
    return {"generating_commit": gen.get("commit"), "generating_dirty": gen.get("dirty"),
            "generating_code_digest": gen.get("code_digest"), "generating_run": found.get("source_run"),
            "generating_phase": gen.get("phase"), "designation": True}


def compact(found: dict) -> dict:
    """The lineage without local paths (what a record keeps)."""
    return {k: v for k, v in found.items() if k not in ("folder", "review_files")}


def _digest(data: dict) -> str:
    return _sha(json.dumps(data, sort_keys=True, default=str).encode())


def recorded(settings, key: dict, sha: str) -> list[dict]:
    """The lineage attachments of a record (oldest first), each with its "digest"."""
    from fora import registry

    out = []
    for path in sorted((registry.record_dir(settings, key, sha) / "attachments").glob(f"*-{LINEAGE}.json")):
        data = _read(path)
        if isinstance(data, dict):
            out.append(data)
    return out


def attach(settings, key: dict, sha: str, found: dict, *, actor: str) -> list[str]:
    """Attach a found lineage (and, when the record has no known authorship, the authorship it establishes) to an
    existing record; idempotent: an equal lineage already attached adds nothing. Returns what was attached."""
    from fora import registry

    if found.get("status") != "found":
        return []
    body = compact(found)
    digest = _digest(body)
    done = []
    if all(r.get("digest") != digest for r in recorded(settings, key, sha)):
        registry.attach(settings, key, sha, LINEAGE, body | {"digest": digest, "actor": actor})
        done.append(LINEAGE)
    authors = found.get("authors") or {}
    if authors.get("status") == "known" and registry.authorship(settings, key, sha).get("status") != "known":
        registry.attach(settings, key, sha, "authorship", registry._authorship(
            list(authors["models"]), [f"lineage: {s}" for s in authors.get("sources") or []]))
        done.append("authorship")
    return done


def backfill(settings, slugs: list[str] | None = None, *, apply: bool = False, data_dir: Path | None = None,
             actor: str = "lineage-backfill") -> list[dict]:
    """Records designated before lineage was kept (every record of a key with a candidate id whose lineage or authorship
    is missing; the key's active fallback designation first), traced to the run folder that generated them (under the
    record's own worktree's runs/, else this settings' runs/). One row per record: {"problem", "key_id", "sha256",
    "status" (its standing, never changed), "designated", "outcome", "lineage" (summary), "attach", "why"}, outcome
    one of "would attach" (dry run), "attached", "already recorded", "not found", "no candidate". DRY RUN unless
    `apply`; only attachments are ever written (no eligibility, suspension, generation or token change)."""
    from fora import registry

    root = registry.location(settings)
    names = slugs or sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) \
        if root.is_dir() else []
    rows = []
    for slug in names:
        for key in registry.keys(settings, slug):
            if not key.get("problem"):
                continue
            designated = registry.fallback(settings, key) or {}
            view = registry.view(settings, key)
            order = sorted(registry.records(settings, key), key=lambda s: s != designated.get("sha256"))
            for sha in order:
                entry = registry.record(settings, key, sha) or {}
                info = entry.get("info") or {}
                status = ("incumbent" if view["incumbent"] == sha else "suspended" if sha in view["suspended"]
                          else "eligible" if sha in view["eligible"] else "recorded")
                row = {"problem": slug, "key_id": registry.key_id(key), "sha256": sha, "status": status,
                       "designated": sha == designated.get("sha256"), "candidate": info.get("candidate"),
                       "recorded_run": info.get("run"), "attach": []}
                known = registry.authorship(settings, key, sha).get("status") == "known"
                has = bool(info.get("lineage")) or bool(recorded(settings, key, sha))
                if known and has:
                    rows.append(row | {"outcome": "already recorded", "why": "lineage and authorship on record"})
                    continue
                if not info.get("candidate"):
                    rows.append(row | {"outcome": "no candidate", "why": "the record names no candidate id to trace "
                                                                        "(an archived file: its import provenance stands)"})
                    continue
                runs = Path(str(entry.get("worktree"))) / "runs" if entry.get("worktree") else None
                if runs is None or not (runs / slug).is_dir():
                    runs = Path(settings.runs_dir)
                found = lineage_of(settings, slug, sha, info["candidate"], runs_dir=runs, hint=info.get("run"))
                summary = {k: found.get(k) for k in ("source_run", "track", "phase", "parent", "authors", "rejected")}
                summary["reviews"] = [{k: r.get(k) for k in ("record", "checkpoint", "decision")}
                                      for r in found.get("reviews") or []]
                row["lineage"] = summary
                if found["status"] != "found":
                    rows.append(row | {"outcome": "not found", "why": found["why"]})
                    continue
                plan = [] if has and any(r.get("digest") == _digest(compact(found)) for r in recorded(settings, key, sha)) \
                    else [LINEAGE]
                if (found["authors"] or {}).get("status") == "known" and not known:
                    plan.append("authorship")
                if not plan:
                    rows.append(row | {"outcome": "already recorded", "why": found["why"]})
                    continue
                if not apply:
                    rows.append(row | {"outcome": "would attach", "attach": plan, "why": found["why"]})
                    continue
                done = attach(settings, key, sha, found, actor=actor)
                rows.append(row | {"outcome": "attached" if done else "already recorded", "attach": done,
                                   "why": found["why"]})
    return rows


def main(argv: list[str] | None = None) -> int:
    from fora import config

    parser = argparse.ArgumentParser(prog="python -m fora.lineage")
    sub = parser.add_subparsers(dest="command", required=True)
    back = sub.add_parser("backfill", help="attach the lineage of designated records (dry run unless --apply)")
    back.add_argument("slugs", nargs="*")
    back.add_argument("--apply", action="store_true", help="write the attachments (default: a dry-run report)")
    back.add_argument("--report", type=Path, default=None, help="also write the rows to this JSON file")
    args = parser.parse_args(argv)
    settings = config.load()
    rows = backfill(settings, args.slugs or None, apply=args.apply)
    text = json.dumps(rows, indent=1, default=str)
    if args.report:
        args.report.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
