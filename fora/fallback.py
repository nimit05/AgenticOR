"""The guaranteed solver chain (the user's decision 3): no problem ever ends unresolved, and no problem is ever
missing from a submission package. Standard library only. Generic: nothing here names a problem.

The chain, in order (docs/ARCHITECTURE.md, "Always a solver"):

  1. Normal: the registry's eligible incumbent, or the winner of a comparison that passed C5 and was published.
  2. Nothing eligible: the best AVAILABLE solver, ranked by these criteria in order (rank()):
       1. passes every public case, natively and in Docker (Docker unknown ranks below a Docker pass, above a
          failure; among solvers failing a public case, fewer failed public cases first);
       2. fewest blocking feasibility failures (known-feasible cases: witnessed, regression, the registry's
          regression suite), counted once per solver hash, checker version and canonical input (issue 21: a failure
          replayed twice or recorded under another name counts once; a suspension, a record defect or a case without
          a recorded outcome is disclosed, never counted; records measured on different cases rank first by their
          failures on the cases measured for all of them, and a matched replay is preferred);
       3. score Q on the ordinary-validation and adversarial-validation suites (0.70 V + 0.30 A, as fora.selection),
          then the worst scored case and the runtime margin.
     It is designated in the registry (fora.registry.set_fallback) with tier "fallback" when it passes every public
     case (natively, and not failing in Docker), with its unresolved failures listed, and flagged in the manifest of
     every package that carries it. Suspended hashes take part: suspension removes a hash from eligibility and from
     normal ranking; the fallback tier only makes sure something is always submitted.
  3. No solver exists, or none passes the public cases: the coordinator keeps working until its deadline, within a
     reserved window ([fallback] reserve_minutes): an earlier eligible release (rechecked rollback), A2's simple
     constraint-respecting feasible construction from the reviewed formulation (a2.construct, feasibility-first
     contract; repaired with the failing public cases as feedback), and any repaired candidate.
  4. Last resort: the best candidate even though a public case fails, designated with tier "last-resort" and
     flagged loudly. Something is always submitted: a missing answer scores 0 for certain.

The submission builder (fora.submission) follows the same chain from the registry's records alone: incumbent, else
the designation, else rank_records() over every record of the problem (any key), and flags every non-incumbent entry.

CLI (issue 21; the registry is $FORA_REGISTRY, else fora.toml [registry] path, else ../registry):
    python -m fora.fallback counts [SLUG ...]          read only: per record the distinct failures, suspension,
                                                       defects, measured and unmeasured regression cases
    python -m fora.fallback backfill-failures [SLUG ...] --runs DIR [--runs DIR ...] [--dry-run]
                                                       idempotent migration: the failure identity of every failed_by
                                                       entry, and the failed cases paired pins kept only in pin.json
"""

from __future__ import annotations

from fora.types import PUBLIC, REGRESSION, Case, Report

FALLBACK, LAST_RESORT = "fallback", "last-resort"
TIERS = (FALLBACK, LAST_RESORT)


def _measured(row) -> bool:
    from fora import selection

    return selection.measured(row)


def row_of(name: str, runs: list[Report], cases: list[Case], *, direction: str, profile: dict | None = None,
           known_feasible: set[str] = frozenset(), sealed: set[str] = frozenset(), docker: bool | None = None,
           sha256: str | None = None) -> dict:
    """One contender's fallback evidence from measured runs on `cases` (any kinds). `docker`: True when its public
    cases passed in the official image, False when one failed there, None when not replayed."""
    from fora import selection

    by_case = selection.rows_by_case(runs)
    meta = {c.name: c for c in cases}
    public = [c.name for c in cases if c.kind == PUBLIC]
    failed_public = sorted(n for n in public if any(_measured(r) and not r.ok for r in by_case.get(n, [])))
    unmeasured_public = sorted(n for n in public if n not in failed_public
                               and not any(_measured(r) for r in by_case.get(n, [])))
    required = (selection.required_feasible(cases) | set(known_feasible)) - set(public)
    blocking = set(selection.feasibility_failures(runs, cases, known_feasible=required, direction=direction))
    blocking |= {n for n, rows in by_case.items() if n in required and any(_measured(r) and not r.ok for r in rows)}
    blocking = sorted(blocking)
    inputs = {n: _input_identity(meta.get(n), n) for n in blocking}  # issue 21: one failure per distinct input
    profile = profile or {}
    out = {"name": name, "sha256": sha256, "public": len(public), "public_native": bool(public) and not failed_public
           and not unmeasured_public, "public_docker": docker, "public_failed": failed_public,
           "public_unmeasured": unmeasured_public, "blocking": selection.alias(blocking, set(sealed)),
           "blocking_count": len(set(inputs.values())),
           "blocking_regression": len({inputs[n] for n in blocking if (meta.get(n) and meta[n].kind == REGRESSION)}),
           "Q": profile.get("Q") if profile.get("weights_applied") else None, "V": profile.get("V"),
           "A": profile.get("A"), "worst": profile.get("worst"), "margin": profile.get("margin")}
    out["tier"] = tier_of(out)
    out["unresolved"] = unresolved(out)
    return out


def _input_identity(case: Case | None, name: str) -> tuple[str, str]:
    """The canonical input of a case measured in a run (fora.suites.hashes: file name and key order ignored), else
    its name: a kit case and a registry case with the same content are one failure."""
    from fora import suites

    found = suites.hashes(case.path) if case is not None and case.path else None
    return ("input", found[0]) if found else ("name", name)


def tier_of(row: dict) -> str:
    """"fallback" when every public case passes natively and Docker did not fail them; else "last-resort"."""
    return FALLBACK if row.get("public_native") and row.get("public_docker") is not False else LAST_RESORT


def sort_key(row: dict) -> tuple:
    """Larger is better: criterion 1 (public natively and in Docker), 2 (fewest blocking failures: first the distinct
    failures on the cases measured for every ranked row ("matched_failures", rank_records; rows measured in one run
    are matched by construction), then all distinct failures, then fewer regression cases without a recorded
    outcome), 3 (Q, worst case, margin)."""
    native = bool(row.get("public_native"))
    docker = row.get("public_docker")
    public = 2 if native and docker is True else 1 if native and docker is None else 0
    q = row.get("Q")
    blocking = int(row.get("blocking_count") or 0)
    matched = row.get("matched_failures")
    return (public, -len(row.get("public_failed") or []), -(blocking if matched is None else int(matched)), -blocking,
            -len(row.get("regression_unmeasured") or []),
            float(q) if isinstance(q, (int, float)) else -1.0, float(row.get("worst") or 0.0),
            float(row.get("margin") or 0.0))


def rank(rows: list[dict]) -> list[dict]:
    """Rows best first, each with its "tier", "unresolved" failures and "fallback_rank" (1 = chosen)."""
    ordered = sorted(rows, key=sort_key, reverse=True)
    out = []
    for k, row in enumerate(ordered, 1):
        row = dict(row)
        row["tier"] = tier_of(row)
        row["unresolved"] = unresolved(row)
        row["fallback_rank"] = k
        out.append(row)
    return out


def unresolved(row: dict) -> list[str]:
    """The failures a fallback carries, for the registry and the manifest."""
    out = []
    if row.get("public_failed"):
        out.append(f"fails public case(s) {row['public_failed']}")
    if row.get("public_unmeasured"):
        out.append(f"public case(s) not measured {row['public_unmeasured']}")
    if row.get("public_docker") is False:
        out.append("fails a public case in the official Docker image")
    elif row.get("public_docker") is None:
        out.append("no Docker replay of its public cases")
    if row.get("blocking_count"):
        out.append(f"{row['blocking_count']} blocking feasibility failure(s): {row.get('blocking')}")
    if row.get("suspended"):  # disclosed, never counted as a failure (issue 21)
        out.append(f"suspended: {row['suspended']}")
    for item in row.get("defects") or []:
        out.append(f"recorded defect (not counted as a failure): {item}")
    if row.get("regression_unmeasured"):
        out.append(f"{len(row['regression_unmeasured'])} regression case(s) without a recorded outcome for these "
                   f"bytes: {row['regression_unmeasured']}")
    for item in row.get("notes") or []:
        out.append(str(item))
    return out


def from_decision(decision: dict, cases: list[Case], *, direction: str, known_feasible: set[str] = frozenset(),
                  sealed: set[str] = frozenset(), shas: dict[str, str] | None = None) -> list[dict]:
    """The fallback ranking of a fora.selection.head_to_head decision's contenders (every one that ran, a suspended
    incumbent included)."""
    runs, profiles = decision.get("runs") or {}, decision.get("profiles") or {}
    rows = [row_of(n, runs[n], cases, direction=direction, profile=profiles.get(n), known_feasible=known_feasible,
                   sealed=sealed, sha256=(shas or {}).get(n)) for n in runs]
    return rank(rows)


# ------------------------------------------------------------------------------- the registry's own evidence


def _json(path) -> dict:
    import json
    from pathlib import Path

    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def distinct_failures(found: list[dict]) -> list[dict]:
    """One hash's recorded failures (fora.registry.failures entries) counted once per failure identity: the checker
    version and the canonical input (issue 21). [{"name", "canonical", "checker", "cases"}], "cases" being every name
    the failure was recorded under."""
    groups: dict[tuple, dict] = {}
    for f in found:
        ident = (f.get("checker"), f.get("canonical") or f.get("name"))
        group = groups.setdefault(ident, {"name": f.get("name"), "canonical": ident[1], "checker": ident[0],
                                          "cases": []})
        if f.get("case") and f["case"] not in group["cases"]:
            group["cases"].append(f["case"])
    return sorted(groups.values(), key=lambda g: (str(g["name"]), str(g["canonical"]), str(g["checker"])))


def _failure_text(failure: dict) -> str:
    other = [c for c in failure.get("cases") or [] if c != failure.get("name")]
    return (f"failed restored regression case {failure.get('name')}"
            + (f" (recorded as {', '.join(map(str, other))})" if other else ""))[:200]


def _defect_text(defect) -> str:
    """A record.json defect as one short line."""
    if not isinstance(defect, dict):
        return str(defect)[:300]
    text = str(defect.get("source") or "defect")
    if defect.get("failing"):
        text += f": failing {list(defect['failing'])}"
    if defect.get("owner"):
        text += f" (owner {defect['owner']})"
    rest = {k: v for k, v in defect.items() if k not in ("source", "failing", "owner", "time")}
    return (text + (f" {rest}" if rest else ""))[:300]


OUTCOMES = ("replay", "rollback-recheck", "qualification")  # record attachments that measured regression cases


def _regression_outcomes(folder, sha: str, rows: list[dict], found: list[dict]) -> set[str]:
    """Current regression rows (by name) with a recorded outcome for these bytes: a failed_by entry, or an
    attachment ("replay": its rows measured and its failed cases; "rollback-recheck" / "qualification": every case
    in "regression_cases" when ok, and any failed or measured row)."""
    from pathlib import Path

    names: dict[str, str] = {}
    for row in rows:
        for name in (row.get("name"), row.get("source"), *(row.get("aliases") or [])):
            if name and row.get("name"):
                names.setdefault(str(name), row["name"])
    seen = {f["name"] for f in found if f.get("name")}
    for what in OUTCOMES:
        for path in sorted((Path(folder) / "attachments").glob(f"*-{what}.json")):
            data = _json(path)
            if data.get("sha256") not in (None, sha):
                continue
            cases = [r.get("case") for r in data.get("rows") or [] if isinstance(r, dict) and r.get("measured")]
            cases += list(data.get("failed") or [])
            if data.get("ok") is True:
                cases += list(data.get("regression_cases") or [])
            seen |= {names[str(c)] for c in cases if str(c) in names}
    return seen


def record_row(settings, key: dict, sha: str) -> dict:
    """A recorded hash's fallback evidence from what the registry kept (no run): its C5 record's public results and
    Docker status, its distinct recorded failures, its recorded defects and attachments (suspension, post-release
    checks, replays), the selection scores.

    Issue 21: "blocking_count" is the number of DISTINCT confirmed failures of these bytes on the key's CURRENT
    regression rows (one per checker version and canonical input, however often or under whatever name it was
    recorded); "blocking" one line per failure, "failures" the identities. Tracked apart and never counted:
    "suspended" (the suspension's reason, or None), "defects" (record.json defects), "regression_measured" /
    "regression_unmeasured" (current regression rows with / without a recorded outcome for these bytes)."""
    from fora import registry

    entry = registry.record(settings, key, sha) or {}
    folder = registry.record_dir(settings, key, sha)
    c5 = _json(folder / "evidence" / "release.json")
    docker = (c5.get("docker") or {}).get("status") or _json(folder / "evidence" / "docker.json").get("status")
    public = c5.get("public") if isinstance(c5.get("public"), dict) else {}
    failed = sorted(n for n, v in public.items() if not isinstance(v, (int, float)) or isinstance(v, bool))
    view = registry.view(settings, key)
    rows = registry.regression_rows(settings, key)
    found = registry.failures(settings, key, sha)
    distinct = distinct_failures(found)
    measured = _regression_outcomes(folder, sha, rows, found)
    suspended = view["suspended"].get(sha) if sha in view["suspended"] else None
    scores = ((entry.get("info") or {}).get("scores") or {}).get("selection") or {}
    row = {"name": sha[:12], "sha256": sha, "public": len(public), "public_native": bool(public) and not failed,
           "public_docker": True if docker == "pass" else False if docker in ("fail", "failed", "block") else None,
           "public_failed": failed, "public_unmeasured": [] if public else ["(no recorded public run)"],
           "blocking": [_failure_text(f) for f in distinct], "blocking_count": len(distinct), "failures": distinct,
           "suspended": (str((suspended or {}).get("why") or "no reason recorded") if sha in view["suspended"]
                         else None),
           "defects": [_defect_text(d) for d in entry.get("defects") or []],
           "regression_measured": sorted(r["name"] for r in rows if r.get("name") in measured),
           "regression_unmeasured": sorted(r["name"] for r in rows if r.get("name") and r["name"] not in measured),
           "Q": scores.get("Q") if isinstance(scores, dict) else None,
           "worst": (scores or {}).get("worst"), "margin": (scores or {}).get("margin"),
           "notes": ["ranked from recorded evidence only (no fresh run)"]}
    row["tier"] = tier_of(row)
    row["unresolved"] = unresolved(row)
    return row


def matched(rows: list[dict], slug: str = "SLUG") -> list[dict]:
    """Prefer a matched replay when records cover different tests (issue 21): when the rows' measured regression
    sets differ, each row's "matched_failures" counts only its distinct failures on the cases measured for EVERY
    row, and every row notes that a matched replay is preferred; otherwise "matched_failures" = "blocking_count"."""
    sets = [frozenset(r.get("regression_measured") or []) for r in rows]
    if len(set(sets)) <= 1:
        return [r | {"matched_failures": int(r.get("blocking_count") or 0)} for r in rows]
    common = frozenset.intersection(*sets)
    note = (f"the records cover different test sets ({len(common)} regression case(s) measured for every ranked "
            f"solver; ranked first by the failures on those): a matched replay (`python -m fora.failures replay {slug} "
            "--out DIR`, the coordinator's fallback ranking) is preferred")
    return [r | {"matched_failures": sum(1 for f in r.get("failures") or [] if f.get("name") in common),
                 "notes": [*(r.get("notes") or []), note]} for r in rows]


def rank_records(settings, key: dict) -> list[dict]:
    """Every record of a key ranked by the fallback criteria from recorded evidence (best first)."""
    from fora import registry

    return rank(matched([record_row(settings, key, sha) for sha in registry.records(settings, key)], key["problem"]))


def designate(settings, key: dict, row: dict, *, why: str, actor: str = "coordinator", expected: str | None = None,
              serial: int | None = None) -> dict:
    """Make a ranked row the registry's fallback (its bytes must be recorded). `expected`, `serial`: the registry token
    and designation serial the ranking saw (registry.set_fallback; task 6: Conflict when either moved)."""
    from fora import registry

    return registry.set_fallback(settings, key, row["sha256"], tier=row.get("tier") or tier_of(row), why=why,
                                 unresolved=list(row.get("unresolved") or unresolved(row)),
                                 rank={k: row.get(k) for k in ("name", "fallback_rank", "public_native", "public_docker",
                                                               "public_failed", "blocking_count", "matched_failures",
                                                               "Q", "worst", "margin")},
                                 actor=actor, expected=expected, serial=serial)



# ------------------------------------------------------------------------------- issue 21: the failure migration


def _old_count(entry: dict, found: list[dict], suspended: bool) -> int:
    """The recorded-blocker count before issue 21: record defects + failure records + 1 when suspended."""
    return len(entry.get("defects") or []) + len(found) + (1 if suspended else 0)


def _pins(runs_dirs, slug: str) -> list[tuple]:
    """(path, pin) of every <runs>/<slug>/*/pin.json (fora.paired's pin record of an incumbent)."""
    from pathlib import Path

    out = []
    for runs in runs_dirs or []:
        for path in sorted(Path(runs).glob(f"{slug}/*/pin.json")):
            data = _json(path)
            if data:
                out.append((path.resolve(), data))
    return out


def backfill_failures(settings, key: dict, runs_dirs, *, dry_run: bool = False) -> dict:
    """Issue 21's idempotent migration of one key's regression rows: (a) every failed_by entry gets its failure
    identity ("canonical": the row's canonical input, "checker": the row's checker version, else the key's); (b) every
    paired pin that suspended a recorded hash on failed qualification cases (<runs>/<slug>/*/pin.json with
    "suspended": true, a non-empty qualification "failed" list and this key's id) gets a failed_by entry on each failed
    case that is a current regression row (by name or alias, added no later than the pin) unless the row already has
    that (hash, checker); a failed name that is no regression row (a public case) is reported, not backfilled.
    Written under the key's lock, with a "backfill-failures" history event and a "failures" attachment on each record
    that gained entries; no eligibility (generation) change. `dry_run`: compute and report only.
    Returns {"problem", "key_id", "changed", "changes": {"filled", "added", "not_backfilled"}, "records": [{"sha256",
    "name", "suspended", "old_recorded_blockers", "distinct_before", "distinct_after"}]}."""
    import contextlib
    import copy

    from fora import registry

    folder = registry.home(settings, key)
    kid = registry.key_id(key)
    shas = registry.records(settings, key)
    changes: dict[str, list] = {"filled": [], "added": [], "not_backfilled": []}
    gained: dict[str, list[str]] = {}
    sources: dict[str, list[str]] = {}
    with (contextlib.nullcontext() if dry_run else registry.locked(settings, key)):
        stored = registry.regression_rows(settings, key)
        rows = copy.deepcopy(stored)
        view = registry.view(settings, key)
        before = {sha: registry.failures(settings, key, sha, _rows=stored) for sha in shas}
        for row in rows:  # (a) the failure identity of every existing entry
            identity = None
            for entry in row.get("failed_by") or []:
                missing = [k for k in ("canonical", "checker") if not entry.get(k)]
                if not missing:
                    continue
                identity = identity or registry._row_identity(folder, row)
                entry["canonical"] = entry.get("canonical") or identity
                entry["checker"] = entry.get("checker") or row.get("checker") or key.get("checker")
                changes["filled"].append({"row": row.get("name"), "sha256": entry.get("sha256"), "fields": missing})
        names: dict[str, dict] = {}
        for row in rows:
            for name in (row.get("name"), row.get("source"), *(row.get("aliases") or [])):
                if name:
                    names.setdefault(str(name), row)
        for path, pin in _pins(runs_dirs, key["problem"]):  # (b) the failed cases a paired pin kept to itself
            failed = list((pin.get("qualification") or {}).get("failed") or [])
            if pin.get("suspended") is not True or not failed or pin.get("key_id") != kid:
                continue
            sha = pin.get("sha256")
            if sha not in shas:
                changes["not_backfilled"] += [{"pin": str(path), "sha256": sha, "case": n,
                                               "why": "the pinned hash is not recorded under this key"} for n in failed]
                continue
            checker = (pin.get("key") or {}).get("checker") or key.get("checker")
            when = pin.get("time")
            for name in failed:
                row = names.get(str(name))
                why = ("not a regression row of this key (a public case?)" if row is None else
                       "the regression row was added after the pin" if isinstance(when, (int, float))
                       and float(row.get("added") or 0.0) > float(when) else None)
                if why:
                    changes["not_backfilled"].append({"pin": str(path), "sha256": sha, "case": name, "why": why})
                    continue
                known = {(e.get("sha256"), e.get("checker") or row.get("checker") or key.get("checker"))
                         for e in row.get("failed_by") or []}
                if (sha, checker) in known:
                    continue
                row.setdefault("failed_by", []).append({
                    "sha256": sha, "case": name, "canonical": registry._row_identity(folder, row), "checker": checker,
                    "why": f"paired-run qualification failed (backfilled from {path})", "time": when,
                    "actor": "backfill", "source": str(path)})
                changes["added"].append({"row": row.get("name"), "sha256": sha, "case": name, "pin": str(path)})
                gained.setdefault(sha, []).append(row.get("name"))
                sources.setdefault(sha, [])
                if str(path) not in sources[sha]:
                    sources[sha].append(str(path))
        after = {sha: registry.failures(settings, key, sha, _rows=rows) for sha in shas}
        changed = bool(changes["filled"] or changes["added"])
        if changed and not dry_run:
            registry._write_json(folder / "regression" / "cases.json", rows)
            registry._history(folder, "backfill-failures", actor="backfill", filled=len(changes["filled"]),
                              added=changes["added"], generation=view["generation"])
    if changed and not dry_run:
        for sha, cases in gained.items():
            registry.attach(settings, key, sha, "failures", {"why": "paired-run qualification failed (backfilled)",
                                                             "actor": "backfill", "cases": cases,
                                                             "source": sources.get(sha)})
    records = []
    for sha in shas:
        suspended = sha in view["suspended"]
        records.append({"sha256": sha, "name": sha[:12], "suspended": suspended,
                        "old_recorded_blockers": _old_count(registry.record(settings, key, sha) or {}, before[sha],
                                                            suspended),
                        "distinct_before": len(distinct_failures(before[sha])),
                        "distinct_after": len(distinct_failures(after[sha]))})
    return {"problem": key["problem"], "key_id": kid, "changed": changed, "dry_run": dry_run, "changes": changes,
            "records": records}


def counts(settings, key: dict) -> dict:
    """Read only: every record of a key as rank_records sees it (distinct failures, suspension, defects, measured and
    unmeasured regression cases) and its recorded-blocker count before issue 21."""
    from fora import registry

    view = registry.view(settings, key)
    out = []
    for row in rank_records(settings, key):
        sha = row["sha256"]
        out.append({k: row.get(k) for k in ("sha256", "name", "fallback_rank", "tier", "blocking_count",
                                            "matched_failures", "blocking", "suspended", "defects",
                                            "regression_measured", "regression_unmeasured")}
                   | {"old_recorded_blockers": _old_count(registry.record(settings, key, sha) or {},
                                                          registry.failures(settings, key, sha),
                                                          sha in view["suspended"])})
    return {"problem": key["problem"], "key_id": registry.key_id(key), "records": out}


def main(argv=None, *, settings=None) -> None:
    """python -m fora.fallback backfill-failures [SLUG ...] --runs DIR [--runs DIR ...] [--dry-run]
       python -m fora.fallback counts [SLUG ...]
    The registry is fora.registry.location ($FORA_REGISTRY, else fora.toml [registry] path, else ../registry)."""
    import argparse
    import json
    from pathlib import Path

    from fora import config, registry

    parser = argparse.ArgumentParser(prog="python -m fora.fallback", description="Failure counts of recorded solvers "
                                     "(issue 21).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_back = sub.add_parser("backfill-failures", help="give every failed_by entry its failure identity and restore "
                            "the failed cases of paired pins (idempotent)")
    p_back.add_argument("slugs", nargs="*", help="problems (default: every problem in the registry)")
    p_back.add_argument("--runs", action="append", required=True, help="a runs/ folder holding <slug>/<run>/pin.json")
    p_back.add_argument("--dry-run", action="store_true", help="report the changes, write nothing")
    p_counts = sub.add_parser("counts", help="distinct failures, suspension, defects and unmeasured cases (read only)")
    p_counts.add_argument("slugs", nargs="*", help="problems (default: every problem in the registry)")
    args = parser.parse_args(argv)
    settings = settings if settings is not None else config.load()
    root = registry.location(settings)
    slugs = list(args.slugs) or (sorted(p.name for p in root.iterdir() if p.is_dir() and registry.keys(settings, p.name))
                                 if root.is_dir() else [])
    report: dict = {"registry": str(root), "command": args.command, "keys": []}
    for slug in slugs:
        for key in registry.keys(settings, slug):
            if args.command == "counts":
                report["keys"].append(counts(settings, key))
            else:
                report["keys"].append(backfill_failures(settings, key, [Path(r).resolve() for r in args.runs],
                                                        dry_run=args.dry_run))
    if args.command == "backfill-failures":
        report["dry_run"] = bool(args.dry_run)
        report["changed"] = [k["problem"] + "/" + k["key_id"] for k in report["keys"] if k["changed"]]
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
