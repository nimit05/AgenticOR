"""The guaranteed solver chain (the user's decision 3): no problem ever ends unresolved, and no problem is ever
missing from a submission package. Standard library only. Generic: nothing here names a problem.

The chain, in order (docs/ARCHITECTURE.md, "Always a solver"):

  1. Normal: the registry's eligible incumbent, or the winner of a comparison that passed C5 and was published.
  2. Nothing eligible: the best AVAILABLE solver, ranked by these criteria in order (rank(), sort_key()), always on
     MATCHED evidence (plan task 5: every row of one ranking measured on the same cases, limits and retries; a missing
     measurement is retried under the same conditions, disclosed, never a failure and never an advantage):
       1. passes every public case, natively and in Docker (Docker unknown ranks below a Docker pass, above a Docker
          failure); among the others, fewest public cases NOT shown to pass natively (failed or unmeasured), then the
          complete one first;
       2. fewest required cases NOT shown to pass (known-feasible cases: public-independent witnesses, regression,
          the registry's regression suite, the scored validation cases): distinct confirmed blocking failures plus
          required inputs without a measured outcome, counted once per solver hash, checker version and canonical
          input (issue 21: a failure replayed twice or recorded under another name counts once; a suspension, a
          record defect, a duplicate alias or a missing result adds no failure); at the same count the complete row
          first, so a solver never gains by losing its worst observation; then the failures on the cases measured for
          every ranked row (a matched replay is preferred);
       3. score Q on the ordinary-validation and adversarial-validation suites (0.70 V + 0.30 A, as fora.selection),
          then the worst scored case and the runtime margin, compared ONLY between rows with the identical, complete
          and sufficiently populated scored set (else the quality claim is withheld: "quality_withheld");
       4. a deterministic final tie break: the full SHA-256.
     It is designated in the registry (fora.registry.set_fallback) with tier "fallback" when it passes every public
     case (natively, and not failing in Docker), with its unresolved failures listed, its ranked row ("rank") and its
     per-case evidence ("evidence", designation_record), and flagged in the manifest of every package that carries it.
     Suspended hashes take part: suspension removes a hash from eligibility and from normal ranking; the fallback tier
     only makes sure something is always submitted.
  3. No solver exists, or none passes the public cases: the coordinator keeps working until its deadline, within a
     reserved window ([fallback] reserve_minutes): an earlier eligible release (rechecked rollback), A2's simple
     constraint-respecting feasible construction from the reviewed formulation (a2.construct, feasibility-first
     contract; repaired with the failing public cases as feedback), and any repaired candidate.
  4. Last resort: the best candidate even though a public case fails, designated with tier "last-resort" and
     flagged loudly. Something is always submitted: a missing answer scores 0 for certain.

The submission builder (fora.submission) follows the same chain from the registry's records alone: incumbent, else
the designation, else rank_records() over every record of the problem (any key), and flags every non-incumbent entry.
A record's row (record_row) reconciles what the registry kept: its C5 evidence, its failure records, its replay and
qualification attachments and the per-case evidence every designation of it persisted (designation_evidence).

CLI (issue 21; the registry is $FORA_REGISTRY, else fora.toml [registry] path, else ../registry-protected):
    python -m fora.fallback counts [SLUG ...]          read only: per record the distinct failures, suspension,
                                                       defects, measured and unmeasured regression cases
    python -m fora.fallback backfill-failures [SLUG ...] --runs DIR [--runs DIR ...] [--dry-run]
                                                       idempotent migration: the failure identity of every failed_by
                                                       entry, and the failed cases paired pins kept only in pin.json
"""

from __future__ import annotations

from fora import feasibility
from fora.types import CHECKER_ERROR, HOST_SLEPT, PUBLIC, REGRESSION, Case, Report

FALLBACK, LAST_RESORT = "fallback", "last-resort"
TIERS = (FALLBACK, LAST_RESORT)
PASS, FAIL, UNMEASURED = "pass", "fail", "unmeasured"  # one case's outcome over every attempt of one row
EVIDENCE_VERSION = 1  # the format of a designation's per-case evidence (designation_record)
# The ranked row's fields a designation keeps ("rank"; fora.registry.set_fallback): the package manifest copies them.
RANK_FIELDS = ("name", "fallback_rank", "public_native", "public_docker", "docker_note", "public_failed",
               "public_unmeasured", "blocking", "blocking_count", "matched_failures", "unknown", "required_unmeasured",
               "incomplete", "Q", "V", "A", "matched_mean", "worst", "margin", "quality_withheld")


def _measured(row) -> bool:
    from fora import selection

    return selection.measured(row)


def _outcome(rows) -> str:
    """One case's outcome over every attempt of one row: a measured failure stays a failure whatever a retry showed
    (issue 05); no measured attempt at all is UNMEASURED (host sleep, an unavailable runner, a checker error)."""
    taken = [r for r in rows if _measured(r)]
    if not taken:
        return UNMEASURED
    return PASS if all(r.ok for r in taken) else FAIL


def _merge(*outcomes: str) -> str:
    """Outcomes of one input from several aliases or records: any failure fails; else any pass passes."""
    return FAIL if FAIL in outcomes else PASS if PASS in outcomes else UNMEASURED


def row_of(name: str, runs: list[Report], cases: list[Case], *, direction: str, profile: dict | None = None,
           known_feasible: set[str] = frozenset(), sealed: set[str] = frozenset(), docker: bool | None = None,
           sha256: str | None = None, minimum: dict | None = None) -> dict:
    """One contender's fallback evidence from measured runs on `cases` (any kinds; `runs`: every attempt, so a retry
    never erases a measured failure). `docker`: True when its public cases passed in the official image, False when
    one failed there, None when not replayed. `minimum`: {"ordinary": n, "adversarial": m}, the scored cases a quality
    claim needs (the configured [selection] minimums); fewer: insufficient evidence, Q withheld.

    Plan task 5 (matched evidence): "unknown" counts the required inputs (known feasible, not public; once per canonical
    input) without a measured outcome, "required_unmeasured" names them and "incomplete" names every case of the
    ranking without one (sealed names become a count): disclosed, ranked as not shown to pass (sort_key), never a
    failure. Q, V, A, the worst case and the margin are withheld ("quality_withheld") unless every scored case of the
    plan was measured completely. "outcomes" (every non-public, non-sealed case: input, outcome, statuses),
    "sealed_outcomes" (counts) and "public_results" are the per-case evidence a designation persists."""
    from fora import selection

    sealed = set(sealed)
    by_case = selection.rows_by_case(runs)
    meta = {c.name: c for c in cases}
    outcome = {n: _outcome(by_case.get(n, [])) for n in meta}
    public = [c.name for c in cases if c.kind == PUBLIC]
    failed_public = sorted(n for n in public if outcome[n] == FAIL)
    unmeasured_public = sorted(n for n in public if outcome[n] == UNMEASURED)
    required = {n for n in (selection.required_feasible(cases) | set(known_feasible)) if n in meta} - set(public)
    required -= {n for n in required if feasibility.advisory(meta[n])}  # disclosed, never ranked before quality
    blocking = set(selection.feasibility_failures(runs, cases, known_feasible=required, direction=direction))
    blocking |= {n for n, rows in by_case.items() if n in required and any(_measured(r) and not r.ok for r in rows)}
    for n in blocking:  # an accepted answer with empty decisions far below a known witness fails too (fora.feasibility)
        outcome[n] = FAIL
    groups: dict[tuple, list[str]] = {}  # issue 21: one input, however many names it was measured under
    for n in sorted(required):
        groups.setdefault(_input_identity(meta[n], n), []).append(n)
    state = {ident: _merge(*(outcome[n] for n in names)) for ident, names in groups.items()}
    unknown = sorted(names[0] for ident, names in groups.items() if state[ident] == UNMEASURED)
    blocking = sorted(blocking)
    profile = profile or {}
    quality = {k: profile.get(k) for k in ("V", "A", "worst", "margin")} | {
        "Q": profile.get("Q") if profile.get("weights_applied") else None}
    withheld = _withheld(profile, minimum, sealed)
    if withheld:
        quality = dict.fromkeys(quality)
    out = {"name": name, "sha256": sha256, "public": len(public), "public_native": bool(public) and not failed_public
           and not unmeasured_public, "public_docker": docker, "public_failed": failed_public,
           "public_unmeasured": unmeasured_public, "public_results": {n: outcome[n] for n in public},
           "blocking": selection.alias(blocking, sealed),
           "blocking_count": sum(1 for s in state.values() if s == FAIL),
           "blocking_regression": len({ident for ident, names in groups.items() if state[ident] == FAIL
                                       and any(meta[n].kind == REGRESSION for n in names)}),
           "unknown": len(unknown), "required_unmeasured": selection.alias(unknown, sealed),
           "incomplete": selection.alias(sorted(n for n in meta if outcome[n] == UNMEASURED), sealed),
           "outcomes": [{"case": n, "kind": meta[n].kind, "required": n in required,
                         "input": _identity_text(_input_identity(meta[n], n)) if n in required else None,
                         "outcome": outcome[n], "statuses": sorted({str(r.status) for r in by_case.get(n, [])})}
                        for n in sorted(meta) if n not in sealed and meta[n].kind != PUBLIC],
           "sealed_outcomes": {"cases": sum(1 for n in meta if n in sealed),
                               "fail": sum(1 for n in meta if n in sealed and outcome[n] == FAIL),
                               "unmeasured": sum(1 for n in meta if n in sealed and outcome[n] == UNMEASURED)},
           **quality, "quality_withheld": withheld}
    if "matched_mean" in profile:
        out.update(matched_mean=None if withheld else profile["matched_mean"])
    out["tier"] = tier_of(out)
    out["unresolved"] = unresolved(out)
    return out


def _withheld(profile: dict, minimum: dict | None, sealed: set[str]) -> str | None:
    """Why the comparative quality claim of a profile is withheld (None: comparable): a scored case of the plan
    without a complete measurement (matched attempts, every round), or fewer scored cases than `minimum`."""
    from fora import selection

    per_case = profile.get("per_case") or {}
    if not per_case:
        return None  # no scored case at all: nothing to compare, nothing claimed
    missing = sorted(n for n, e in per_case.items() if "score" not in e or e.get("unmeasured"))
    if missing:
        return (f"incomplete scored evidence: no complete measurement of {selection.alias(missing, sealed)} after the "
                "retries; the comparative quality claim is withheld (never a mean over fewer cases)")
    counts = {g: sum(1 for e in per_case.values() if e.get("group") == g)
              for g in (selection.ORDINARY, selection.ADVERSARIAL)}
    need = {g: int((minimum or {}).get(g) or 0) for g in counts}
    if any(counts[g] < need[g] for g in counts):
        return (f"insufficient evidence: {counts[selection.ORDINARY]} ordinary and {counts[selection.ADVERSARIAL]} "
                f"adversarial scored case(s), at least {need[selection.ORDINARY]} and {need[selection.ADVERSARIAL]} "
                "required for a quality comparison")
    return None


def _input_identity(case: Case | None, name: str) -> tuple[str, str]:
    """The canonical input of a case measured in a run (fora.suites.hashes: file name and key order ignored), else
    its name: a kit case and a registry case with the same content are one failure."""
    from fora import suites

    found = suites.hashes(case.path) if case is not None and case.path else None
    return ("input", found[0]) if found else ("name", name)


def _identity_text(ident: tuple[str, str]) -> str | None:
    """The canonical input hash a designation persists (None when the case was identified by its name only)."""
    return ident[1] if ident[0] == "input" else None


def tier_of(row: dict) -> str:
    """"fallback" when every public case passes natively and Docker did not fail them; else "last-resort"."""
    return FALLBACK if row.get("public_native") and row.get("public_docker") is not False else LAST_RESORT


def _count(value) -> int:
    return len(value) if isinstance(value, (list, tuple, set, dict)) else int(value or 0)


def unknown_of(row: dict) -> int:
    """Required inputs without a measured outcome: "unknown", else the length of "required_unmeasured" or (records
    before plan task 5) "regression_unmeasured"."""
    if isinstance(row.get("unknown"), int) and not isinstance(row.get("unknown"), bool):
        return int(row["unknown"])
    return _count(row.get("required_unmeasured") or row.get("regression_unmeasured"))


def sort_key(row: dict) -> tuple:
    """Larger is better (module docstring, criteria 1-3; rank() adds the deterministic SHA-256 tie break).

    Criterion 1: public natively and in Docker; then the public cases not shown to pass natively (failed or
    unmeasured), fewest first, the complete row first at the same count. Criterion 2: the required cases not shown to
    pass (distinct blocking failures plus required inputs without a measured outcome), fewest first, the complete row
    first at the same count, then the distinct failures on the cases measured for every ranked row
    ("matched_failures"; rank_records). A missing observation therefore never ranks above the failure it might have
    been: a solver never benefits from dropping its worst observation. Criterion 3: Q, worst case, margin, only for a
    row whose quality claim stands (complete, identical, sufficiently populated scored set; see "quality_withheld")."""
    native = bool(row.get("public_native"))
    docker = row.get("public_docker")
    public = 2 if native and docker is True else 1 if native and docker is None else 0
    public_failed, public_unknown = _count(row.get("public_failed")), _count(row.get("public_unmeasured"))
    blocking = int(row.get("blocking_count") or 0)
    unknown = unknown_of(row)
    matched = row.get("matched_failures")
    q = row.get("Q")
    compared = isinstance(q, (int, float)) and not isinstance(q, bool) and not row.get("quality_withheld")
    quality = row["matched_mean"] if row.get("matched_mean") is not None else q
    return (public, -(public_failed + public_unknown), -public_unknown, -(blocking + unknown), -unknown,
            -(blocking if matched is None else int(matched)),
            1 if compared else 0, float(quality) if compared else 0.0,
            float(row.get("worst") or 0.0) if compared else 0.0, float(row.get("margin") or 0.0) if compared else 0.0)


def rank(rows: list[dict]) -> list[dict]:
    """Rows best first (sort_key; equal keys by full SHA-256, then name: the deterministic final tie break), each with
    its "tier", "unresolved" failures and "fallback_rank" (1 = chosen)."""
    ordered = sorted(rows, key=lambda r: (str(r.get("sha256") or ""), str(r.get("name") or "")))
    ordered = sorted(ordered, key=sort_key, reverse=True)  # stable: equal keys keep the SHA-256 order
    out = []
    for k, row in enumerate(ordered, 1):
        row = dict(row)
        row["tier"] = tier_of(row)
        row["unresolved"] = unresolved(row)
        row["fallback_rank"] = k
        out.append(row)
    return out


def unresolved(row: dict) -> list[str]:
    """The failures and gaps a fallback carries, for the registry and the manifest."""
    out = []
    if row.get("public_failed"):
        out.append(f"fails public case(s) {row['public_failed']}")
    if row.get("public_unmeasured"):
        out.append(f"public case(s) not measured {row['public_unmeasured']}")
    if row.get("public_docker") is False:
        out.append("fails a public case in the official Docker image")
    elif row.get("public_docker") is None:
        out.append("no Docker replay of its public cases" + (f" ({row['docker_note']})" if row.get("docker_note")
                                                               else ""))
    if row.get("blocking_count"):
        out.append(f"{row['blocking_count']} blocking feasibility failure(s): {row.get('blocking')}")
    listed = set(row.get("regression_unmeasured") or [])
    missing = [n for n in row.get("required_unmeasured") or [] if n not in listed]
    if missing:  # plan task 5: disclosed, never counted as a failure, ranked as not shown to pass
        out.append(f"{len(missing)} required case(s) without a measured outcome after the retries (not counted as "
                   f"failures): {missing}")
    if row.get("quality_withheld"):
        out.append(f"quality not compared: {row['quality_withheld']}")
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


def evidence_signature(cases: list[Case], settings: dict) -> str:
    """Identity of the inputs, limits, witnesses, references, checker and measurement settings.
    Rows of one fallback ranking share it."""
    import hashlib
    import json

    from fora import required, suites

    listed = []
    for c in cases:
        found = suites.hashes(c.path) if c.path else None
        listed.append([c.name, c.kind, c.reference, found[0] if found else None, required.frozen(c)])
    return hashlib.sha256(json.dumps({"cases": listed, "settings": settings}, sort_keys=True,
                                     default=str).encode()).hexdigest()


def gate_signature(cases: list[Case], policy, protocol: str) -> str:
    """Public and required cases that must still match when a comparison supplies a fallback ranking."""
    gates = [c for c in cases if c.kind == PUBLIC or
             (c.kind == REGRESSION and (c.expected or {}).get("feasible") is not False)]
    return evidence_signature(sorted(gates, key=lambda c: c.name), {"policy": policy.record(), "protocol": protocol})


def from_decision(decision: dict, cases: list[Case], *, direction: str, known_feasible: set[str] = frozenset(),
                  sealed: set[str] = frozenset(), shas: dict[str, str] | None = None,
                  signature: str | None = None, gates: str | None = None) -> list[dict]:
    """The fallback ranking of a fora.selection.head_to_head decision's contenders (every one that ran, a suspended
    incumbent included). `signature`: the decision's evidence_signature, kept on every row (fora.coordinator chain
    reuses the ranking only when every pool member carries the same one)."""
    runs, profiles = decision.get("runs") or {}, decision.get("profiles") or {}
    rows = [row_of(n, runs[n], cases, direction=direction, profile=profiles.get(n), known_feasible=known_feasible,
                   sealed=sealed, sha256=(shas or {}).get(n)) | {"evidence_signature": signature,
                                                               "gate_signature": gates} for n in runs]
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
        if f.get("source") and not group.get("source"):
            group["source"] = f["source"]
    return sorted(groups.values(), key=lambda g: (str(g["name"]), str(g["canonical"]), str(g["checker"])))


def _failure_text(failure: dict) -> str:
    other = [c for c in failure.get("cases") or [] if c != failure.get("name")]
    lead = {"designation": "failed required case", "sealed": "failed"}.get(failure.get("source"),
                                                                         "failed restored regression case")
    return (f"{lead} {failure.get('name')}" + (f" (recorded as {', '.join(map(str, other))})" if other else ""))[:200]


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


def designation_record(row: dict, *, checker: str | None, extra: dict | None = None) -> dict:
    """The per-case evidence a designation persists for its hash (plan task 5; fora.registry.set_fallback(evidence=)):
    the actual native public results and Docker status, every non-public, non-sealed case's input, outcome and
    statuses, the sealed cases as counts, the distinct blockers, the unknowns, the incomplete cases, the quality (or
    why it was withheld) and the measurement's evidence_signature. `extra`: the caller's ranking context (the pool's
    accounting, the ranking's size). record_row reads it back (designation_evidence)."""
    import time

    return {"version": EVIDENCE_VERSION, "sha256": row.get("sha256"), "checker": checker, "time": round(time.time(), 3),
            "signature": row.get("evidence_signature"),
            "public": dict(row.get("public_results") or {}),
            "docker": {"status": row.get("public_docker"), "note": row.get("docker_note")},
            "cases": [dict(c) for c in row.get("outcomes") or []],
            "sealed": dict(row.get("sealed_outcomes") or {"cases": 0, "fail": 0, "unmeasured": 0}),
            "blocking": list(row.get("blocking") or []), "blocking_count": int(row.get("blocking_count") or 0),
            "unknown": unknown_of(row), "required_unmeasured": list(row.get("required_unmeasured") or []),
            "incomplete": list(row.get("incomplete") or []),
            "quality": {k: row[k] for k in ("Q", "V", "A", "matched_mean", "worst", "margin") if k in row}
            | {"withheld": row.get("quality_withheld")}} | (extra or {})


def designation_evidence(settings, key: dict, sha: str) -> list[dict]:
    """Every per-case evidence a designation of these bytes persisted under this key (designation_record), oldest
    first: the record's "fallback" attachments and the active designation. Only evidence of these bytes judged by the
    key's checker matches."""
    from fora import registry

    found: list[dict] = []
    for path in sorted((registry.record_dir(settings, key, sha) / "attachments").glob("*-fallback.json")):
        evidence = _json(path).get("evidence")
        if isinstance(evidence, dict) and evidence not in found:
            found.append(evidence)
    current = registry.fallback(settings, key) or {}
    if current.get("sha256") == sha and isinstance(current.get("evidence"), dict) and current["evidence"] not in found:
        found.append(current["evidence"])
    found = [e for e in found if e.get("sha256") in (None, sha) and e.get("checker") in (None, key.get("checker"))]
    return sorted(found, key=lambda e: float(e.get("time") or 0.0))


def _reconcile(settings, key: dict, rows: list[dict], found: list[dict], measured: set[str],
               evidence: list[dict]) -> tuple[dict, list[dict]]:
    """The inputs a record has (or lacks) an outcome on: every current regression row (its canonical input) and every
    required input a designation's evidence measured, matched to a row by canonical input only (by name only when
    the evidence names no input), merged (a failure anywhere stays one); plus the failures that
    evidence adds to the failure records (fora.registry.failures). Returns ({identity: {"name", "outcome", "row"}},
    failures). The sealed cases of a designation's ranking become numbered inputs of that ranking (never named)."""
    from fora import registry

    home = registry.home(settings, key)
    failed = {f.get("name") for f in found}
    ident = {r["name"]: registry._row_identity(home, r) for r in rows if r.get("name")}
    alias: dict[str, str] = {}
    for row in rows:
        for name in (row.get("name"), row.get("source"), *(row.get("aliases") or [])):
            if name and row.get("name"):
                alias.setdefault(str(name), row["name"])
    by_input = {i: n for n, i in ident.items()}
    inputs = {ident[n]: {"name": n, "row": True,
                         "outcome": FAIL if n in failed else PASS if n in measured else UNMEASURED} for n in ident}
    extra: list[dict] = []
    for evidence in evidence:
        checker = evidence.get("checker") or key.get("checker")
        for case in evidence.get("cases") or []:
            if not isinstance(case, dict) or not case.get("required") or not case.get("case"):
                continue
            # by its canonical input when the evidence names one: a case of other content under a row's name is
            # another input (the review of plan task 5); by name only for legacy evidence without an input digest
            name = by_input.get(case["input"]) if case.get("input") else alias.get(str(case["case"]))
            identity = ident[name] if name else (case.get("input") or f"name:{case['case']}")
            entry = inputs.setdefault(identity, {"name": name or str(case["case"]), "row": bool(name),
                                                 "outcome": UNMEASURED})
            entry["outcome"] = _merge(entry["outcome"], str(case.get("outcome") or UNMEASURED))
            if case.get("outcome") == FAIL:
                extra.append({"name": entry["name"], "case": case["case"], "canonical": identity, "checker": checker,
                              "source": "row" if name else "designation"})
        sealed = evidence.get("sealed") or {}
        tag = evidence.get("signature") or evidence.get("time")
        fails, gaps = int(sealed.get("fail") or 0), int(sealed.get("unmeasured") or 0)
        for k in range(int(sealed.get("cases") or 0)):
            outcome = FAIL if k < fails else UNMEASURED if k < fails + gaps else PASS
            identity = f"sealed:{tag}:{k}"
            inputs[identity] = {"name": "a sealed case", "row": False, "outcome": outcome}
            if outcome == FAIL:
                extra.append({"name": "a sealed case", "case": identity, "canonical": identity, "checker": checker,
                              "source": "sealed"})
    return inputs, extra


def public_names(settings, key: dict) -> list[str]:
    """The public cases of a key's problem: the problem's own (from the data folder, when it holds the same
    specification), together with every public case any record of the key has a result on (its C5 record, its
    designations' evidence). Empty when nothing names one."""
    from fora import registry

    names: set[str] = set()
    try:
        problem = registry._problem(settings.data_dir, key["problem"])
        if problem is not None and registry.spec_digest(problem) == key.get("spec"):
            names |= {c.name for c in problem.public}
    except Exception:  # noqa: BLE001 - the recorded names below still count
        pass
    for sha in registry.records(settings, key):
        public = _json(registry.record_dir(settings, key, sha) / "evidence" / "release.json").get("public")
        names |= set(public) if isinstance(public, dict) else set()
        for evidence in designation_evidence(settings, key, sha):
            names |= set(evidence.get("public") or {})
    return sorted(names)


def record_row(settings, key: dict, sha: str, *, public: list[str] | None = None) -> dict:
    """A recorded hash's fallback evidence from what the registry kept (no run): its C5 record's public results and
    Docker status, else the public results and Docker status its designations persisted; its distinct recorded
    failures; its recorded defects and attachments (suspension, post-release checks, replays); the per-case evidence
    of every designation of these bytes (plan task 5: a reread reproduces the designation's public status, distinct
    blockers and unknowns; an input stays unknown only where nothing measured it).

    Issue 21: "blocking_count" is the number of DISTINCT confirmed failures of these bytes (one per checker version
    and canonical input, however often or under whatever name it was recorded) on the key's CURRENT regression rows
    and on the required inputs its designations measured; "blocking" one line per failure, "failures" the
    identities. Tracked apart and never counted: "suspended" (the suspension's reason, or None), "defects"
    (record.json defects), "regression_measured" / "regression_unmeasured" (current regression rows with / without a
    recorded outcome for these bytes); "unknown" counts every input without one. Recorded selection scores come from
    different comparisons: kept as "recorded_scores", never compared (Q withheld).

    Every public case of the problem (`public`, else public_names) that nothing measured for these bytes is listed in
    "public_unmeasured" (not shown to pass, sort_key criterion 1): a record never run on two public cases counts two,
    never one placeholder (the review of plan task 5). Only when no public case is known at all does the placeholder
    "(no recorded public run)" stand for them, the same for every record of the key."""
    from fora import registry

    entry = registry.record(settings, key, sha) or {}
    folder = registry.record_dir(settings, key, sha)
    c5 = _json(folder / "evidence" / "release.json")
    replay = _json(folder / "evidence" / "docker.json")
    docker = (c5.get("docker") or {}).get("status") or replay.get("status")
    results = c5.get("public") if isinstance(c5.get("public"), dict) else {}
    outcomes = {n: UNMEASURED if v in (HOST_SLEPT, CHECKER_ERROR) else
                PASS if isinstance(v, (int, float)) and not isinstance(v, bool) else FAIL for n, v in results.items()}
    evidence = designation_evidence(settings, key, sha)
    docker_status = True if docker == "pass" else False if docker in ("fail", "failed", "block") else None
    docker_note = None
    # A C5 pass can predate a suspension. Reconcile all matching observations per case, even with a C5 record.
    for e in evidence:
        for name, outcome in (e.get("public") or {}).items():
            outcomes[name] = _merge(outcomes.get(name, UNMEASURED), str(outcome))
    names = sorted(set(public_names(settings, key) if public is None else public) | set(outcomes))
    failed = sorted(n for n in names if outcomes.get(n) == FAIL)
    unmeasured_public = (sorted(n for n in names if outcomes.get(n, UNMEASURED) == UNMEASURED) if names
                         else ["(no recorded public run)"])
    public = names
    if isinstance(replay.get("report"), dict):
        # C5's aggregate Docker verdict includes final and regression cases. Use the public rows when available.
        try:
            measured = [r for r in Report.from_dict(replay["report"]).of(PUBLIC) if _measured(r)]
            passed = {r.case for r in measured if r.ok}
            docker_status = False if any(not r.ok for r in measured) else (True if names and passed >= set(names) else None)
        except (KeyError, TypeError, ValueError):
            docker_status = None
    if evidence:
        statuses = [docker_status] + [(e.get("docker") or {}).get("status") for e in evidence]
        docker_status = False if False in statuses else True if True in statuses else None
        docker_note = next((str((e.get("docker") or {}).get("note")) for e in reversed(evidence)
                            if (e.get("docker") or {}).get("note")), None) if docker_status is None else None
    view = registry.view(settings, key)
    rows = registry.regression_rows(settings, key)
    found = registry.failures(settings, key, sha)
    measured = _regression_outcomes(folder, sha, rows, found)
    inputs, extra = _reconcile(settings, key, rows, found, measured, evidence)
    distinct = distinct_failures(found + extra)
    suspended = view["suspended"].get(sha) if sha in view["suspended"] else None
    scores = ((entry.get("info") or {}).get("scores") or {}).get("selection") or {}
    regression = {v["name"]: v["outcome"] for v in inputs.values() if v["row"]}
    row = {"name": sha[:12], "sha256": sha, "public": len(public),
           "public_native": bool(public) and not failed and not unmeasured_public,
           "public_docker": docker_status, "docker_note": docker_note,
           "public_failed": failed, "public_unmeasured": unmeasured_public,
           "blocking": [_failure_text(f) for f in distinct], "blocking_count": len(distinct), "failures": distinct,
           "suspended": (str((suspended or {}).get("why") or "no reason recorded") if sha in view["suspended"]
                         else None),
           "defects": [_defect_text(d) for d in entry.get("defects") or []],
           "regression_measured": sorted(n for n, v in regression.items() if v != UNMEASURED),
           "regression_unmeasured": sorted(n for n, v in regression.items() if v == UNMEASURED),
           "inputs": inputs, "unknown": sum(1 for v in inputs.values() if v["outcome"] == UNMEASURED),
           "required_unmeasured": sorted({v["name"] for v in inputs.values() if v["outcome"] == UNMEASURED}),
           "designations": len(evidence),
           "Q": None, "worst": None, "margin": None,
           "recorded_scores": {k: scores.get(k) for k in ("Q", "worst", "margin")} if isinstance(scores, dict) else {},
           "quality_withheld": "recorded scores come from different comparisons (different scored sets): not compared"
           if isinstance(scores, dict) and scores.get("Q") is not None else None,
           "notes": ["ranked from recorded evidence only (no fresh run)"]}
    row["tier"] = tier_of(row)
    row["unresolved"] = unresolved(row)
    return row


def matched(rows: list[dict], slug: str = "SLUG") -> list[dict]:
    """Records compared on matched evidence (issue 21, plan task 5). The comparison set is every input ANY ranked
    record has an outcome on (its "inputs": current regression rows, the inputs its designations measured): a record
    without an outcome on one of them has it "unknown" (ranked as not shown to pass, never a failure), so a record
    never ranks above another by having been measured on fewer cases. When the measured sets differ, each row's
    "matched_failures" counts only its distinct failures on the inputs measured for EVERY row, and every row notes
    that a matched replay is preferred; otherwise "matched_failures" = "blocking_count"."""
    if not rows:
        return []
    names = {i: v["name"] for r in rows for i, v in (r.get("inputs") or {}).items()}
    universe = set(names)
    sets = [frozenset(i for i, v in (r.get("inputs") or {}).items() if v["outcome"] != UNMEASURED) for r in rows]
    out = []
    for row, mine in zip(rows, sets):
        missing = sorted(universe - mine)
        out.append(row | {"unknown": len(missing), "required_unmeasured": sorted({names[i] for i in missing})})
    if len(set(sets)) <= 1:
        return [r | {"matched_failures": int(r.get("blocking_count") or 0)} for r in out]
    common = frozenset.intersection(*sets)
    note = (f"the records cover different test sets ({len(common)} input(s) measured for every ranked solver; an "
            "input another record measured counts as not shown to pass): a matched replay (`python -m fora.failures "
            f"replay {slug} --out DIR`, the coordinator's fallback ranking) is preferred")
    return [r | {"matched_failures": sum(1 for f in r.get("failures") or [] if f.get("canonical") in common),
                 "notes": [*(r.get("notes") or []), note]} for r in out]


def rank_records(settings, key: dict) -> list[dict]:
    """Every record of a key ranked by the fallback criteria from recorded evidence (best first)."""
    from fora import registry

    names = public_names(settings, key)
    return rank(matched([record_row(settings, key, sha, public=names) for sha in registry.records(settings, key)],
                        key["problem"]))


def designate(settings, key: dict, row: dict, *, why: str, actor: str = "coordinator",
              evidence: dict | None = None, expected: str | None = None, serial: int | None = None) -> dict:
    """Make a ranked row the registry's fallback (its bytes must be recorded): its tier, unresolved failures, its
    ranked row ("rank": RANK_FIELDS) and its per-case evidence (`evidence`, else designation_record(row)).
    `expected`, `serial`: the registry token and designation serial the ranking saw (registry.set_fallback; task 6:
    Conflict when either moved)."""
    from fora import changes, registry

    return registry.set_fallback(settings, key, row["sha256"], tier=row.get("tier") or tier_of(row), why=why,
                                 unresolved=[*(row.get("unresolved") or unresolved(row)),
                                             *changes.fallback_label(settings, key, row["sha256"])],
                                 rank={k: row.get(k) for k in RANK_FIELDS},
                                 evidence=evidence if evidence is not None
                                 else designation_record(row, checker=key.get("checker")),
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
                                            "matched_failures", "unknown", "blocking", "suspended", "defects",
                                            "regression_measured", "regression_unmeasured", "designations")}
                   | {"old_recorded_blockers": _old_count(registry.record(settings, key, sha) or {},
                                                          registry.failures(settings, key, sha),
                                                          sha in view["suspended"])})
    return {"problem": key["problem"], "key_id": registry.key_id(key), "records": out}


def main(argv=None, *, settings=None) -> None:
    """python -m fora.fallback backfill-failures [SLUG ...] --runs DIR [--runs DIR ...] [--dry-run]
       python -m fora.fallback counts [SLUG ...]
    The registry is fora.registry.location ($FORA_REGISTRY, else fora.toml [registry] path, else ../registry-protected)."""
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
