"""Dispositions of archived solvers (issue 03): ONE recorded disposition per archived hash, with its evidence or the
reason it waits, the run and decision that establish it and its authorship. Standard library only.

The archived hashes of a problem are every row of each key folder's candidates.json (registry.keys: every key of the
slug) and every inventory row with disposition "excluded" (it never got a candidate entry). Each gets the FIRST of:

    suspended   the registry suspended it (why, the witnesses, its recorded failures)
    published   a comparison win and C5 published it (it is eligible now: no longer only an archive)
    qualified   registry.qualify admitted it to comparisons (time, why, the recheck)
    compared    a comparison measured it: a decision in a run's state.json lists its hash among the contenders it
                measured (_measured: a decision that held before running anything measured none), or the
                comparison settled it "measured only" / "not qualified" (coordinator._Run.settle_archived)
    excluded    a recorded failure on the current regression suite, unreadable stored bytes, the exclusion of a paired
                run (coordinator.archived_versions), or the inventory's exclusion reason
    deferred    the budget's explicit deferral (DEFERRED_FILE in the key folder), else a paired run that dropped it by
                the declared reduction (final/paired.json "reductions"), that did not measure it, or that reserved it
                (budget.json "contenders"."historical_hashes") and recorded no common comparison including it; else
                NEVER_OFFERED (run None)

Each row also carries its ROUTE to a comparison now (plan task 9, route(): eligible, qualified, awaiting,
diagnostic-only, suspended, ineligible), the separation the paired rotation plans by (fora.paired.historical_routes):
an archive whose authorship stays unknown is diagnostic-only (measured only, never qualified, never a reserved slot);
recover() recovers missing authorship from original evidence before a slot is given.

Run records come from evidence roots (worktrees, only read): ROOT/runs/<slug>/<run>/{budget.json, state.json,
final/state.json, final/paired.json, <track>/state.json} and ROOT/state/releases/<slug>/ledger.json.

Authorship: the registry's record of the bytes (registry.authorship, an authorship attachment,
coordinator.recorded_authors), else RECOVERED from original evidence: the inventory's sightings (a ledger version's
review bindings and its run's author calls; an archive manifest that names the solver's source folder:
registry._archive_authorship) and the ledgers under the evidence roots that name the hash with a run
(registry.authorship_from_run). Otherwise "unknown", with what was searched and why it establishes nothing.

Portal scores are never read, recorded, ordered or batched on here (rows are ordered by problem, key and hash).

Recording (`python -m fora.registry dispositions --record`) is a migration: <key>/dispositions.json ({sha: row}, under
the key's lock), a history event per changed row, and authorship recovered from original evidence attached to the
immutable record (registry._ensure_authorship). Idempotent: a repeated run changes no byte. `--dry-run` prints what
`--record` would write and attach and writes nothing. Eligibility, candidates.json, the generation and the token are
never touched.
"""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from pathlib import Path

from fora import registry

DISPOSITIONS = "dispositions.json"  # <registry>/<slug>/<key id>/dispositions.json: {sha256: row}
DEFERRED_FILE = "deferred.json"  # the paired budget's explicit deferrals (issue 13), read tolerantly (read_deferred)
ORDER = ("suspended", "published", "qualified", "compared", "excluded", "deferred")
NEVER_OFFERED = "not yet offered to a comparison: awaits a bounded batch (issue 13)"
VOLATILE = ("recorded", "previous")  # row fields that never count as a change
COMPARED_OUTCOMES = ("measured only", "not qualified", "qualified", "suspended")
_HEX = re.compile(r"^[0-9a-f]{64}$")


def _read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _cut(text, n: int = 600) -> str:
    text = str(text or "")
    return text if len(text) <= n else text[:n - 3] + "..."


# ---------------------------------------------------------------------------------------------- deferrals


def read_deferred(data) -> dict[str, dict]:
    """{sha: {"reason", "run"}} from the budget's deferral record in any of its shapes: {sha: {...}},
    {"hashes" | "deferred": {sha: {...}}}, {"hashes" | "deferred": [{"sha256", ...}]} or [{"sha256", ...}]; the reason
    is "reason" (else "why"), the run "run" (both None when absent)."""
    if isinstance(data, dict):
        inner = next((data[k] for k in ("hashes", "deferred") if k in data), None)
        if inner is not None:
            data = inner
    rows: list[tuple[str, dict]] = []
    if isinstance(data, dict):
        rows = [(str(s), v if isinstance(v, dict) else {}) for s, v in data.items() if _HEX.match(str(s))]
    elif isinstance(data, list):
        rows = [(str(v.get("sha256")), v) for v in data if isinstance(v, dict) and v.get("sha256")]
    return {sha: {"reason": v.get("reason") or v.get("why"), "run": v.get("run")} for sha, v in rows}


# ---------------------------------------------------------------------------------------------- run evidence


def _measured(decision: dict) -> list[str]:
    """The hashes a recorded decision MEASURED: its "measured" list (paired runs), else the contenders it scored
    ("scores" is empty when it held before running anything), else (older records) every contender it lists."""
    if isinstance(decision.get("measured"), list):
        return [str(s) for s in decision["measured"]]
    listed = [str(s) for s in decision.get("contenders") or []]
    if isinstance(decision.get("scores"), dict):
        return [s for s in listed if s in decision["scores"]]
    return listed


def _roots(evidence) -> list[Path]:
    out: list[Path] = []
    for raw in evidence or ():
        path = Path(raw).expanduser().resolve()
        if path.is_dir() and path not in out:
            out.append(path)
    return out


def _index(roots: list[Path], slug: str) -> dict:
    """What the evidence roots' runs and ledgers say about the problem's hashes, by full hash (reductions by the
    12-character prefix their contender names carry)."""
    idx = {"decisions": {}, "settled": {}, "budgets": {}, "reductions": {}, "excluded": {}, "ledgers": []}
    seen_decisions: set = set()
    seen_settled: set = set()
    for root in roots:
        ledger = root / "state" / "releases" / slug / "ledger.json"
        if ledger.is_file():
            idx["ledgers"].append(ledger)
        folder = root / "runs" / slug
        if not folder.is_dir():
            continue
        for run_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
            label = f"{slug}/{run_dir.name}"
            states = [p for p in (run_dir / "state.json", *sorted(run_dir.glob("*/state.json"))) if p.is_file()]
            budget = _read(run_dir / "budget.json", None)
            paired = _read(run_dir / "final" / "paired.json", None)
            if not states and budget is None and paired is None:
                continue
            decided: set[str] = set()
            for path in states:
                state = _read(path, {}) or {}
                if not isinstance(state, dict):
                    continue
                for d in state.get("decisions") or []:
                    if not isinstance(d, dict):
                        continue
                    row = {"id": d.get("id"), "kind": d.get("kind"), "outcome": d.get("outcome"),
                           "time": d.get("time"), "run": d.get("run") or label}
                    for sha in _measured(d):
                        decided.add(sha)
                        if (sha, row["id"], row["run"]) not in seen_decisions:
                            seen_decisions.add((sha, row["id"], row["run"]))
                            idx["decisions"].setdefault(sha, []).append(row)
                for r in state.get("archived") or []:
                    if isinstance(r, dict) and r.get("sha256") and r.get("outcome"):
                        _settle(idx, seen_settled, r, label)
            if isinstance(paired, dict):
                names = {h.get("name"): h.get("sha256") for h in paired.get("historical") or []
                         if isinstance(h, dict) and h.get("name") and h.get("sha256")}
                for r in paired.get("archived") or []:
                    if not isinstance(r, dict) or not r.get("sha256"):
                        continue
                    if r.get("excluded"):
                        idx["excluded"].setdefault(r["sha256"], []).append({"run": label, "why": r["excluded"]})
                    elif r.get("outcome"):
                        _settle(idx, seen_settled, r, label)
                for r in paired.get("reductions") or []:
                    name = str((r or {}).get("dropped") or "")
                    prefix = (names.get(name) or name.split("/", 1)[-1])[:12]
                    if prefix:
                        idx["reductions"].setdefault(prefix, []).append({"run": label, "why": r.get("why")})
            if isinstance(budget, dict):
                for sha in (budget.get("contenders") or {}).get("historical_hashes") or []:
                    idx["budgets"].setdefault(sha, []).append({
                        "run": label, "decided": sha in decided, "finalized": isinstance(paired, dict),
                        "where": str(run_dir / "budget.json")})
    return idx


def _settle(idx: dict, seen: set, r: dict, label: str) -> None:
    ident = (r["sha256"], label, r.get("outcome"), str(r.get("why"))[:200])
    if ident in seen:
        return
    seen.add(ident)
    idx["settled"].setdefault(r["sha256"], []).append({"outcome": r.get("outcome"), "why": _cut(r.get("why"), 400),
                                                        "comparison": r.get("comparison"), "run": label})


def _latest(rows: list[dict]) -> dict | None:
    return max(rows, key=lambda r: (float(r.get("time") or 0.0), str(r.get("id")))) if rows else None


# ---------------------------------------------------------------------------------------------- authorship


def _clean(found: dict) -> dict:
    return {k: found.get(k) for k in ("status", "models", "families", "sources")}


def _attached(settings, key: dict, sha: str) -> dict | None:
    """The latest authorship attachment of the record that establishes its authors (attachments never rewrite the
    immutable record; registry.authorship prefers the record's own info, even an "unknown" one)."""
    for path in sorted((registry.record_dir(settings, key, sha) / "attachments").glob("*-authorship.json"),
                       reverse=True):
        found = _read(path, None)
        if isinstance(found, dict) and found.get("status") == "known" and found.get("models"):
            return found
    return None


def _from_ledger(ledger: Path, sha: str, version: str | None) -> tuple[dict | None, str | None]:
    """(authorship, note) from a fora ledger version of these bytes: its review bindings, else the author calls of
    its run (ROOT/runs/<run>, ROOT being the ledger's worktree). (None, None) when the ledger does not name the hash."""
    data = _read(ledger, {}) or {}
    entries = [v for v in data.get("versions") or [] if isinstance(v, dict) and v.get("sha256") == sha
               and (version is None or v.get("version") == version)]
    if not entries:
        return None, None
    notes = []
    for entry in entries:
        folder = ledger.parent / str(entry.get("version"))
        bindings = [folder / n for n in entry.get("reviews") or [] if str(n).endswith(".binding.json")]
        found = registry.authorship_from_bindings(bindings, sha, entry.get("candidate"))
        if found["status"] == "known":
            return found, None
        run = entry.get("run")
        if run:
            run_dir = ledger.parents[3] / "runs" / str(run)
            found = registry.authorship_from_run(run_dir)
            if found["status"] == "known":
                return found, None
            notes.append(f"ledger {ledger} ({entry.get('version')}) names it with run {run}: no review binding states "
                         "its authors and " + ("the run's call records name no author model" if run_dir.is_dir()
                                               else f"the run folder {run_dir} is missing"))
        else:
            notes.append(f"ledger {ledger} ({entry.get('version')}) names it without a run and no review binding "
                         "states its authors")
    return None, "; ".join(notes)


def _from_sighting(row: dict, slug: str, sha: str) -> tuple[dict | None, str]:
    """(authorship, note) from one inventory sighting: a ledger version, else an archive whose manifest names the
    solver's source folder (its call record), else nothing."""
    source = str(row.get("source") or "")
    label = row.get("label") or "a sighting"
    if "#" in source and source.split("#", 1)[0].endswith("ledger.json"):
        path, version = source.split("#", 1)
        found, note = _from_ledger(Path(path), sha, version)
        return found, note or f"{label}: {source}: the ledger no longer names these bytes"
    manifest = row.get("manifest")
    if manifest:
        wanted = registry._manifest_sources(Path(manifest)).get(slug)
        if not wanted:
            return None, (f"{label}: {source}: its manifest {manifest} names no source folder for {slug} (it lists "
                          "hashes only)")
        archives = [Path(manifest).parent]
        if Path(source).name == "solve.py" and len(Path(source).parents) > 2:
            archives.insert(0, Path(source).parents[2])
        for folder in archives:
            found = registry._archive_authorship(folder, wanted)
            if found["status"] == "known":
                return found, ""
        return None, (f"{label}: {source}: its manifest names the source {wanted}, but no call record of that folder "
                      "names an author model")
    return None, f"{label}: {source}: a file with no manifest, ledger or run record"


def authorship(settings, key: dict | None, sha: str, slug: str, sightings: list[dict], idx: dict,
               roots: list[Path]) -> tuple[dict, dict | None]:
    """(the row's authorship, authorship to attach or None). Recorded first (the record, an attachment,
    coordinator.recorded_authors), then recovered from original evidence, else unknown with the reason."""
    recorded = key is not None and registry.record(settings, key, sha) is not None
    searched = []
    if recorded:
        found = registry.authorship(settings, key, sha)
        if found.get("status") == "known" and found.get("models"):
            return _clean(found), None
        found = _attached(settings, key, sha)
        if found:
            return _clean(found), None
        from fora import coordinator

        found = coordinator.recorded_authors(settings, key, sha)
        if found.get("models"):
            return _clean(registry._authorship(found["models"], found["sources"])), None
        searched.append("the registry record (no authorship recorded at import, no review binding, no readable "
                        "author calls of its run)")
    for row in sorted(sightings, key=lambda r: str(r.get("source"))):
        found, note = _from_sighting(row, slug, sha)
        if found:
            return _clean(found), (_clean(found) if recorded else None)
        searched.append(note)
    naming = 0
    for ledger in idx["ledgers"]:
        found, note = _from_ledger(ledger, sha, None)
        if found:
            return _clean(found), (_clean(found) if recorded else None)
        if note:
            naming += 1
            searched.append(note)
    if not naming:
        searched.append(f"{len(idx['ledgers'])} ledger(s) of {slug} under {len(roots)} evidence root(s): none names "
                        "these bytes")
    unknown = _clean(registry._authorship([], []))
    unknown["reason"] = ("searched " + "; ".join(s for s in searched if s) + ". None of it names the models that "
                         "wrote these bytes, so no opposite-family review can be chosen (issue 01): measured only, "
                         "never qualified")
    return unknown, None


def recover(settings, key: dict, shas: list[str], *, evidence=(), apply: bool = False) -> list[dict]:
    """Plan task 9: the authorship of archived records recovered from ORIGINAL evidence before one may take a scarce
    qualification slot (fora.paired.historical_routes): the record (registry.authorship, an attachment,
    coordinator.recorded_authors), else its sightings (inventory rows and provenance.json: a ledger's bindings and its
    run's author calls, an archive manifest's source folder), the ledgers under the evidence roots, else the run that
    generated it when the record names a candidate (fora.lineage). With `apply` the recovered authorship is attached
    (registry._ensure_authorship: an append-only attachment, never a verdict, eligibility or qualification change).
    One row per hash: {"sha256", "status": "known" (already recorded) | "recovered" | "would attach" | "unknown",
    "models", "sources", "why"}."""
    slug = key["problem"]
    roots = _roots(list(evidence or []) or [settings.root])
    idx = None
    rows = []
    for sha in shas:
        if idx is None:
            idx = _index(roots, slug)
        sightings = _unique([r for r in registry.inventory(settings) or []
                             if r.get("problem") == slug and r.get("sha256") == sha]
                            + registry.provenance(settings, key, sha))
        found, attach = authorship(settings, key, sha, slug, sightings, idx, roots)
        if found.get("status") == "known" and not attach:
            rows.append({"sha256": sha, "status": "known", "models": found.get("models"),
                         "sources": found.get("sources"), "why": "authorship recorded"})
            continue
        if not attach:
            info = (registry.record(settings, key, sha) or {}).get("info") or {}
            if info.get("candidate"):
                from fora import lineage

                traced = lineage.lineage_of(settings, slug, sha, info["candidate"], hint=info.get("run"))
                authors = traced.get("authors") or {}
                if authors.get("status") == "known":
                    attach = _clean(registry._authorship(list(authors["models"]),
                                                         [f"lineage: {s}" for s in authors.get("sources") or []]))
        if attach:
            if apply:
                registry._ensure_authorship(settings, key, sha, attach)
            rows.append({"sha256": sha, "status": "recovered" if apply else "would attach",
                         "models": attach.get("models"), "sources": attach.get("sources"),
                         "why": "recovered from original evidence: " + "; ".join(attach.get("sources") or [])})
            continue
        rows.append({"sha256": sha, "status": "unknown", "models": [], "sources": [],
                     "why": _cut(found.get("reason") or "nothing names its authors", 600)})
    return rows


# ---------------------------------------------------------------------------------------------- routes

ROUTES = ("eligible", "qualified", "awaiting", "diagnostic-only", "suspended", "ineligible")
HELD = ("diagnostic-only", "ineligible")  # never a reserved slot of the rotation (fora.paired.historical_routes)
DIAGNOSTIC = ("diagnostic-only: its authorship cannot be established, so no opposite-family review can be chosen: a "
              "comparison can measure it, never qualify it (coordinator.UNKNOWN_AUTHORS)")


def route(settings, key: dict, sha: str, *, authorship: dict | None = None, view: dict | None = None,
          qualified: set | None = None) -> dict:
    """Plan task 9: the ONE route a historical hash of `key` has to a comparison now, {"route", "why"}:
        suspended        the registry suspended it (a repair parent, diagnostic reference or flagged fallback at most)
        eligible         the incumbent or an eligible version (a historical contender without qualification)
        ineligible       never offered: a recorded failure on the current regression suite, no record under the key,
                         unreadable or damaged bytes, not an archived candidate, or a recomposition failing its
                         exact-byte check (registry.verify_recomposition)
        qualified        qualified against the current regression suite (registry.contenders lists it)
        diagnostic-only  awaiting, but its authorship is unknown: measured only, never qualified (never a reserved slot)
        awaiting         an archived candidate awaiting qualification (or requalification) whose authors are known
    `authorship`: the authorship to judge by (a recovered one), else coordinator.recorded_authors. Read only."""
    view = view if view is not None else registry.view(settings, key)
    folder = registry.home(settings, key)
    entry = registry._candidates(folder).get(sha) or {}
    status = entry.get("status")
    if sha in view["suspended"] or status == "suspended":
        info = view["suspended"].get(sha) or entry.get("suspended") or {}
        return {"route": "suspended", "why": _cut(f"suspended: {info.get('why')}", 400)}
    if sha == view["incumbent"] or sha in view["eligible"]:
        return {"route": "eligible", "why": "the eligible incumbent" if sha == view["incumbent"] else
                "an eligible version: a historical contender without qualification"}
    failed = registry.failures(settings, key, sha)
    if failed:
        return {"route": "ineligible", "why": _cut(f"recorded failure(s) on the current regression suite "
                                                   f"{[f['name'] for f in failed]}: it can never qualify", 400)}
    record = registry.record(settings, key, sha)
    if record is None:
        return {"route": "ineligible", "why": "no record of these bytes under this key (an exclusion, or another "
                                              "specification, checker or environment)"}
    try:
        registry.solver_bytes(settings, key, sha)
    except (OSError, registry.Refused) as error:
        return {"route": "ineligible", "why": _cut(f"its stored bytes cannot be read or do not match the hash: "
                                                   f"{type(error).__name__}: {error}", 400)}
    if status not in (registry.AWAITING, registry.QUALIFIED):
        return {"route": "ineligible", "why": f"not an archived candidate ({status or 'a record only'}): no route "
                                              "to a comparison"}
    if (record.get("info") or {}).get("recomposed_from"):
        check = registry.verify_recomposition(settings, key, sha)
        if not check["ok"]:
            return {"route": "ineligible", "why": _cut(f"its recomposition fails the exact-byte check: {check['why']}",
                                                       400)}
    if qualified is None:
        qualified = {s for s, info in registry.contenders(settings, key) if info.get("status") == registry.QUALIFIED}
    if sha in qualified:
        q = entry.get("qualification") or {}
        return {"route": "qualified", "why": _cut(f"qualified against the current regression suite: {q.get('why')}",
                                                  400)}
    if authorship is not None:
        models = authorship.get("models") if authorship.get("status") == "known" else []
    else:
        from fora import coordinator

        models = coordinator.recorded_authors(settings, key, sha).get("models")
    if not models:
        return {"route": "diagnostic-only", "why": DIAGNOSTIC}
    stale = " (qualified against an older regression suite: requalification needed)" if status == "qualified" else ""
    return {"route": "awaiting", "why": f"awaiting qualification in a comparison{stale}; authors {list(models)}"}


# ---------------------------------------------------------------------------------------------- dispositions


def _disposition(settings, key: dict, sha: str, entry: dict, elig: dict, idx: dict,
                 deferred: dict) -> tuple[str, str, dict, str | None]:
    """(disposition, why, evidence, run) of an archived candidate."""
    status = entry.get("status")
    if sha in elig["suspended"] or status == "suspended":
        info = elig["suspended"].get(sha) or entry.get("suspended") or {}
        failed = registry.failures(settings, key, sha)
        witness = [f["name"] for f in failed]
        return "suspended", _cut(f"suspended: {info.get('why')}" + (f" (witnesses {witness})" if witness else "")), {
            "why": _cut(info.get("why")), "time": info.get("time"), "actor": info.get("actor"), "witness": witness,
            "failures": [{k: f.get(k) for k in ("name", "case", "why")} for f in failed]}, None
    if status == "published":
        info = entry.get("published") or {}
        return "published", _cut(f"published after a comparison win and C5: {info.get('why')}"), {
            "time": info.get("time"), "why": _cut(info.get("why")),
            "incumbent": elig.get("incumbent") == sha, "eligible": sha in elig["eligible"]}, None
    if status == registry.QUALIFIED:
        q = entry.get("qualification") or {}
        recheck = q.get("recheck") or {}
        return "qualified", _cut(f"qualified: {q.get('why')} (recheck: {recheck.get('regression')} regression "
                                 f"case(s), {recheck.get('public')} public)"), {
            "time": q.get("time"), "why": _cut(q.get("why")), "actor": q.get("actor"),
            "regression": q.get("regression"), "recheck": recheck}, None
    decision = _latest(idx["decisions"].get(sha) or [])
    settled = [r for r in idx["settled"].get(sha) or [] if r["outcome"] in COMPARED_OUTCOMES]
    if decision or settled:
        last = settled[-1] if settled else None
        why = (f"measured in comparison {decision['id']} ({decision['outcome']})" if decision
               else f"measured in {last['run']}")
        if last:
            why += f"; settled {last['outcome']}: {last['why']}"
        return "compared", _cut(why), {"decision": decision["id"] if decision else None,
                                       "outcome": decision["outcome"] if decision else None,
                                       "settled": settled}, (decision or last)["run"]
    failed = registry.failures(settings, key, sha)
    if failed:
        names = [f["name"] for f in failed]
        return "excluded", _cut(f"recorded failure(s) on the current regression suite {names}: it can never qualify "
                                f"({failed[0].get('why')})"), {
            "source": "regression suite", "failures": [{k: f.get(k) for k in ("name", "case", "why")} for f in failed]}, None
    try:
        registry.solver_bytes(settings, key, sha)
    except (OSError, registry.Refused) as error:
        return "excluded", _cut(f"its stored bytes cannot be read or do not match the hash: {type(error).__name__}: "
                                f"{error}"), {"source": "stored bytes"}, None
    excluded = idx["excluded"].get(sha) or []
    if excluded:
        return "excluded", _cut(excluded[-1]["why"]), {"source": "paired run", "runs": excluded}, excluded[-1]["run"]
    if sha in deferred:
        found = deferred[sha]
        return "deferred", _cut(found.get("reason") or "deferred by the paired budget"), {
            "source": DEFERRED_FILE}, found.get("run")
    reduced = idx["reductions"].get(sha[:12]) or []
    if reduced:
        last = reduced[-1]
        return "deferred", _cut(f"dropped by the declared reduction of the paired run {last['run']} before validation "
                                f"opened: {last['why']}"), {"source": "final/paired.json reductions",
                                                            "runs": reduced}, last["run"]
    unmeasured = [r for r in idx["settled"].get(sha) or [] if r["outcome"] == "not measured"]
    if unmeasured:
        last = unmeasured[-1]
        return "deferred", _cut(f"offered to {last['run']} but not measured: {last['why']}"), {
            "source": "settlement", "settled": unmeasured}, last["run"]
    reserved = [b for b in idx["budgets"].get(sha) or [] if not b["decided"]]
    if reserved:
        last = reserved[-1]
        state = ("the run never reached its common comparison (no final/paired.json)" if not last["finalized"]
                 else "its final/paired.json records no common comparison including it")
        return "deferred", _cut(f"reserved by the paired run {last['run']} (budget.json) but no common comparison "
                                f"including it was recorded: {state}; it stays awaiting qualification"), {
            "source": "budget.json", "runs": list(dict.fromkeys(b["run"] for b in reserved))}, last["run"]
    return "deferred", NEVER_OFFERED, {"source": None}, None


def _sightings(settings, inventory_file) -> list[dict]:
    rows = list(registry.inventory(settings) or [])
    if inventory_file:
        extra = _read(Path(inventory_file), [])
        if isinstance(extra, dict):  # {"rows": [...]} or a list of rows (python -m fora.registry inventory --report)
            extra = extra.get("rows") or []
        rows += [r for r in extra if isinstance(r, dict)] if isinstance(extra, list) else []
    out, seen = [], set()
    for r in rows:
        ident = (r.get("problem"), r.get("sha256"), r.get("source"))
        if r.get("sha256") and ident not in seen:
            seen.add(ident)
            out.append(r)
    return out


def _unique(rows: list[dict]) -> list[dict]:
    """Sightings of one hash (inventory rows and provenance.json entries), once per source."""
    out, seen = [], set()
    for r in rows:
        if r.get("source") not in seen:
            seen.add(r.get("source"))
            out.append(r)
    return out


def _exclusion_key(settings, slug: str, keys: list[dict], rows: list[dict], data_dir) -> tuple[dict | None, str | None]:
    """The key folder an inventory exclusion is recorded in: the one it names, the problem's only key, or the current
    key of the problem data; (None, why) when there is none."""
    by_id = {registry.key_id(k): k for k in keys}
    for r in rows:
        if r.get("key_id") in by_id:
            return by_id[r["key_id"]], None
    if len(keys) == 1:
        return keys[0], None
    if not keys:
        return None, f"no key of {slug} in the registry: reported, not recorded"
    problem = registry._problem(Path(data_dir), slug) if data_dir else None
    if problem is not None:
        settings_key = registry.key_of(problem, settings)
        if registry.key_id(settings_key) in by_id:
            return by_id[registry.key_id(settings_key)], None
    return None, f"{len(keys)} keys of {slug} and no current problem data to choose one: reported, not recorded"


def collect(settings, slugs=None, *, evidence=(), inventory=None, data_dir=None) -> list[dict]:
    """One row per archived hash (read only): {"problem", "key_id", "sha256", "status", "label", "disposition",
    "why", "evidence", "run", "decision", "authorship"} plus "_key" (where it is recorded, None: reported only) and
    "_attach" (authorship recovered from original evidence that the record does not hold yet)."""
    root = registry.location(settings)
    sightings = _sightings(settings, inventory)
    known = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) if root.is_dir() else []
    wanted = list(slugs or []) or sorted(set(known) | {str(r.get("problem")) for r in sightings
                                                        if r.get("disposition") == "excluded" and r.get("problem")})
    roots = _roots(evidence)
    rows: list[dict] = []
    for slug in wanted:
        keys = [k for k in registry.keys(settings, slug) if k.get("spec") and k.get("checker") and k.get("env")]
        idx = _index(roots, slug)
        mine = [r for r in sightings if r.get("problem") == slug]
        archived: set[str] = set()
        recorded: set[str] = set()
        for key in keys:
            folder = registry.home(settings, key)
            elig = registry._eligibility(folder)
            deferred = read_deferred(_read(folder / DEFERRED_FILE, None))
            recorded |= set(registry.records(settings, key))
            now = registry.view(settings, key)
            qualified = {s for s, info in registry.contenders(settings, key) if info.get("status") == registry.QUALIFIED}
            for sha, entry in sorted(registry._candidates(folder).items()):
                archived.add(sha)
                disposition, why, proof, run = _disposition(settings, key, sha, entry, elig, idx, deferred)
                decision = _latest(idx["decisions"].get(sha) or [])
                seen = [r for r in mine if r.get("sha256") == sha] + registry.provenance(settings, key, sha)
                found, attach = authorship(settings, key, sha, slug, _unique(seen), idx, roots)
                way = route(settings, key, sha, authorship=found, view=now, qualified=qualified)
                rows.append({"problem": slug, "key_id": registry.key_id(key), "sha256": sha,
                             "status": entry.get("status"), "label": entry.get("label"), "disposition": disposition,
                             "why": why, "evidence": proof, "run": run or (decision or {}).get("run"),
                             "decision": {k: decision.get(k) for k in ("id", "kind", "outcome", "run")} if decision
                             else None, "authorship": found, "route": way["route"], "route_why": way["why"],
                             "_key": key, "_attach": attach})
        excluded: dict[str, list[dict]] = {}
        for r in mine:
            if r.get("disposition") == "excluded" and r["sha256"] not in archived and r["sha256"] not in recorded:
                excluded.setdefault(r["sha256"], []).append(r)
        for sha, found_rows in sorted(excluded.items()):
            found_rows = sorted(found_rows, key=lambda r: str(r.get("source")))
            key, unrecorded = _exclusion_key(settings, slug, keys, found_rows, data_dir)
            reasons = list(dict.fromkeys(str(r.get("reason") or "excluded") for r in found_rows))
            found, _ = authorship(settings, None, sha, slug, [r for r in mine if r.get("sha256") == sha], idx, roots)
            row = {"problem": slug, "key_id": registry.key_id(key) if key else None, "sha256": sha, "status": None,
                   "label": found_rows[0].get("label"), "disposition": "excluded", "why": _cut("; ".join(reasons)),
                   "evidence": {"source": "inventory", "sightings": [
                       {k: r.get(k) for k in ("source", "label", "reason")} for r in found_rows]},
                   "run": None, "decision": None, "authorship": found, "route": "ineligible",
                   "route_why": _cut("never stored: " + "; ".join(reasons), 400), "_key": key, "_attach": None}
            if unrecorded:
                row["unrecorded"] = unrecorded
            rows.append(row)
    return rows


def stored(row: dict) -> dict:
    """The row as dispositions.json keeps it (internal fields dropped)."""
    return json.loads(json.dumps({k: v for k, v in row.items() if not k.startswith("_") and k != "unrecorded"},
                                 default=str))


def _same(old, new: dict) -> bool:
    if not isinstance(old, dict):
        return False
    strip = lambda r: {k: v for k, v in r.items() if k not in VOLATILE}  # noqa: E731
    return strip(old) == strip(new)


def record(settings, rows: list[dict], *, dry_run: bool = False, log=print) -> dict:
    """Write the rows to each key's dispositions.json (only rows that changed, each with a history event) and attach
    authorship recovered from original evidence. Never eligibility, candidates, the generation or the token.
    `dry_run`: print the same plan, write nothing. Returns {"written": [files], "rows": [changed], "attached": [...]}"""
    out = {"written": [], "rows": [], "attached": [], "unchanged": 0}
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("_key") is not None:
            groups.setdefault(row["key_id"], []).append(row)
    verb = "would " if dry_run else ""
    for key_id, group in sorted(groups.items()):
        key = group[0]["_key"]
        folder = registry.home(settings, key)
        with (nullcontext() if dry_run else registry.locked(settings, key)):
            existing = _read(folder / DISPOSITIONS, {}) or {}
            data = dict(existing) if isinstance(existing, dict) else {}
            changed = []
            for row in group:
                new = stored(row)
                old = data.get(row["sha256"])
                if _same(old, new):
                    out["unchanged"] += 1
                    continue
                new["recorded"] = registry._now()
                if isinstance(old, dict):
                    new["previous"] = old.get("disposition")
                data[row["sha256"]] = new
                changed.append(new)
            if changed:
                log(f"{verb}write {folder / DISPOSITIONS}: {len(changed)} row(s) changed: " + "; ".join(
                    f"{r['sha256'][:12]} {r.get('previous') + ' -> ' if r.get('previous') else ''}{r['disposition']}"
                    for r in changed))
                if not dry_run:
                    registry._write_json(folder / DISPOSITIONS, data)
                    for r in changed:
                        registry._history(folder, "disposition", sha=r["sha256"], disposition=r["disposition"],
                                          previous=r.get("previous"), why=_cut(r["why"], 300), run=r.get("run"),
                                          decision=(r.get("decision") or {}).get("id"), actor="dispositions")
                out["written"].append(str(folder / DISPOSITIONS))
                out["rows"] += [r["sha256"] for r in changed]
        for row in group:
            found = row.get("_attach")
            if not found:
                continue
            log(f"{verb}attach authorship to {row['sha256'][:12]} ({row['problem']}): {found['models']} from "
                f"{'; '.join(found.get('sources') or [])}")
            if not dry_run:
                registry._ensure_authorship(settings, key, row["sha256"], found)
            out["attached"].append(row["sha256"])
    if not out["rows"] and not out["attached"]:
        log(f"no change: {out['unchanged']} recorded disposition(s) already current")
    return out


def line(row: dict) -> str:
    """One report line: problem, hash, disposition, evidence or reason, run, decision, authorship."""
    who = row["authorship"]
    author = (f"known {who.get('families')} {who.get('models')}" if who.get("status") == "known"
              else f"unknown ({_cut(who.get('reason'), 400)})")
    decision = row.get("decision") or {}
    return (f"{row['problem']} {row['sha256'][:12]} {row['disposition']} | {_cut(row['why'], 300)} | run "
            f"{row.get('run') or '-'} | decision {decision.get('id') or '-'}"
            + (f" ({decision.get('outcome')})" if decision else "") + f" | authorship {author}"
            + (f" | {row['unrecorded']}" if row.get("unrecorded") else ""))


def cli(settings, args, *, data_dir=None, log=print) -> list[dict]:
    """`python -m fora.registry dispositions [SLUG ...] [--evidence ROOT ...] [--inventory FILE] [--record]
    [--dry-run] [--report FILE]` (fora.registry.main)."""
    evidence = list(args.evidence or []) or [settings.root]
    rows = collect(settings, args.slugs, evidence=evidence, inventory=args.inventory, data_dir=data_dir)
    for row in rows:
        log(line(row))
    counts = {d: sum(r["disposition"] == d for r in rows) for d in ORDER}
    log(f"{len(rows)} archived hash(es): " + ", ".join(f"{n} {d}" for d, n in counts.items() if n)
        + f"; authorship known {sum(r['authorship'].get('status') == 'known' for r in rows)}, unknown "
          f"{sum(r['authorship'].get('status') != 'known' for r in rows)}")
    ways = {w: sum(r.get("route") == w for r in rows) for w in ROUTES}
    log("routes: " + ", ".join(f"{ways[w]} {w}" for w in ("awaiting", "qualified", "suspended", "diagnostic-only",
                                                           "ineligible", "eligible") if ways[w] or w != "eligible"))
    if args.record or args.dry_run:
        record(settings, rows, dry_run=bool(args.dry_run), log=log)
    if args.report:
        Path(args.report).write_text(json.dumps([stored(r) | {"recorded_in": r["key_id"] if r.get("_key") else None}
                                                 for r in rows], indent=2, default=str))
    return rows
