"""Parallel cross-model tracks and the cross-track verification (design section 2). Owner: TRACKS agent.

    starter/.venv/bin/python -m fora.run --tracks [SLUG ...]                 # every track, then the cross step
    starter/.venv/bin/python -m fora.tracks cross SLUG --run-id ID            # the cross step alone
    starter/.venv/bin/python -m fora.tracks summary SLUG ... --run-id ID      # the tracks summary of a run

A track is a model map in fora.toml [tracks.<name>]: `authors` for A1-A4, A6, the generator and the literature
stage, `checker` for A5 (fora.config.track_models). Each track runs the whole unchanged pipeline (both
phases) as its own coordinator processes in runs/<slug>/<run id>/<track>/ (`--set run.track=<name>`), with
the full [budget]: its own literature dossier, A5 kit and sealed sets, A6 datasets, searches, memory records
under the problem's name (A1 never reads the same problem's records, so nothing crosses between tracks), and
its own C5. A track's C5 only freezes its finalist (Settings.algorithms_dir is redirected inside a track).

The cross step (runs/<slug>/<run id>/cross/, cross.json):
  1. Finalist of each track: its incumbent, verified and released by its in-track C5; otherwise the track is
     unresolved (recorded with its reasons).
  2. Shared sealed evidence neither track saw: the public instances plus `cross_stress` fresh cases drawn from
     EACH track's A5 generator on seeds of the "cross" block (a5.draw_sealed), witnesses checked by the
     published checker, content-disjoint from both tracks' kits.
  3. Head-to-head (fora.selection): every finalist, and the version published now (the release ledger's
     current algorithms/<slug>/solve.py, when it is not one of the finalists), runs the same cases from a
     clean state with the same reruns of the variability subset; scores against shared per-case references
     (the best objective any contestant reached) with the case-class weights; the same hard gates as the
     improve phase (public, witnessed sealed cases and cases the published version solves, in every run;
     runtime margin).
  4. Cross review of each finalist by the OTHER track's A5 (its model and its kit; `cross_reviewer =
     "opposite"` keeps the kit but uses the model opposite the finalist's authors): a fresh A5 review with
     the published checker and the reviewer's own verifier on the shared evidence (a5.review_candidate,
     checkpoint X5), bound to the real models used.
  5. One release per problem: eligible finalists (no blocker, review not failed), reviewed before
     unreviewed, each group in fora.selection's order; with a published version, only finalists that beat it
     head-to-head (selection.judge: gain above the threshold and the run-to-run noise, no per-case drop
     beyond the allowance) remain, else it stays. The first that passes a final C5 (in cross/ with the
     reviewer's kit under the finalist's own model map: fresh sealed set, Docker replay, dependency check) is
     published through the release ledger (fora.release: algorithms/<slug>/solve.py, post-release check,
     automatic rollback). A review fails on REVISE or on a HOLD with evidence; an objection of A5's own on a
     checker-accepted solution never counts (a5._settle_accepted), and a reviewer that could not answer
     leaves the finalist unreviewed, not failed. Nothing is released when every finalist fails the cross
     check.

Review bindings (in-track C0-C5 and cross X5) record the models that actually answered, read from the
call records (models_used): `same_model` is any overlap between the reviewer's and the authors' models.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from fora import config
from fora.types import HOLD, PASS, PUBLIC, REVISE, STRESS, Budget, Candidate, Case, Context, Finding, Review, digest

CROSS = "cross"
RECORD = "cross.json"
CHECKPOINT = "X5"  # the cross review's record name (reviews/X5-<n>.json)
CROSS_TRIES = 2
PUBLISHED = "published"  # the head-to-head contestant that is the release ledger's current version

# ------------------------------------------------------------------------------ models actually used

_scan_lock = threading.Lock()
_scanned: dict[str, tuple[int, list[tuple[float, str, str]]]] = {}  # calls file -> (bytes read, answered rows)


def _answered(run_dir: Path) -> list[tuple[float, str, str]]:
    """(time, base role, model) of every answered call in a run's calls*.jsonl records (read incrementally)."""
    rows: list[tuple[float, str, str]] = []
    for path in sorted(Path(run_dir).rglob("calls*.jsonl")):
        key = str(path)
        with _scan_lock:
            done, kept = _scanned.get(key, (0, []))
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size < done:  # rewritten
                done, kept = 0, []
            if size > done:
                with path.open("rb") as f:
                    f.seek(done)
                    chunk = f.read(size - done)
                end = chunk.rfind(b"\n") + 1  # complete lines only
                kept = list(kept)
                for line in chunk[:end].splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and "error" not in row and row.get("model"):
                        kept.append((float(row.get("time") or 0.0), str(row.get("role") or "").split(":")[0],
                                     str(row["model"])))
                _scanned[key] = (done + end, kept)
        rows += kept
    return rows


def models_used(run_dir: Path, roles, *, since: float | None = None, until: float | None = None) -> list[str]:
    """Models that answered calls of `roles` (base roles) in the run's call records, first use first."""
    wanted = {str(r).split(":")[0] for r in roles}
    found: list[str] = []
    for t, role, model in sorted(_answered(run_dir)):
        if role in wanted and (since is None or t >= since) and (until is None or t <= until) and model not in found:
            found.append(model)
    return found


def author_roles(author: str) -> list[str]:
    """The model roles behind an author label ("A1", "A2+A4", "A3", ...)."""
    roles: list[str] = []
    for part in re.split(r"[+,/ ]+", author or ""):
        part = part.strip().lower()
        if part == "a1":
            roles += ["a1", "literature"]
        elif part == "a6":
            roles += ["a6", "generator"]
        elif re.fullmatch(r"a[2-5]", part):
            roles.append(part)
    return list(dict.fromkeys(roles)) or ["a2"]


def family(model: str) -> str:
    """The provider family of a model id: claude-opus-5-5 -> claude, gpt-6.3-astra -> gpt."""
    return re.split(r"[-_/.:]", str(model).strip().lower(), maxsplit=1)[0]


def _configured(settings, role: str) -> list[str]:
    try:
        return list(settings.models(role))
    except (KeyError, AttributeError):
        return []


def binding_models(settings, run_dir: Path, author: str, *, since: float, until: float | None = None,
                   author_dir: Path | None = None, roles=None, author_settings=None) -> dict:
    """The binding fields about models: what the reviewer (A5 calls since `since`) and the authors (their
    roles' calls in `author_dir`, default the run) actually used, the track, and whether they overlap.
    Without call records (mocked agents) the first configured model of each side stands in."""
    roles = list(roles or author_roles(author))
    configured = list(dict.fromkeys(m for r in roles for m in _configured(author_settings or settings, r)))
    authors = models_used(author_dir or run_dir, roles, until=until)
    reviewers = models_used(run_dir, ["a5"], since=since, until=until)
    a_side, r_side = authors or configured[:1], reviewers or _configured(settings, "a5")[:1]
    return {"track": getattr(settings, "track", None), "author_models_used": authors,
            "reviewer_models_used": reviewers, "same_model": bool(set(a_side) & set(r_side)),
            "same_family": bool({family(m) for m in a_side} & {family(m) for m in r_side})}


def reject_same_model(review: Review, binding: dict) -> Review:
    """Inside a track a review by the authors' own model cannot approve (design: reject a review by the
    authoring model, even through an alias or a fallback): the PASS becomes a HOLD with the reason."""
    shared = sorted(set(binding.get("reviewer_models_used") or []) & set(binding.get("author_models_used") or [])) \
        or binding.get("reviewer_models_used") or binding.get("reviewer_models") or []
    finding = Finding(observation=f"Same-model review rejected in track {binding.get('track')}: the reviewer answered "
                                  f"with {shared}, which the authors also used; a cross-model review is required.",
                      owner="A5", severity="major", confirmed=True)
    return replace(review, decision=HOLD, findings=[*review.findings, finding])


# --------------------------------------------------------------------------------- track settings


def track_names(settings) -> list[str]:
    """The tracks to run, in fora.toml [tracks] order."""
    tracks = settings.tracks
    defined = config.track_names(tracks)
    order = [str(n) for n in tracks.get("order") or defined]
    unknown = [n for n in order if n not in defined]
    if unknown:
        raise ValueError(f"[tracks] order names undefined tracks {unknown}; defined: {defined}")
    if len(order) < 2:
        raise ValueError("the two-track mode needs at least two tracks in [tracks] order")
    return order


def reviewer_of(settings, names: list[str], name: str) -> tuple[str, str]:
    """(track whose kit, track whose a5 models) re-check `name`'s finalist: always the next track's A5 kit;
    its A5 model too ("other-track"), or `name`'s own A5 model, opposite to its authors ("opposite")."""
    other = names[(names.index(name) + 1) % len(names)]
    mode = str(settings.tracks.get("cross_reviewer", "other-track"))
    if mode not in ("other-track", "opposite"):
        raise ValueError(f"[tracks] cross_reviewer must be 'other-track' or 'opposite', not {mode!r}")
    return other, (other if mode == "other-track" else name)


def _load(sets_overrides: dict, track: str | None, root: Path | None = None):
    settings = config.load(overrides=sets_overrides, track=track)
    if root is not None:
        settings.root = root
    return settings


# ------------------------------------------------------------------------------------ cross step


def _finalist(track_dir: Path) -> tuple[dict | None, dict, str]:
    """(incumbent entry, state, why not) of a track: the finalist is a verified incumbent with an in-track
    C5 PASS."""
    from fora.coordinator import load_state

    state = load_state(track_dir)
    if not state:
        return None, {}, "the track did not run (no state.json)"
    inc = state.get("incumbent")
    if not inc:
        return None, state, "no verified baseline: " + ("; ".join(state.get("unresolved") or []) or str(state.get("status")))
    if not inc.get("released"):
        last = (state.get("releases") or [{}])[-1]
        return None, state, f"incumbent {inc['id']} has no passing in-track release: {str(last.get('why'))[:300]}"
    return inc, state, ""


def _module(track_dir: Path, cand: Candidate):
    """The admitted A4 module of the track whose code is the candidate's strengthening (None if none)."""
    from fora.types import Strengthening

    if not cand.strengthening:
        return None
    for path in sorted((track_dir / "research").glob("module-*.json")):
        try:
            module = Strengthening(**json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            continue
        if module.code.strip() == cand.strengthening.strip():
            return module
    return None


def _unavailable_only(review: Review) -> bool:
    """A HOLD that says only that the reviewer could not answer (no evidence against the candidate)."""
    evidence = review.evidence if isinstance(review.evidence, dict) else {}
    if evidence.get("unreviewed"):
        return True
    return (str(evidence.get("critique", "")).startswith("unavailable")
            and evidence.get("deterministic_decision") == PASS)


def _anonymous(rows: list[dict], name: str) -> list[dict]:
    keep = ("quality", "failures", "timeouts", "peak_mb", "worst", "margin", "spread", "time_share", "blockers")
    return [{"finalist": "this one" if r["track"] == name else "the other track's"} | {k: r.get(k) for k in keep}
            for r in rows]


def _versus(a: dict, b: dict, threshold: float) -> str:
    """Why finalist row `a` ranks ahead of row `b`."""
    if a.get("reviewed") and not b.get("reviewed"):
        return "the other model passed it; the other finalist is unreviewed"
    if a["quality"] - b["quality"] > threshold:
        return f"quality {a['quality']:.6f} vs {b['quality']:.6f}"
    keys = ("worst", "margin", "spread")  # fora.selection.order within the threshold band
    return (f"quality within {threshold}; then " + ", ".join(f"{k} {a.get(k)} vs {b.get(k)}" for k in keys))


def cross(problem, run_dir: Path, *, python: str, sets: list[str] | None = None, log=print,
          root: Path | None = None) -> dict:
    """The cross-track step of one problem run (runs/<slug>/<run id>/): see the module docstring. Returns the
    cross record (also saved as cross/cross.json)."""
    from fora import coordinator, engine
    from fora.agents import a5_checker as a5

    overrides = coordinator.parse_sets(sets)
    base = _load(overrides, None, root)
    names = track_names(base)
    cfg = base.tracks
    folder = Path(run_dir) / CROSS
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / RECORD).is_file():  # a repeated cross step keeps the earlier record as cross-<n>.json
        n = 1
        while (folder / f"cross-{n}.json").exists():
            n += 1
        (folder / RECORD).rename(folder / f"cross-{n}.json")
    started = time.time()
    deadline = started + 60.0 * float(cfg.get("cross_minutes", 40))
    workers = int(base.run.get("workers", 2))
    record: dict = {"problem": problem.slug, "run": Path(run_dir).name, "time": round(started, 3),
                    "cross_reviewer": str(cfg.get("cross_reviewer", "other-track")), "tracks": {}, "evidence": {},
                    "head_to_head": [], "reviews": {}, "decision": None}

    def save() -> None:
        (folder / RECORD).write_text(json.dumps(record, indent=2, default=str))

    settings = {n: _load(overrides, n, root) for n in names}
    kits, finalists = {}, {}
    for n in names:
        track_dir = Path(run_dir) / n
        kit_file = track_dir / coordinator.KIT
        kits[n] = coordinator.Kit.from_dict(json.loads(kit_file.read_text())) if kit_file.is_file() else None
        inc, state, why = _finalist(track_dir)
        record["tracks"][n] = {"run_dir": str(track_dir), "authors": settings[n].models("a1"),
                               "checker": settings[n].models("a5"), "status": state.get("status") or "missing",
                               "finalist": None, "unresolved": [why] if why else [],
                               "models_used": {"authors": models_used(track_dir, config.AUTHOR_ROLES),
                                               "a5": models_used(track_dir, ["a5"])}}
        if inc:
            cand = Candidate.from_dict(json.loads((track_dir / inc["path"]).read_text()))
            finalists[n] = (cand, track_dir, inc)
            release = state.get("release") or {}
            record["tracks"][n]["finalist"] = {"candidate": cand.id, "origin": cand.origin, "method": cand.method,
                                               "in_track_release": release.get("review_record"),
                                               "public": release.get("public"), "why": inc.get("why")}
    save()
    if not finalists:
        record["decision"] = {"released": None, "why": "no track has a verified finalist with an in-track release"}
        save()
        log(f"cross: {record['decision']['why']}")
        return record

    ctx = Context(run_dir=folder, settings=base, python=python, budget=Budget({"a5": 0}, deadline), log=log,
                  workers=workers)
    run = coordinator._Run(problem, ctx, state=coordinator.new_state(problem.slug, CROSS))

    # 2. Shared sealed evidence from every track's A5 generator, fresh seeds, disjoint from both kits.
    count = max(0, int(cfg.get("cross_stress", 2)))
    knobs = a5.stress_knobs(ctx, "final_stress")
    seen = [*problem.public, *(c for k in kits.values() if k for c in (*k.tiny, *k.regression, *k.stress))]
    shared: list[Case] = []
    for k, n in enumerate(names):
        kit = kits[n]
        if kit is None or not kit.generator or not count:
            record["evidence"][n] = {"cases": 0, "why": "no A5 generator" if kit is not None else "no A5 kit"}
            continue
        seed = int(digest(f"{problem.slug}/{Path(run_dir).name}/{n}/{started}"), 16) % 1_000_000
        drawn = a5.draw_sealed(problem, kit, ctx, out_dir=folder / "a5_private" / "shared" / f"g{k + 1}", seed=seed,
                               prefix=f"x{k + 1}", knobs=[knobs[i % len(knobs)] for i in range(count)])
        drawn, dropped = coordinator._disjoint([replace(c, kind=STRESS) for c in drawn], seen + shared)
        shared += drawn
        record["evidence"][n] = {"generator_of": n, "cases": [c.name for c in drawn], "dropped": dropped,
                                 "witnessed": sum(1 for c in drawn if (c.expected or {}).get("feasible") is True)}
    cases = [*problem.public, *shared]
    record["evidence"]["cases"] = [{"name": c.name, "kind": c.kind, "limit": c.time_limit} for c in cases]
    save()

    # 3. Head-to-head on the same cases, limits and reruns, from a clean state (fora.selection): every finalist
    #    and the version published now (the release ledger's current algorithms/<slug>/solve.py), if any.
    from fora import release as releases
    from fora import selection

    policy = selection.Policy.from_settings(base)
    subset = selection.repeat_subset(cases, policy)
    repeats = policy.repeats if subset else 0
    sealed = {c.name for c in shared}
    common = dict(slug=problem.slug, python=python, checker=problem.checker, workers=workers)
    runs: dict[str, list] = {}
    for n, (cand, _, _) in finalists.items():
        run.store(cand)
        seeded = selection.takes_seed(cand.solver)
        runs[n] = [run.evaluate(cand, cases, "cross")] + [
            run.evaluate(cand, subset, f"cross-repeat-{k}", seed=k if seeded else None) for k in range(1, repeats + 1)]
    published = releases.current(base, problem.slug)
    if published is not None:
        text = releases.source(base, problem.slug, published["version"])
        twin = next((n for n, (cand, _, _) in finalists.items()
                     if releases.sha256(engine.compose(cand.solver, cand.strengthening)) == published["sha256"]), None)
        record["published"] = {k: published.get(k) for k in ("version", "candidate", "origin", "run", "sha256")} | {
            "finalist": twin}
        if twin is None:
            keep = folder / "published" / published["version"]
            seeded = selection.takes_seed(text)
            runs[PUBLISHED] = [engine.evaluate(text, cases, keep=keep, **common)] + [
                engine.evaluate(engine.seeded(text, k) if seeded else text, subset, keep=keep / f"repeat-{k}", **common)
                for k in range(1, repeats + 1)]
    reports = {n: rep[0] for n, rep in runs.items()}
    references: dict[str, float] = {}  # the best objective any contestant reached, shared by all
    for rep in reports.values():
        for case, value in rep.objectives().items():
            if case not in references or (value > references[case]) == (problem.direction == "maximize"):
                references[case] = value
    # Feasibility established independently of the finalists (public, planted witness) or by the published
    # version: a failure there blocks. A case only the other finalist solved counts in the scores, blocks neither.
    known = {c.name for c in problem.public} | {c.name for c in shared if (c.expected or {}).get("feasible") is True}
    if PUBLISHED in runs:
        known |= {r.case for rep in runs[PUBLISHED] for r in rep.results if r.ok}
    run.selection = list(cases)
    profiles = {n: selection.profile(rep, cases, references, {}, problem.direction, policy) for n, rep in runs.items()}

    def row_of(name: str, blockers: list[str]) -> dict:
        prof = profiles[name]
        return {"quality": prof["mean"], "mean": prof["mean"], "worst": prof["worst"], "margin": prof["margin"],
                "spread": prof["spread"], "time_share": prof["time_share"], "peak_mb": prof["peak_mb"],
                "failures": prof["failures"], "timeouts": prof["timeouts"], "unmeasured": prof["unmeasured"],
                "runs": len(runs[name]), "blockers": blockers, "eligible": not blockers}

    rows = []
    for n, (cand, track_dir, _) in finalists.items():
        blockers = selection.gates(runs[n], cases, known_feasible=known, sealed=sealed, policy=policy,
                                   direction=problem.direction)
        module = _module(track_dir, cand)
        if cand.strengthening and (module is None or not module.admitted()):
            blockers.append("invalid or unverified cuts: the strengthening is not an admitted module of its track")
        rows.append({"track": n, "candidate": cand.id, "origin": cand.origin} | row_of(n, blockers))
    if PUBLISHED in runs:
        record["published"]["head_to_head"] = row_of(PUBLISHED, [])
    record["head_to_head"] = rows
    record["references"] = references
    record["policy"] = {"weights": policy.weights, "threshold": policy.threshold, "repeats": repeats,
                        "repeat_cases": [c.name for c in subset], "worst_drop": policy.worst_drop,
                        "min_margin": policy.min_margin}
    save()

    # 4. Cross review of each finalist (in parallel: different models, different folders).
    def review_one(n: str) -> tuple[str, Review, dict]:
        cand, track_dir, _ = finalists[n]
        kit_track, model_track = reviewer_of(base, names, n)
        kit = kits.get(kit_track) or kits.get(n)
        kit_from = kit_track if kits.get(kit_track) else n
        rdir = folder / f"review-{n}"
        rdir.mkdir(parents=True, exist_ok=True)
        tiny = Path(run_dir) / kit_from / "a5_private" / "tiny.py"
        if tiny.is_file():  # A5's enumeration, for the critique's counterexamples
            (rdir / "a5_private").mkdir(parents=True, exist_ok=True)
            (rdir / "a5_private" / "tiny.py").write_text(tiny.read_text())
        rsettings = settings[model_track]
        rctx = Context(run_dir=rdir, settings=rsettings, python=python, workers=workers, log=log,
                       budget=Budget({"a5": int(cfg.get("cross_calls", 6))}, deadline))
        others = [m for m in finalists if m != n]
        theirs = {r.case: r for r in reports[others[0]].results} if others else {}

        def outcome(r) -> object:
            return None if r is None else (r.objective if r.ok else r.status)

        comparison = {
            "candidate": reports[n],
            "note": ("Cross-track check of a frozen finalist, already verified in its own track, on the public "
                     "instances and fresh sealed cases (S<k>) that neither track saw. 'other' is the other track's "
                     "finalist on the same cases (null when it has none); the solver diff is empty on purpose. "
                     "Judge this finalist's correctness, robustness and resource use on this evidence; a weaker "
                     "objective is a performance gap, not a defect."),
            "head_to_head": _anonymous(rows, n), "references": references,
            "per_case": [{"case": r.case, "this": outcome(r), "other": outcome(theirs.get(r.case))}
                         for r in reports[n].results]}
        kit = replace(kit, stress=[], regression=[]) if kit is not None else coordinator.Kit(
            invariants=[], verifier="", tiny=[], stress=[], notes="no A5 kit in either track")
        reviews = rdir / "reviews"
        t0 = time.time()
        review, detail = None, ""
        for attempt in range(CROSS_TRIES):
            try:
                review = a5.review_candidate(problem, kit, cand, cand, comparison, rctx, checkpoint=CHECKPOINT,
                                             cases=shared)
                break
            except Exception as error:  # noqa: BLE001 - a review that cannot be obtained leaves it unreviewed
                detail = f"{type(error).__name__}: {str(error)[:300]}"
                log(f"cross: review of {n} attempt {attempt + 1} failed: {detail}")
        written = sorted(reviews.glob(f"{CHECKPOINT}-*.json"), key=lambda p: p.stat().st_mtime) if reviews.is_dir() else []
        written = [p for p in written if ".binding" not in p.name and p.stat().st_size > 0]
        if review is None:
            review = Review(CHECKPOINT, HOLD, cand.id, evidence={"unreviewed": True}, findings=[Finding(
                observation=f"The cross review could not be completed ({detail}).", owner="A5", confirmed=False)])
            reviews.mkdir(parents=True, exist_ok=True)
            path = reviews / f"{CHECKPOINT}-{len(written) + 1}.json"
            path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
        else:
            path = written[-1] if written else reviews / f"{CHECKPOINT}-1.json"
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(review.to_dict(), indent=2, default=str))
        binding = {"checkpoint": CHECKPOINT, "record": str(path.relative_to(folder)), "decision": review.decision,
                   "subject": cand.id, "author": f"track {n}", "reviewer": f"A5 of track {kit_track}",
                   "reviewer_kit": kit_from, "reviewer_track_models": model_track,
                   "author_models": settings[n].models("a1"), "reviewer_models": rsettings.models("a5"),
                   "role": "cross-track check: can block a finalist, never approves on its own (its approval is "
                           "the in-track cross-model C2/C3/C5)", "phase": CROSS, "time": round(time.time(), 3)}
        binding |= binding_models(rsettings, rdir, "", since=t0, author_dir=track_dir, roles=config.AUTHOR_ROLES,
                                  author_settings=settings[n])
        binding["track"] = n
        path.with_name(path.stem + ".binding.json").write_text(json.dumps(binding, indent=2))
        return n, review, binding

    with ThreadPoolExecutor(max_workers=max(1, len(finalists))) as pool:
        done = list(pool.map(review_one, list(finalists)))
    for n, review, binding in done:
        row = next(r for r in rows if r["track"] == n)
        failed = review.decision == REVISE or (review.decision == HOLD and not _unavailable_only(review))
        row["review"] = review.decision
        row["reviewed"] = review.decision == PASS
        row["review_failed"] = failed
        row["eligible"] = not row["blockers"] and not failed
        record["reviews"][n] = {"record": binding["record"], "decision": review.decision,
                                "reviewer": binding["reviewer"], "reviewer_models_used": binding["reviewer_models_used"],
                                "author_models_used": binding["author_models_used"], "same_model": binding["same_model"],
                                "same_family": binding["same_family"], "failed": failed,
                                "unreviewed": review.decision == HOLD and not failed,
                                "findings": [f.observation[:300] for f in review.findings if f.confirmed][:6],
                                "untested": review.untested[:6]}
    save()

    # 5. Rank and release one finalist per problem: eligible finalists, reviewed before unreviewed, each group
    #    in fora.selection's order (mean band, worst case, runtime margin, spread). With a published version,
    #    a finalist replaces it only by winning the head-to-head (gain above the threshold and the run-to-run
    #    noise, no per-case drop beyond the allowance); otherwise the published version stays.
    threshold = policy.threshold
    eligible = [r for r in rows if r["eligible"]]
    ordered = []
    for reviewed in (True, False):  # a finalist the other model passed goes before one it could not review
        ordered += selection.order([r for r in eligible if r["reviewed"] == reviewed], policy)
    record["order"] = [r["track"] for r in ordered]
    rejected = {r["track"]: ("blocked: " + "; ".join(r["blockers"]) if r["blockers"] else
                             f"failed the cross review ({r['review']})") for r in rows if not r["eligible"]}
    anchor = None
    if published is not None:
        twin = record["published"]["finalist"]
        anchor = profiles[twin] if twin else profiles[PUBLISHED]
        for row in list(ordered):
            if row["track"] == twin:  # it stays eligible: its fresh final C5 re-checks the published version
                row["versus_published"] = {"accept": True, "why": f"is the published version {published['version']}"}
                continue
            else:
                verdict = selection.judge(profiles[row["track"]] | {"blockers": row["blockers"]}, anchor, policy,
                                          sealed)
            row["versus_published"] = {k: verdict.get(k) for k in ("accept", "gain", "required", "why")}
            if not verdict["accept"]:
                ordered.remove(row)
                rejected[row["track"]] = f"published {published['version']} kept: {verdict['why']}"
    record["rejected"] = rejected
    released, attempts = None, []
    for row in ordered:
        n = row["track"]
        cand, track_dir, inc = finalists[n]
        kit_track, _ = reviewer_of(base, names, n)
        kit = kits.get(kit_track) or kits.get(n)
        if kit is not None:
            (folder / "a5_private").mkdir(parents=True, exist_ok=True)
            (folder / coordinator.KIT).write_text(json.dumps(kit.to_dict(), indent=2))
            seed_file = folder / "a5_private" / "state.json"
            seed_state = json.loads(seed_file.read_text()) if seed_file.is_file() else {}
            seed_state.setdefault("seed", int(digest(f"{problem.slug}/{run_dir}/final/{started}"), 16) % 1_000_000)
            seed_file.write_text(json.dumps(seed_state))
        formulation = track_dir / coordinator.FORMULATION
        if formulation.is_file():
            (folder / coordinator.FORMULATION).write_text(formulation.read_text())
        # The final C5 under the finalist's own model map (its A5, opposite to its authors, answers any audit);
        # the release goes through the release ledger (fora.release): algorithms/<slug>/, post-release check,
        # rollback.
        rsettings = _load(overrides, n, root)
        rsettings.extra = dict(rsettings.extra, track=None)
        rctx = Context(run_dir=folder, settings=rsettings, python=python, workers=workers, log=log,
                       budget=Budget({"a5": int(cfg.get("cross_calls", 6))}, deadline))
        state = coordinator.load_state(folder) or coordinator.new_state(problem.slug, CROSS)
        state["phase"] = CROSS
        why = (f"track {n}: head-to-head quality {row['quality']:.6f} on {len(cases)} shared cases; cross review "
               f"{row['review']}" + "".join(f"; ahead of {r['track']} ({_versus(row, r, threshold)})"
                                            for r in ordered if r is not row)
               + (f"; versus published {published['version']}: {row['versus_published']['why']}" if published else ""))
        rrun = coordinator._Run(problem, rctx, state)
        state["incumbent"] = rrun.entry(cand, verified=True, released=False, checkpoint=CHECKPOINT, why=why, track=n)
        coordinator.save_state(folder, state)
        if published is not None:  # the head-to-head against the published version happened above
            rrun.anchor = (PUBLISHED, published["version"], published["sha256"])
            rrun.comparison = {"winner": cand.id}
            rrun.winner_why = why
        result = {k: v for k, v in rrun.release(grace=True).items() if not k.endswith("_obj")}
        attempts.append({"track": n, "candidate": cand.id, "passed": result.get("passed"),
                         "published": result.get("published"), "version": result.get("version"),
                         "why": result.get("why_kept") or result.get("why"),
                         "review_record": result.get("review_record"), "docker": (result.get("docker") or {}).get("status")})
        if result.get("passed") and result.get("published"):
            released = {"track": n, "candidate": cand.id, "origin": cand.origin, "method": cand.method,
                        "sha256": result.get("sha256"), "version": result.get("version"),
                        "algorithm": str(rsettings.algorithms_dir / problem.slug / "solve.py"), "why": why}
            break
    record["release_attempts"] = attempts
    if released:
        record["decision"] = released
    else:
        if published is not None and not ordered and eligible:
            why = f"the published version {published['version']} stays: " + "; ".join(
                f"{k}: {v}" for k, v in rejected.items())
        elif not ordered:
            why = "no eligible finalist: " + "; ".join(f"{k}: {v}" for k, v in rejected.items())
        else:
            why = "every eligible finalist failed the final release check: " + "; ".join(
                f"{a['track']}: {str(a['why'])[:200]}" for a in attempts)
        record["decision"] = {"released": None, "why": why,
                              "kept": published["version"] if published is not None else None}
    record["seconds"] = round(time.time() - started, 1)
    record["usage"] = {n: usage_by_model(Path(run_dir) / n) for n in names} | {CROSS: usage_by_model(folder)}
    save()
    log(f"cross: {record['decision'].get('track') and 'released ' + record['decision']['track'] or record['decision']['why']}")
    return record


# ------------------------------------------------------------------------------------- accounting


def usage_by_model(run_dir: Path) -> dict[str, dict]:
    """Model calls and tokens per model from every calls*.jsonl below a folder (rows counted once)."""
    models: dict[str, dict] = {}
    seen: set = set()
    for path in sorted(Path(run_dir).rglob("calls*.jsonl")):
        with path.open(errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                key = (row.get("time"), row.get("role"), row.get("model"), "error" in row)
                if key in seen:
                    continue
                seen.add(key)
                entry = models.setdefault(str(row.get("model") or "?"), {"calls": 0, "errors": 0, "prompt_tokens": 0,
                                                                         "completion_tokens": 0, "total_tokens": 0})
                if "error" in row:
                    entry["errors"] += 1
                    continue
                entry["calls"] += 1
                usage = row.get("usage") or {}
                for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    value = usage.get(name)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        entry[name] += value
                if not usage.get("total_tokens"):
                    entry["total_tokens"] += (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
    return models


# ---------------------------------------------------------------------------------------- runner


def latest(runs_dir: Path, slug: str, names: list[str]) -> str | None:
    """The most recent tracks run id of a problem (a runs/<slug>/<id>/ folder holding a track's state)."""
    folder = Path(runs_dir) / slug
    found = [p for p in folder.iterdir() if p.is_dir() and any((p / n / "state.json").is_file() for n in names)] \
        if folder.is_dir() else []
    return max(found, key=lambda p: (max((p / n / "state.json").stat().st_mtime for n in names
                                         if (p / n / "state.json").is_file()), p.name)).name if found else None


def _run_cross_process(slug: str, run_id: str, *, root: Path, python: str, data: str | None, sets: list[str],
                       out: Path, timeout: float) -> int:
    """`python -m fora.tracks cross` for one problem, output prefixed and saved, killed after `timeout`."""
    from fora import run as runner

    command = [sys.executable, "-m", "fora.tracks", "cross", slug, "--run-id", run_id, "--python", python]
    if data:
        command += ["--data", data]
    for item in sets:
        command += ["--set", item]
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"[{slug}]"
    with out.open("a") as saved, subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                  text=True, errors="replace", bufsize=1, start_new_session=True,
                                                  env=dict(__import__("os").environ, PYTHONUNBUFFERED="1")) as process:
        timer = threading.Timer(timeout, lambda: runner._kill_coordinator(process, out.parent))
        timer.daemon = True
        timer.start()
        with runner._live_lock:
            runner._live[process.pid] = (process, out.parent)
        try:
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip("\n")
                shown = line if line.startswith(prefix) else f"{prefix} {line}"
                runner._say(shown)
                saved.write(shown + "\n")
                saved.flush()
            code = process.wait()
        finally:
            timer.cancel()
            with runner._live_lock:
                runner._live.pop(process.pid, None)
    runner._say(f"{prefix} cross step exited with code {code}")
    return code


def run_all(slugs: list[str], *, phases: list[str], root: Path, settings, python: str, data: str | None,
            sets: list[str], concurrency: int, stamp: str, run_id: str | None = None) -> dict:
    """fora.run --tracks: every (problem, track) runs its phases in order (each its own coordinator process),
    at most `concurrency` at once, no barrier between them; a problem's cross step starts as soon as its
    tracks have ended (after the improve phase). Returns the summary."""
    from fora import run as runner

    names = track_names(settings)
    runs_dir = settings.runs_dir
    if run_id:
        run_ids = {slug: run_id for slug in slugs}
    elif phases == ["improve"]:
        run_ids = {slug: latest(runs_dir, slug, names) for slug in slugs}
        missing = [s for s, r in run_ids.items() if r is None]
        if missing:
            runner._say(f"No tracks run for {missing}; they are skipped")
            slugs = [s for s in slugs if run_ids[s]]
    else:
        run_ids = runner.reserve_run_ids(runs_dir, slugs, stamp)
    exits: dict[str, dict] = {slug: {} for slug in slugs}
    runner._say(f"Tracks {names} ({settings.tracks.get('cross_reviewer', 'other-track')} cross review) for "
                f"{len(slugs)} problems, {len(slugs) * len(names)} track runs (each its phases {phases} in order), "
                f"concurrency {concurrency}")

    def step(unit, phase) -> int:
        slug, name = unit
        try:
            track_dir = runs_dir / slug / run_ids[slug] / name
            track_settings = config.load(overrides=_overrides(sets), track=name)
            code = runner.run_coordinator(slug, phase, root=root, run_id=f"{run_ids[slug]}/{name}", python=python,
                                          data=data, sets=[*sets, f"run.track={name}"],
                                          out=track_dir / f"{phase}.out",
                                          timeout=runner.phase_timeout(track_settings, track_dir))
        except Exception as error:  # one track's launcher failure never stops the others
            runner._say(f"[{slug}] could not run the {phase} phase of track {name}: {type(error).__name__}: {error}")
            code = -1
        exits[slug][f"{name}:{phase}"] = code
        return code

    limit = 60.0 * float(settings.tracks.get("cross_minutes", 40)) + runner.WATCHDOG_SLACK_S

    def cross_one(slug) -> int:  # as soon as both tracks of this problem have ended their phases
        folder = runs_dir / slug / run_ids[slug]
        try:
            exits[slug]["cross"] = _run_cross_process(slug, run_ids[slug], root=root, python=python, data=data,
                                                      sets=sets, out=folder / CROSS / "cross.out", timeout=limit)
        except Exception as error:
            runner._say(f"[{slug}] could not run the cross step: {type(error).__name__}: {error}")
            exits[slug]["cross"] = -1
        return exits[slug]["cross"]

    # One pipeline per (problem, track), no barrier between them; a problem's cross step starts when its last
    # track ends (fora.run.pipeline), within the same concurrency limit.
    runner.pipeline([(slug, name) for slug in slugs for name in names], phases, step, concurrency=concurrency,
                    group=lambda unit: unit[0], finish=cross_one if "improve" in phases else None)
    summary = summarize(runs_dir, slugs, run_ids, names, exits)
    path = runner.unique_path(runs_dir, f"summary-{stamp}-tracks")
    path.write_text(json.dumps(summary, indent=2, default=str))
    runner._say(table(summary))
    runner._say(f"Summary saved to {path}")
    return summary


def _overrides(sets: list[str]) -> dict:
    from fora.coordinator import parse_sets

    return parse_sets(sets)


def summarize(runs_dir: Path, slugs: list[str], run_ids: dict[str, str | None], names: list[str],
              exits: dict | None = None) -> dict:
    """Per problem: each track's summary row (fora.run's), its calls and tokens per model, and the cross record."""
    from fora import run as runner

    problems = []
    for slug in slugs:
        rid = run_ids.get(slug)
        entry: dict = {"slug": slug, "run_id": rid, "tracks": {}, "cross": None, "released": None,
                       "models": {}, "exit": (exits or {}).get(slug, {})}
        if not rid:
            problems.append(entry)
            continue
        folder = Path(runs_dir) / slug / rid
        for name in names:
            row = runner.summarize_problem(runs_dir, slug, f"{rid}/{name}")
            row["models"] = usage_by_model(folder / name)
            entry["tracks"][name] = row
        cross_file = folder / CROSS / RECORD
        if cross_file.is_file():
            data = json.loads(cross_file.read_text())
            entry["cross"] = {"decision": data.get("decision"), "order": data.get("order"),
                              "rejected": data.get("rejected"), "reviews": data.get("reviews"),
                              "head_to_head": [{k: r.get(k) for k in ("track", "candidate", "quality", "failures",
                                                                       "timeouts", "blockers", "review", "eligible")}
                                               for r in data.get("head_to_head") or []]}
            entry["released"] = (data.get("decision") or {}).get("track")
        totals: dict[str, dict] = {}
        for part in [*names, CROSS]:
            for model, use in usage_by_model(folder / part).items():
                bucket = totals.setdefault(model, {"calls": 0, "total_tokens": 0, "errors": 0})
                for key in bucket:
                    bucket[key] += use.get(key, 0)
        entry["models"] = totals
        problems.append(entry)
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tracks": names, "problems": problems,
            "released": sum(1 for p in problems if p["released"]), "total": len(problems)}


def table(summary: dict) -> str:
    head = ("problem", "track", "status", "finalist", "h2h quality", "cross review", "calls", "tokens", "released")
    lines = [head]
    for p in summary["problems"]:
        rows = {r.get("track"): r for r in ((p.get("cross") or {}).get("head_to_head") or [])}
        for name, t in p["tracks"].items():
            row = rows.get(name) or {}
            calls = sum(v.get("calls", 0) for v in t.get("calls", {}).values())
            inc = t.get("incumbent") or {}
            lines.append((p["slug"], name, str(t.get("status")), str(inc.get("id") or "-"),
                          "-" if row.get("quality") is None else f"{row['quality']:.4f}",
                          str(row.get("review") or "-"), str(calls), str(t.get("tokens", 0)),
                          "yes" if p.get("released") == name else "-"))
        models = ", ".join(f"{m}: {u['calls']} calls/{u['total_tokens']} tok" for m, u in p.get("models", {}).items())
        lines.append((p["slug"], "(all)", "", "", "", "", "", "", models or "-"))
    widths = [max(len(row[i]) for row in lines) for i in range(len(head) - 1)] + [len(head[-1])]
    out = [" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in lines]
    out.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(out) + f"\n{summary['released']}/{summary['total']} problems released"


# ------------------------------------------------------------------------------------------------- CLI


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.tracks", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("cross", help="the cross-track step of one problem run (after both tracks)")
    one.add_argument("slug")
    one.add_argument("--run-id", help="the tracks run id (default: the problem's latest)")
    one.add_argument("--data")
    one.add_argument("--python")
    one.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    many = sub.add_parser("summary", help="the tracks summary of one run id")
    many.add_argument("slugs", nargs="+")
    many.add_argument("--run-id")
    args = parser.parse_args(argv)
    from fora import coordinator
    from fora import problem as problem_loader

    settings = config.load(overrides=coordinator.parse_sets(getattr(args, "set", [])))
    names = track_names(settings)
    if args.command == "summary":
        ids = {s: args.run_id or latest(settings.runs_dir, s, names) for s in args.slugs}
        print(table(summarize(settings.runs_dir, args.slugs, ids, names)))
        return
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    problem = problem_loader.load(coordinator.problem_dir(data_dir, args.slug))
    run_id = args.run_id or latest(settings.runs_dir, problem.slug, names)
    if not run_id:
        raise SystemExit(f"No tracks run of {problem.slug} under {settings.runs_dir}")
    python = args.python or coordinator.algorithm_python(settings.root)
    if not python:
        raise SystemExit("No algorithm environment: pass --python")
    run_dir = settings.runs_dir / problem.slug / run_id
    (run_dir / CROSS).mkdir(parents=True, exist_ok=True)
    log = coordinator.make_logger(problem.slug, run_dir / CROSS)
    record = cross(problem, run_dir, python=python, sets=args.set, log=log)
    decision = record.get("decision") or {}
    log("done: " + (f"released track {decision['track']} ({decision['candidate']})" if decision.get("track")
                    else f"nothing released: {decision.get('why')}"))


if __name__ == "__main__":
    main()
